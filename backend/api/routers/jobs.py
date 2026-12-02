import logging
import math
import mimetypes
import os
import re
import tempfile
import uuid
from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import services.jobs as job_service
from api.deps import get_current_user
from api.schemas import AudioUrlOut, JobCreated, JobFromUploadIn, JobOut, Page, ResultOut, UploadUrlIn, UploadUrlOut
from core.audio import probe_duration
from core.config import get_settings
from core.db import get_db
from core.errors import AppError
from core.storage import Storage, get_storage
from models import Job, User
from services import export as export_service
from services.activity import log_event
from services.plans import check_upload_allowed

router = APIRouter(prefix="/jobs", tags=["jobs"])
log = logging.getLogger(__name__)

ALLOWED_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
LANGS = {"en", "ru", "kk"}
MODES = {"filtered", "baseline", "both"}
EXPORT_FORMATS = tuple(export_service.CONTENT_TYPES)
_CHUNK = 1024 * 1024


def get_job_for_user(db: Session, job_id: uuid.UUID, user: User) -> Job:
    """Owner or admin; anyone else gets 404 (do not reveal that the job exists)."""
    job = db.get(Job, job_id)
    if job is None or (job.user_id != user.id and not user.is_admin):
        raise AppError(404, "job_not_found", "Job not found.")
    return job


def _paginate(db: Session, query, page: int, size: int):
    total = db.scalar(select(func.count()).select_from(query.order_by(None).subquery())) or 0
    items = db.scalars(query.limit(size).offset((page - 1) * size)).unique().all()
    return {"items": items, "total": total, "page": page, "size": size, "pages": max(math.ceil(total / size), 1)}


# ------------------------------------------------------------------ create


@router.post("", status_code=202, response_model=JobCreated)
def create_job(
    file: UploadFile = File(...),
    lang: str = Form(...),
    mode: str = Form(...),
    title: str | None = Form(None),
    threshold: int = Form(2),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    s = get_settings()
    _check_params(lang, mode, threshold)
    filename = file.filename or "audio"
    ext = _check_filename(filename)

    fd, tmp_path = tempfile.mkstemp(prefix="upload_", suffix=ext)
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := file.file.read(_CHUNK):
                size += len(chunk)
                if size > s.max_upload_bytes:
                    raise AppError(413, "file_too_large", f"File is larger than {s.max_upload_mb} MB.", max_mb=s.max_upload_mb)
                out.write(chunk)
        if size == 0:
            raise AppError(422, "invalid_audio", "The file is empty.")

        duration = _probe_or_fail(tmp_path)
        _check_duration(db, user, duration, mode)

        job_id = uuid.uuid4()
        audio_key = _audio_key(user, job_id, ext)
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        try:
            storage.upload_file(audio_key, tmp_path, content_type)
        except Exception:
            log.exception("could not store the uploaded audio")
            raise AppError(503, "storage_unavailable", "File storage is unavailable. Try again later.") from None
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return _create_and_enqueue(db, storage, user, job_id, audio_key, filename, title, lang, mode, threshold, duration, size)


# ------------------------------------------------------------------ create (direct upload)
# Serverless hosting (Vercel) caps request bodies at a few MB, so the browser uploads the audio straight to object storage:
#   1. POST /jobs/upload-url     -> a presigned PUT URL for audio/<user>/<job id><ext>
#   2. PUT <upload_url>          -> the file goes to R2/MinIO, never through the API
#   3. POST /jobs/from-upload    -> the API checks the stored object and queues the job


@router.post("/upload-url", response_model=UploadUrlOut)
def create_upload_url(
    body: UploadUrlIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    s = get_settings()
    ext = _check_filename(body.filename)
    if body.size <= 0:
        raise AppError(422, "invalid_audio", "The file is empty.")
    if body.size > s.max_upload_bytes:
        raise AppError(413, "file_too_large", f"File is larger than {s.max_upload_mb} MB.", max_mb=s.max_upload_mb)
    if body.mode is not None:
        _check_mode(body.mode)
    if body.duration_sec is not None:  # fail before a long upload, not after it
        _check_duration(db, user, body.duration_sec, body.mode or "filtered")
    key = _audio_key(user, uuid.uuid4(), ext)
    expires = s.presign_upload_expires_sec
    try:
        url = storage.presigned_put_url(key, expires)
    except Exception:
        log.exception("could not presign an upload")
        raise AppError(503, "storage_unavailable", "File storage is unavailable. Try again later.") from None
    return UploadUrlOut(upload_url=url, upload_key=key, expires_in=expires)


@router.post("/from-upload", status_code=202, response_model=JobCreated)
def create_job_from_upload(
    body: JobFromUploadIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    s = get_settings()
    _check_params(body.lang, body.mode, body.threshold)
    filename = body.filename or "audio"
    match = _KEY_RE.fullmatch(body.upload_key)
    if match is None or match["user"] != str(user.id):
        raise AppError(422, "invalid_upload", "Unknown upload. Upload the file again.")
    ext = match["ext"].lower()
    if ext not in ALLOWED_EXT:
        raise AppError(415, "unsupported_format", f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
    try:
        job_id = uuid.UUID(match["job"])
    except ValueError:
        raise AppError(422, "invalid_upload", "Unknown upload. Upload the file again.") from None
    if db.get(Job, job_id) is not None:
        raise AppError(409, "upload_already_used", "This upload already has a job.")

    try:
        size = storage.object_size(body.upload_key)
    except Exception:
        log.exception("could not read the uploaded object")
        raise AppError(503, "storage_unavailable", "File storage is unavailable. Try again later.") from None
    if size is None:
        raise AppError(422, "upload_missing", "The upload did not finish. Upload the file again.")
    try:
        if size == 0:
            raise AppError(422, "invalid_audio", "The file is empty.")
        if size > s.max_upload_bytes:
            raise AppError(413, "file_too_large", f"File is larger than {s.max_upload_mb} MB.", max_mb=s.max_upload_mb)
        duration = body.duration_sec
        if duration is None:  # the browser could not decode it: download and probe (rare; the worker re-checks anyway)
            tmp_path = storage.download_to_temp(body.upload_key, suffix=ext)
            try:
                duration = _probe_or_fail(tmp_path)
            finally:
                os.unlink(tmp_path)
        _check_duration(db, user, duration, body.mode)
    except AppError:
        storage.delete(body.upload_key)  # rejected: don't keep the file
        raise
    return _create_and_enqueue(
        db, storage, user, job_id, body.upload_key, filename, body.title, body.lang, body.mode, body.threshold, duration, size,
    )


# ------------------------------------------------------------------ create helpers

_KEY_RE = re.compile(r"audio/(?P<user>[0-9a-f-]{36})/(?P<job>[0-9a-f-]{36})(?P<ext>\.[A-Za-z0-9]{1,5})")


def _audio_key(user: User, job_id: uuid.UUID, ext: str) -> str:
    return f"audio/{user.id}/{job_id}{ext}"


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise AppError(422, "invalid_mode", f"mode must be one of {sorted(MODES)}")


def _check_params(lang: str, mode: str, threshold: int) -> None:
    if lang not in LANGS:
        raise AppError(422, "invalid_language", f"lang must be one of {sorted(LANGS)}")
    _check_mode(mode)
    if not 0 <= threshold <= 4:
        raise AppError(422, "invalid_threshold", "threshold must be between 0 and 4")


def _check_filename(filename: str) -> str:
    ext = PurePosixPath(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise AppError(415, "unsupported_format", f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
    return ext


def _probe_or_fail(path: str) -> float:
    duration = probe_duration(path)
    if duration is None:
        raise AppError(422, "invalid_audio", "Could not read the audio file. Is it a valid recording?")
    return duration


def _check_duration(db: Session, user: User, duration: float, mode: str) -> None:
    s = get_settings()
    if duration > s.max_audio_minutes * 60:
        raise AppError(
            422, "audio_too_long", f"Audio is longer than {s.max_audio_minutes} minutes.",
            max_minutes=s.max_audio_minutes, duration_sec=round(duration, 1),
        )
    check_upload_allowed(db, user, duration, mode)  # quota / plan limits


def _create_and_enqueue(
    db: Session, storage: Storage, user: User, job_id: uuid.UUID, audio_key: str, filename: str, title: str | None,
    lang: str, mode: str, threshold: int, duration: float, size: int,
) -> JobCreated:
    clean_title = (title or "").strip() or PurePosixPath(filename).stem or "Untitled"
    job = Job(
        id=job_id, user_id=user.id, title=clean_title[:300], lang=lang, mode=mode, threshold=threshold,
        status="queued", progress=0, audio_key=audio_key, original_filename=filename[:500], duration_sec=duration,
    )
    db.add(job)
    db.flush()  # the job row must exist before the activity event that references it
    log_event(db, user.id, "upload", job_id, mode=mode, lang=lang, duration_sec=round(duration, 1), size_bytes=size)
    db.commit()
    try:
        job_service.enqueue_job(job.id)
    except Exception:
        log.exception("could not enqueue job", extra={"job_id": str(job.id)})
        storage.delete(audio_key)
        db.delete(job)
        db.commit()
        raise AppError(503, "queue_unavailable", "The processing queue is unavailable. Try again later.") from None
    return JobCreated(job_id=job.id)


# ------------------------------------------------------------------ read


@router.get("", response_model=Page[JobOut])
def list_jobs(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    status: str | None = None,
    lang: str | None = None,
    q: str | None = Query(None, description="title search"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """The caller's own jobs, newest first (admins see everyone's jobs under /api/admin/jobs)."""
    query = select(Job).where(Job.user_id == user.id)
    if status:
        query = query.where(Job.status == status)
    if lang:
        query = query.where(Job.lang == lang)
    if q:
        query = query.where(func.lower(Job.title).contains(q.strip().lower(), autoescape=True))
    return _paginate(db, query.order_by(Job.created_at.desc()), page, size)


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return get_job_for_user(db, job_id, user)


@router.get("/{job_id}/result", response_model=ResultOut)
def get_result(job_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = get_job_for_user(db, job_id, user)
    if job.status != "done":
        raise AppError(409, "job_not_ready", f"Job is {job.status}, the result is not available.", status=job.status)
    return job_service.build_result(db, job)


@router.get("/{job_id}/export")
def export_job(
    job_id: uuid.UUID,
    format: str = Query("txt", description="txt | md | json | docx"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = get_job_for_user(db, job_id, user)
    if format not in EXPORT_FORMATS:
        raise AppError(422, "unsupported_export_format", f"format must be one of {list(EXPORT_FORMATS)}")
    if job.status != "done":
        raise AppError(409, "job_not_ready", f"Job is {job.status}, nothing to export.", status=job.status)
    result = job_service.build_result(db, job)
    body = export_service.render(result, format)
    log_event(db, user.id, "export", job.id, format=format)
    db.commit()
    filename = export_service.safe_filename(job.title, format)
    return Response(
        content=body, media_type=export_service.CONTENT_TYPES[format],
        headers={"Content-Disposition": export_service.content_disposition(filename)},
    )


@router.get("/{job_id}/audio", response_model=AudioUrlOut)
def get_audio_url(
    job_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    job = get_job_for_user(db, job_id, user)
    if not job.audio_key:
        raise AppError(404, "audio_unavailable", "The audio file is not available.")
    s = get_settings()
    return AudioUrlOut(url=storage.presigned_url(job.audio_key, s.presign_expires_sec), expires_in=s.presign_expires_sec)


# ------------------------------------------------------------------ mutate


@router.post("/{job_id}/retry", status_code=202, response_model=JobOut)
def retry_job(job_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = get_job_for_user(db, job_id, user)
    if job.status != "failed":
        raise AppError(409, "job_not_failed", "Only failed jobs can be retried.", status=job.status)
    if not job.audio_key:
        raise AppError(410, "audio_unavailable", "The audio file is gone, upload it again.")
    owner = job.user if job.user_id != user.id else user
    check_upload_allowed(db, owner, job.duration_sec or 0, job.mode)  # failed jobs were not counted
    job.status, job.progress, job.error = "queued", 0, None
    job.started_at = job.finished_at = None
    db.commit()
    try:
        job_service.enqueue_job(job.id)
    except Exception:
        log.exception("could not enqueue retry", extra={"job_id": str(job.id)})
        job.status, job.error = "failed", "The processing queue is unavailable."
        db.commit()
        raise AppError(503, "queue_unavailable", "The processing queue is unavailable. Try again later.") from None
    return job


@router.delete("/{job_id}", status_code=204)
def delete_job(
    job_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db),
    storage: Storage = Depends(get_storage),
):
    job = get_job_for_user(db, job_id, user)
    audio_key, owner_id = job.audio_key, job.user_id
    log_event(db, owner_id, "delete", None, deleted_job_id=str(job.id), title=job.title, by_admin=owner_id != user.id)
    db.delete(job)  # segments, summaries and timings cascade
    db.commit()
    if audio_key:
        try:
            storage.delete(audio_key)
        except Exception:
            log.exception("could not delete audio object", extra={"key": audio_key})
    return Response(status_code=204)
