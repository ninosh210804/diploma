"""Celery tasks: run the pipeline for a job; daily subscription expiry."""
import logging
import os
import threading
import uuid
from pathlib import PurePosixPath

from celery.signals import worker_process_init, worker_ready
from sqlalchemy import update

from core.audio import probe_duration
from core.config import get_settings
from core.db import SessionLocal
from core.storage import Storage, get_storage
from models import Job
from models.job import RUNNING_STATUSES
from models.types import utcnow
from pipeline import PipelineError, get_pipeline
from services.jobs import mark_failed, recover_orphaned_jobs, save_result
from services.plans import expire_due_subscriptions
from worker.celery_app import celery_app
from worker.progress import ProgressTracker

log = logging.getLogger(__name__)


@worker_process_init.connect
def _preload_pipeline(**_):
    """Models are loaded once per worker process (the real pipeline caches them inside get_pipeline())."""
    try:
        get_pipeline()
        log.info("pipeline ready", extra={"impl": os.getenv("PIPELINE_IMPL", "mock")})
    except Exception:
        log.exception("could not load the pipeline implementation")


class Heartbeat:
    """Context manager: while a job runs, periodically stamps `jobs.heartbeat_at` from a background thread."""

    def __init__(self, job_id: uuid.UUID, interval_sec: float):
        self._job_id, self._interval = job_id, interval_sec
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"heartbeat-{job_id}", daemon=True)

    def _beat(self) -> None:
        try:
            with SessionLocal() as db:
                db.execute(update(Job).where(Job.id == self._job_id, Job.status.in_(RUNNING_STATUSES)).values(heartbeat_at=utcnow()))
                db.commit()
        except Exception:
            log.warning("heartbeat write failed", exc_info=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._beat()

    def __enter__(self) -> "Heartbeat":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def _claim(job_id: uuid.UUID) -> tuple[str, dict | None]:
    """Atomically move queued -> transcribing, so a job is never processed twice (e.g. a stale re-delivered message).

    Returns ("claimed", params) or (reason, None) where reason is "missing" | "done" | "skipped".
    """
    with SessionLocal() as db:
        now = utcnow()
        claimed = db.execute(
            update(Job).where(Job.id == job_id, Job.status == "queued")
            .values(status="transcribing", progress=0, error=None, started_at=now, finished_at=None, heartbeat_at=now)
        ).rowcount
        db.commit()
        job = db.get(Job, job_id)
        if job is None:
            return "missing", None
        if not claimed:
            return ("done" if job.status == "done" else "skipped"), None
        if not job.audio_key:
            mark_failed(db, job, "The audio file is missing.")
            return "skipped", None
        return "claimed", {
            "audio_key": job.audio_key, "lang": job.lang, "mode": job.mode, "threshold": job.threshold,
            "duration_sec": job.duration_sec,
        }


def _verify_duration(job_id: uuid.UUID, path: str, claimed: float | None, max_minutes: int) -> str | None:
    """Direct uploads report the duration measured in the browser. Measure the real file: correct the stored duration
    (it counts against the monthly quota) and refuse audio over the limit. Returns an error message or None."""
    measured = probe_duration(path)
    if measured is None:  # not readable here; the pipeline reports a proper error if the audio is really broken
        return None
    if measured > max_minutes * 60 + 5:
        return f"Audio is longer than {max_minutes} minutes."
    if claimed is None or abs(measured - claimed) > 1.0:
        with SessionLocal() as db:
            db.execute(update(Job).where(Job.id == job_id).values(duration_sec=measured))
            db.commit()
    return None


def run_job(job_id: uuid.UUID, storage: Storage | None = None, pipeline=None) -> str:
    """Process one job end to end. Returns the final status. Importable and testable without Celery."""
    storage = storage or get_storage()
    settings = get_settings()
    outcome, params = _claim(job_id)
    if params is None:
        if outcome == "missing":
            log.warning("job disappeared before processing", extra={"job_id": str(job_id)})
        return outcome
    audio_key, lang, mode, threshold = params["audio_key"], params["lang"], params["mode"], params["threshold"]

    tmp_path = None
    try:
        run = pipeline or get_pipeline()
        tracker = ProgressTracker(SessionLocal, job_id, mode, settings.progress_write_interval_sec)
        with Heartbeat(job_id, settings.job_heartbeat_sec):  # covers the download too (big files, slow disks)
            tmp_path = storage.download_to_temp(audio_key, suffix=PurePosixPath(audio_key).suffix)
            problem = _verify_duration(job_id, tmp_path, params["duration_sec"], settings.max_audio_minutes)
            if problem:
                _fail(job_id, problem)
                return "failed"
            result = run(tmp_path, lang, mode, threshold, on_progress=tracker)
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            if job is None:  # deleted while processing: drop the result
                return "missing"
            save_result(db, job, result)
        return "done"
    except PipelineError as exc:
        log.warning("pipeline failed", extra={"job_id": str(job_id), "stage": exc.stage, "error": exc.message})
        _fail(job_id, f"Processing failed at the {exc.stage} stage: {exc.message}", exc.stage)
    except Exception as exc:
        log.exception("job crashed", extra={"job_id": str(job_id)})
        _fail(job_id, f"Unexpected error: {type(exc).__name__}: {str(exc)[:200]}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return "failed"


def _fail(job_id: uuid.UUID, message: str, stage: str | None = None) -> None:
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if job is not None:
            mark_failed(db, job, message, stage)


@celery_app.task(name="summyai.process_job")
def process_job(job_id: str) -> str:
    return run_job(uuid.UUID(job_id))


@celery_app.task(name="summyai.recover_orphans")
def recover_orphans() -> int:
    with SessionLocal() as db:
        return len(recover_orphaned_jobs(db, get_settings().job_stale_sec))


@worker_ready.connect
def _recover_on_start(**_):
    """A worker (re)starting is the most likely moment to find jobs whose previous worker died."""
    try:
        recover_orphans()
    except Exception:
        log.exception("orphan recovery failed at worker start")


@celery_app.task(name="summyai.expire_subscriptions")
def expire_subscriptions() -> int:
    with SessionLocal() as db:
        n = expire_due_subscriptions(db)
    log.info("expired subscriptions", extra={"count": n})
    return n
