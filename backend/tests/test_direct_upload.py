"""Direct-to-storage uploads (used on Vercel): POST /api/jobs/upload-url -> PUT to storage -> POST /api/jobs/from-upload."""
import uuid

from sqlalchemy import select

from core.config import get_settings, normalize_database_url, normalize_redis_url
from core.db import SessionLocal
from models import Job
from worker.tasks import run_job


def err(r):
    return r.status_code, r.json()["code"]


def presign(client, filename="talk.wav", size=1000, **extra):
    return client.post("/api/jobs/upload-url", json={"filename": filename, "size": size, **extra})


def direct_upload(client, storage, wav_path, duration=None, lang="en", mode="filtered", **extra):
    data = wav_path.read_bytes()
    r = presign(client, filename=wav_path.name, size=len(data))
    assert r.status_code == 200, r.text
    key = r.json()["upload_key"]
    storage.put_bytes(key, data)  # the browser's PUT
    body = {"upload_key": key, "filename": wav_path.name, "lang": lang, "mode": mode, **extra}
    if duration is not None:
        body["duration_sec"] = duration
    return client.post("/api/jobs/from-upload", json=body), key


def test_presign_requires_login(client):
    assert err(presign(client)) == (401, "not_authenticated")


def test_presign_returns_a_key_owned_by_the_user(user_client):
    r = presign(user_client)
    assert r.status_code == 200, r.text
    body = r.json()
    me = user_client.get("/api/me").json()
    assert body["upload_key"].startswith(f"audio/{me['id']}/") and body["upload_key"].endswith(".wav")
    assert "put-sig" in body["upload_url"] and body["expires_in"] > 0


def test_presign_validates_before_the_upload(user_client):
    assert err(presign(user_client, filename="notes.txt")) == (415, "unsupported_format")
    assert err(presign(user_client, size=0)) == (422, "invalid_audio")
    assert err(presign(user_client, size=get_settings().max_upload_bytes + 1)) == (413, "file_too_large")
    assert err(presign(user_client, duration_sec=31 * 60)) == (403, "file_too_long_for_plan")  # free plan: 30 min
    assert err(presign(user_client, duration_sec=60, mode="both")) == (403, "plan_feature_unavailable")
    assert err(presign(user_client, mode="nope")) == (422, "invalid_mode")


def test_happy_path_with_browser_duration(user_client, storage, queue, wav):
    r, key = direct_upload(user_client, storage, wav(60), duration=60.0, title="  Talk  ")
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert key.endswith(f"/{job_id}.wav") and [str(j) for j in queue] == [job_id]
    with SessionLocal() as db:
        job = db.scalar(select(Job))
        assert job.status == "queued" and job.title == "Talk" and job.audio_key == key and job.duration_sec == 60.0


def test_without_browser_duration_the_api_measures_it(user_client, storage, wav):
    r, _ = direct_upload(user_client, storage, wav(42))
    assert r.status_code == 202, r.text
    with SessionLocal() as db:
        assert 41 < db.scalar(select(Job)).duration_sec < 43


def test_missing_upload(user_client):
    key = presign(user_client).json()["upload_key"]
    r = user_client.post("/api/jobs/from-upload", json={"upload_key": key, "filename": "a.wav", "lang": "en", "mode": "filtered"})
    assert err(r) == (422, "upload_missing")


def test_cannot_claim_someone_elses_upload(client, make_user, login, storage, wav):
    make_user("a@example.com")
    make_user("b@example.com")
    login("a@example.com")
    key = presign(client).json()["upload_key"]
    storage.put_bytes(key, wav(10).read_bytes())
    login("b@example.com")
    r = client.post("/api/jobs/from-upload", json={"upload_key": key, "filename": "a.wav", "lang": "en", "mode": "filtered"})
    assert err(r) == (422, "invalid_upload")
    assert storage.exists(key)  # not deleted by the wrong user


def test_upload_key_can_be_used_once(user_client, storage, wav):
    r, key = direct_upload(user_client, storage, wav(10), duration=10.0)
    assert r.status_code == 202
    again = user_client.post("/api/jobs/from-upload", json={"upload_key": key, "filename": "a.wav", "lang": "en", "mode": "filtered"})
    assert err(again) == (409, "upload_already_used")


def test_rejected_upload_is_deleted(user_client, storage, wav):
    r, key = direct_upload(user_client, storage, wav(10), duration=31 * 60.0)  # over the free plan's 30 min per file
    assert err(r) == (403, "file_too_long_for_plan")
    assert key in storage.deleted


def test_bad_params(user_client, storage, wav):
    r, _ = direct_upload(user_client, storage, wav(10), duration=10.0, lang="de")
    assert err(r) == (422, "invalid_language")


def test_worker_corrects_a_wrong_browser_duration(user_client, storage, wav):
    r, _ = direct_upload(user_client, storage, wav(30), duration=10.0)
    job_id = uuid.UUID(r.json()["job_id"])
    assert run_job(job_id) == "done"
    with SessionLocal() as db:
        assert 29 < db.get(Job, job_id).duration_sec < 31


def test_worker_refuses_audio_over_the_limit(user_client, storage, wav, monkeypatch):
    r, _ = direct_upload(user_client, storage, wav(90), duration=50.0)  # browser under-reported
    job_id = uuid.UUID(r.json()["job_id"])
    monkeypatch.setattr(get_settings(), "max_audio_minutes", 1)
    assert run_job(job_id) == "failed"
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        assert job.status == "failed" and "longer than 1 minutes" in job.error


def test_hosted_service_urls_are_normalized():
    assert normalize_database_url("postgresql://u:p@ep-x-pooler.eu.aws.neon.tech/db?sslmode=require") == (
        "postgresql+psycopg://u:p@ep-x-pooler.eu.aws.neon.tech/db?sslmode=require"
    )
    assert normalize_database_url("postgres://u:p@h/db").startswith("postgresql+psycopg://")
    assert normalize_database_url("sqlite:///x.db") == "sqlite:///x.db"
    assert normalize_redis_url("rediss://default:pw@x.upstash.io:6379") == "rediss://default:pw@x.upstash.io:6379?ssl_cert_reqs=required"
    assert normalize_redis_url("rediss://h:6379/0?ssl_cert_reqs=none").endswith("ssl_cert_reqs=none")
    assert normalize_redis_url("redis://localhost:6379/0") == "redis://localhost:6379/0"
