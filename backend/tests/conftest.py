"""Test setup: SQLite database, a fake object storage, the mock pipeline with zero sleeps. No Docker needed."""
import math
import os
import struct
import tempfile
import wave
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="summyai_tests_")
os.environ.update(
    # set TEST_DATABASE_URL=postgresql+psycopg://... to run the suite against PostgreSQL (CI does)
    DATABASE_URL=os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{_TMP}/test.db",
    JWT_SECRET="test-secret-test-secret-test-secret-123456",
    PIPELINE_IMPL="mock",
    MOCK_STAGE_SECONDS="0",
    MAX_UPLOAD_MB="5",
    MAX_AUDIO_MINUTES="120",
    ADMIN_EMAIL="admin@example.com",
    ADMIN_PASSWORD="AdminPass123!",
    REDIS_URL="redis://127.0.0.1:1/0",  # unreachable on purpose: nothing may depend on Redis in tests
    PROGRESS_WRITE_INTERVAL_SEC="0",
)
os.environ.pop("MOCK_FAIL_STAGE", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.db import Base, SessionLocal, engine  # noqa: E402
from core.ratelimit import RateLimiter, get_login_limiter  # noqa: E402
from core.storage import get_storage  # noqa: E402
from main import app  # noqa: E402
from services import jobs as job_service  # noqa: E402
from services.plans import ensure_default_plans  # noqa: E402
from services.users import create_user  # noqa: E402


class FakeStorage:
    """Same interface as core.storage.Storage, backed by a local directory."""

    def __init__(self, root: Path):
        self.root = root
        self.deleted: list[str] = []

    def _p(self, key: str) -> Path:
        return self.root / key

    def ensure_bucket(self): ...
    def ping(self): ...

    def upload_file(self, key, path, content_type="application/octet-stream"):
        self._p(key).parent.mkdir(parents=True, exist_ok=True)
        self._p(key).write_bytes(Path(path).read_bytes())

    def download_to_temp(self, key, suffix=""):
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        Path(tmp).write_bytes(self._p(key).read_bytes())
        return tmp

    def presigned_url(self, key, expires_sec=None):
        return f"http://minio.test/{key}?sig=x"

    def presigned_put_url(self, key, expires_sec):
        return f"http://minio.test/{key}?put-sig=x"

    def object_size(self, key):
        return self._p(key).stat().st_size if self._p(key).exists() else None

    def put_bytes(self, key, data: bytes):  # test helper: what the browser's PUT to the presigned URL does
        self._p(key).parent.mkdir(parents=True, exist_ok=True)
        self._p(key).write_bytes(data)

    def delete(self, key):
        self.deleted.append(key)
        self._p(key).unlink(missing_ok=True)

    def exists(self, key):
        return self._p(key).exists()


def make_wav(path: Path, seconds: float, rate: int = 8000) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frame = struct.pack("<h", int(3000 * math.sin(2 * math.pi * 440 / rate)))
        w.writeframes(frame * int(rate * seconds))
    return path


@pytest.fixture(autouse=True)
def _db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        ensure_default_plans(db)
    yield


@pytest.fixture
def storage(tmp_path):
    fake = FakeStorage(tmp_path / "bucket")
    app.dependency_overrides[get_storage] = lambda: fake
    import main
    import worker.tasks as tasks

    originals = (tasks.get_storage, main.get_storage)
    tasks.get_storage = main.get_storage = lambda: fake  # worker + startup bucket check
    yield fake
    tasks.get_storage, main.get_storage = originals
    app.dependency_overrides.pop(get_storage, None)


@pytest.fixture
def queue(monkeypatch):
    """Capture enqueued job ids instead of talking to Redis; tests run the worker function explicitly."""
    enqueued: list = []
    monkeypatch.setattr(job_service, "enqueue_job", lambda job_id: enqueued.append(job_id))
    return enqueued


@pytest.fixture
def client(storage, queue):
    limiter = RateLimiter(None)  # in-memory only
    app.dependency_overrides[get_login_limiter] = lambda: limiter
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(get_login_limiter, None)


@pytest.fixture
def make_user():
    def _make(email="user@example.com", password="Password123!", name="Test User", role="user", plan="free"):
        with SessionLocal() as db:
            user = create_user(db, email, password, name, role=role, plan_code=plan)
            return user.id

    return _make


@pytest.fixture
def login(client):
    def _login(email="user@example.com", password="Password123!") -> TestClient:
        r = client.post("/api/auth/login", json={"email": email, "password": password})
        assert r.status_code == 200, r.text
        return client

    return _login


@pytest.fixture
def user_client(client, make_user, login):
    make_user()
    return login()


@pytest.fixture
def wav(tmp_path):
    def _wav(seconds=60, name="sample.wav", rate=8000):
        return make_wav(tmp_path / name, seconds, rate)

    return _wav


@pytest.fixture
def upload(wav):
    def _upload(client, seconds=60, lang="en", mode="filtered", rate=8000, **extra):
        path = wav(seconds, rate=rate)
        with open(path, "rb") as fh:
            files = {"file": (extra.pop("filename", "sample.wav"), fh, "audio/wav")}
            return client.post("/api/jobs", files=files, data={"lang": lang, "mode": mode, **extra})

    return _upload
