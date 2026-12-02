"""Application settings, read from environment variables (see .env.example)."""
from functools import lru_cache
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_database_url(url: str) -> str:
    """Hosted Postgres (Neon, the Vercel integration) hands out `postgres://` / `postgresql://` URLs; SQLAlchemy needs the
    psycopg 3 driver spelled out."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def normalize_redis_url(url: str) -> str:
    """Celery refuses a TLS (`rediss://`, e.g. Upstash) URL without `ssl_cert_reqs`; default to verifying the certificate."""
    if not url.startswith("rediss://"):
        return url
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))
    query.setdefault("ssl_cert_reqs", "required")
    return urlunsplit(parts._replace(query=urlencode(query)))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # infrastructure
    database_url: str = "postgresql+psycopg://summyai:summyai@localhost:5432/summyai"
    # seconds to wait for a database connection; serverless Postgres (Neon) can take a few seconds to wake up
    db_connect_timeout: int = 3
    # REDIS_URL, or KV_URL as set by the Upstash integration on Vercel
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias=AliasChoices("redis_url", "kv_url"))
    # seconds an idle worker blocks on Redis per poll. 1 = instant shutdown in dev; ~30 keeps a hosted Redis that bills
    # per command (Upstash) cheap. New jobs are picked up immediately either way.
    broker_polling_interval: float = 1.0
    s3_endpoint: str = "http://localhost:9000"
    # Endpoint the *browser* uses for presigned URLs (inside docker `s3_endpoint` is http://minio:9000).
    s3_public_endpoint: str = ""
    s3_bucket: str = "summyai"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_region: str = "us-east-1"
    presign_expires_sec: int = 3600
    presign_upload_expires_sec: int = 3 * 3600  # a 500 MB upload on a slow connection

    # upload limits
    max_upload_mb: int = 500
    max_audio_minutes: int = 120

    # pipeline
    pipeline_impl: str = "mock"
    mock_fail_stage: str = ""
    mock_stage_seconds: float = 3.0

    # web
    cors_origins: str = "http://localhost:5173"
    log_level: str = "INFO"

    # auth
    jwt_secret: str = "change-me-in-production"
    jwt_expire_minutes: int = 60 * 24 * 7
    cookie_name: str = "access_token"
    cookie_secure: bool = False
    login_rate_limit_attempts: int = 5
    login_rate_limit_window_sec: int = 900

    # bootstrap / seed
    admin_email: str = "admin@summyai.kz"
    admin_password: str = "ChangeMe123!"
    admin_name: str = "Admin"
    seed_on_start: bool = False

    # worker
    progress_write_interval_sec: float = Field(default=1.0, description="throttle for progress writes")
    job_heartbeat_sec: float = Field(default=15.0, description="how often a running job proves that its worker is alive")
    job_stale_sec: int = Field(default=120, description="a running job without a heartbeat for this long is failed (retryable)")

    @field_validator("database_url")
    @classmethod
    def _db_url(cls, v: str) -> str:
        return normalize_database_url(v)

    @field_validator("redis_url")
    @classmethod
    def _redis_url(cls, v: str) -> str:
        return normalize_redis_url(v)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def presign_endpoint(self) -> str:
        return self.s3_public_endpoint or self.s3_endpoint


@lru_cache
def get_settings() -> Settings:
    return Settings()
