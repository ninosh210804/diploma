"""MinIO (S3-compatible) client wrapper: upload, download to temp file, presigned URL, delete."""
import logging
import os
import tempfile
from datetime import timedelta
from functools import lru_cache
from urllib.parse import urlparse

import urllib3
from minio import Minio
from minio.error import S3Error

from core.config import Settings, get_settings

log = logging.getLogger(__name__)


def _http_client() -> urllib3.PoolManager:
    """Fail fast when MinIO is down (default minio retries block for ~30 s) but allow slow multi-GB transfers."""
    return urllib3.PoolManager(
        timeout=urllib3.Timeout(connect=5.0, read=300.0),
        retries=urllib3.Retry(total=2, backoff_factor=0.3, status_forcelist=[500, 502, 503, 504]),
    )


def _probe_http_client() -> urllib3.PoolManager:
    """For /api/health: no retries, short timeouts, so a dead MinIO is reported in ~2 s instead of ~20 s."""
    return urllib3.PoolManager(timeout=urllib3.Timeout(connect=2.0, read=3.0), retries=urllib3.Retry(total=0))


def _client(endpoint_url: str, settings: Settings, http_client: urllib3.PoolManager | None = None) -> Minio:
    parsed = urlparse(endpoint_url)
    return Minio(
        parsed.netloc,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        secure=parsed.scheme == "https",
        region=settings.s3_region,  # known region => presigning needs no network round trip
        http_client=http_client or _http_client(),
    )


class Storage:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.bucket = self.settings.s3_bucket
        self.client = _client(self.settings.s3_endpoint, self.settings)
        self._probe = _client(self.settings.s3_endpoint, self.settings, _probe_http_client())
        # Presigned URLs are signed for a host; the browser must reach that host (localhost:9000), while
        # containers talk to minio:9000. Signing needs no connection, so a second client is cheap.
        self.public_client = _client(self.settings.presign_endpoint, self.settings)

    def ensure_bucket(self) -> None:
        if not self.client.bucket_exists(self.bucket):
            try:
                self.client.make_bucket(self.bucket)
                log.info("created bucket", extra={"bucket": self.bucket})
            except S3Error as exc:  # created concurrently by another process
                if exc.code not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                    raise

    def upload_file(self, key: str, path: str, content_type: str = "application/octet-stream") -> None:
        self.client.fput_object(self.bucket, key, path, content_type=content_type)

    def download_to_temp(self, key: str, suffix: str = "") -> str:
        fd, tmp = tempfile.mkstemp(prefix="summyai_", suffix=suffix)
        os.close(fd)
        try:
            self.client.fget_object(self.bucket, key, tmp)
        except Exception:
            os.unlink(tmp)
            raise
        return tmp

    def presigned_url(self, key: str, expires_sec: int | None = None) -> str:
        return self.public_client.presigned_get_object(
            self.bucket, key, expires=timedelta(seconds=expires_sec or self.settings.presign_expires_sec)
        )

    def presigned_put_url(self, key: str, expires_sec: int) -> str:
        """URL the browser PUTs the file to directly (big uploads can't pass through serverless functions)."""
        return self.public_client.presigned_put_object(self.bucket, key, expires=timedelta(seconds=expires_sec))

    def object_size(self, key: str) -> int | None:
        """Size in bytes, or None if there is no such object."""
        try:
            return self.client.stat_object(self.bucket, key).size
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchObject", "NotFound"):
                return None
            raise

    def delete(self, key: str) -> None:
        try:
            self.client.remove_object(self.bucket, key)
        except S3Error as exc:
            if exc.code != "NoSuchKey":
                raise

    def ping(self) -> None:
        self._probe.bucket_exists(self.bucket)


@lru_cache
def get_storage() -> Storage:
    return Storage()
