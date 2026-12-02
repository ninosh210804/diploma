"""Celery app. Run: celery -A worker.celery_app worker --concurrency=1 [-B for the daily beat task]."""
import os

from celery import Celery
from celery.schedules import crontab
from celery.signals import setup_logging as celery_setup_logging

from core.config import get_settings
from core.logging import setup_logging

settings = get_settings()

# The mock pipeline reads these straight from the environment; mirror .env values for non-docker runs.
os.environ.setdefault("PIPELINE_IMPL", settings.pipeline_impl)
os.environ.setdefault("MOCK_FAIL_STAGE", settings.mock_fail_stage)
os.environ.setdefault("MOCK_STAGE_SECONDS", str(settings.mock_stage_seconds))

celery_app = Celery("summyai", broker=settings.redis_url, include=["worker.tasks"])
celery_app.conf.update(
    worker_concurrency=1,             # the GPU handles one job at a time
    worker_prefetch_multiplier=1,     # don't hoard queued jobs
    task_acks_late=True,              # a crashed worker's job is re-delivered
    task_reject_on_worker_lost=True,
    broker_connection_retry_on_startup=True,
    # publishing from the API while Redis is down must fail fast (the API answers 503 queue_unavailable)
    task_publish_retry_policy={"max_retries": 1, "interval_start": 0, "interval_step": 0.2, "interval_max": 0.5},
    broker_connection_timeout=2,
    broker_transport_options={
        "visibility_timeout": 6 * 3600,  # jobs can run for a long time
        # how long an idle worker blocks per poll (kombu turns it into the BRPOP timeout); see BROKER_POLLING_INTERVAL
        "polling_interval": settings.broker_polling_interval,
    },
    task_ignore_result=True,          # state lives in PostgreSQL, not in a Celery result backend
    timezone="UTC",
    beat_schedule={
        "expire-subscriptions-daily": {"task": "summyai.expire_subscriptions", "schedule": crontab(hour=0, minute=5)},
        "recover-orphaned-jobs": {"task": "summyai.recover_orphans", "schedule": 60.0},
    },
)


@celery_setup_logging.connect
def _configure_logging(**_):
    setup_logging(settings.log_level)
