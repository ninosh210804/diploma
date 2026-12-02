"""Request/response schemas. The OpenAPI schema generated from these feeds the frontend types."""
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from pipeline.interface import Lang, Mode, Segment, Summaries  # the ML contract types, reused as-is

T = TypeVar("T")

JobStatus = Literal["queued", "transcribing", "scoring", "summarizing", "done", "failed"]
Role = Literal["user", "admin"]
UserStatus = Literal["active", "blocked"]
SubscriptionStatus = Literal["active", "expired", "cancelled"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ErrorOut(BaseModel):
    code: str
    message: str
    details: dict | None = None


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    size: int
    pages: int


# ---------------------------------------------------------------- auth / profile


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=1, max_length=200)


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class PlanOut(ORM):
    id: int
    code: str
    name: str
    monthly_minutes: int
    max_file_minutes: int
    compare_mode_allowed: bool
    price: Decimal


class UserOut(ORM):
    id: uuid.UUID
    email: str
    name: str
    role: Role
    status: UserStatus
    created_at: datetime
    last_login_at: datetime | None


class MeOut(UserOut):
    plan: PlanOut
    minutes_used: float
    minutes_left: float
    expires_at: datetime | None = Field(description="subscription expiry; null for plans that never expire")


# ---------------------------------------------------------------- jobs


class JobOut(ORM):
    """Status of one job (GET /api/jobs/{id}) and a row of the history list."""

    id: uuid.UUID
    title: str
    lang: Lang
    mode: Mode
    threshold: int
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    error: str | None
    duration_sec: float | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class JobCreated(BaseModel):
    job_id: uuid.UUID


class UploadUrlIn(BaseModel):
    filename: str = Field(max_length=500)
    size: int = Field(description="file size in bytes")
    # optional, for an early answer before a long upload: same checks as /jobs/from-upload
    duration_sec: float | None = Field(default=None, gt=0)
    mode: str | None = None


class UploadUrlOut(BaseModel):
    upload_url: str = Field(description="PUT the file body here (no other headers needed besides Content-Type)")
    upload_key: str
    expires_in: int


class JobFromUploadIn(BaseModel):
    upload_key: str = Field(max_length=200)
    filename: str = Field(max_length=500)
    lang: str
    mode: str
    title: str | None = Field(default=None, max_length=300)
    threshold: int = 2
    # measured in the browser; when missing the API downloads the file and measures it
    duration_sec: float | None = Field(default=None, gt=0)


class WordCounts(BaseModel):
    filtered: int | None = None
    baseline: int | None = None


class ResultStats(BaseModel):
    """Comparison stats (B9) used by the compare view and the thesis."""

    segments_total: int
    segments_kept: int
    segments_dropped: int
    kept_pct_segments: float = Field(description="0-100")
    duration_total_sec: float
    duration_kept_sec: float
    kept_pct_duration: float = Field(description="0-100, share of the transcript duration that was kept")
    summary_words: WordCounts
    timings_sec: dict[str, float]
    processing_sec: dict[str, float | None] = Field(
        description="total processing time per variant: filtered = transcribing+scoring+summarizing_filtered, "
        "baseline = transcribing+summarizing_baseline"
    )


class ResultOut(BaseModel):
    """PipelineResult (contract shape) plus job info and comparison stats."""

    job_id: uuid.UUID
    title: str
    mode: Mode
    threshold: int
    language: Lang
    duration_sec: float
    segments: list[Segment]
    summaries: Summaries
    timings_sec: dict[str, float]
    stats: ResultStats


class AudioUrlOut(BaseModel):
    url: str
    expires_in: int


# ---------------------------------------------------------------- admin


class ActivityOut(ORM):
    id: int
    type: str
    job_id: uuid.UUID | None
    meta: dict
    created_at: datetime
    user_id: uuid.UUID
    user_email: str | None = None
    user_name: str | None = None


class SubscriptionOut(BaseModel):
    id: int
    user_id: uuid.UUID
    user_email: str | None = None
    user_name: str | None = None
    plan: PlanOut
    status: SubscriptionStatus
    started_at: datetime
    expires_at: datetime | None
    assigned_by: uuid.UUID | None
    assigned_by_email: str | None = None
    note: str | None = None


class AdminJobOut(JobOut):
    user_id: uuid.UUID
    user_email: str | None = None
    user_name: str | None = None


class AdminUserRow(BaseModel):
    id: uuid.UUID
    email: str
    name: str
    role: Role
    status: UserStatus
    plan: PlanOut
    plan_expires_at: datetime | None
    minutes_used: float
    jobs_count: int
    last_active_at: datetime | None
    created_at: datetime


class AdminUserDetail(AdminUserRow):
    last_login_at: datetime | None
    subscriptions: list[SubscriptionOut]
    recent_jobs: list[AdminJobOut]


class AdminUserPatch(BaseModel):
    status: UserStatus | None = None
    role: Role | None = None


class AdminUserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    role: Role = "user"
    plan: str = "free"


class AssignSubscriptionIn(BaseModel):
    plan: str = Field(description="plan code, e.g. 'free' or 'pro'")
    expires_at: datetime | None = None
    note: str | None = Field(default=None, max_length=1000)


class DayCount(BaseModel):
    date: str
    count: int


class PlanCount(BaseModel):
    plan: str
    name: str
    count: int


class AdminStats(BaseModel):
    total_users: int
    active_users_7d: int
    active_users_30d: int
    jobs_today: int
    jobs_total_30d: int
    jobs_per_day: list[DayCount]
    failed_jobs: int
    failure_rate: float = Field(description="percent of finished jobs (done+failed) in the last 30 days")
    audio_minutes_processed: float = Field(description="all-time, successfully processed")
    audio_minutes_this_month: float
    users_per_plan: list[PlanCount]
    recent_activity: list[ActivityOut]
    expiring_subscriptions: list[SubscriptionOut]


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]
