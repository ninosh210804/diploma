# SummyAI

Upload a long recording (up to 2 hours) in **English, Russian or Kazakh**. SummyAI transcribes it, scores every
transcript segment for importance on a **0–4 scale**, and summarizes only the important segments. It can also build a
*baseline* summary from the full transcript, so the two can be compared side by side.

This repository is the web application (frontend + backend + worker) of the diploma project. It runs completely on a
laptop with a **mock ML pipeline**; the real pipeline (WhisperX → importance model → summarizer) drops in later through
one environment variable, without changing the API or the UI.

| | |
| --- | --- |
| ![Landing](docs/screenshots/01-landing.png) | ![Upload](docs/screenshots/03-upload.png) |
| ![Processing](docs/screenshots/04-processing.png) | ![Results: compare mode](docs/screenshots/06-results-compare.png) |
| ![Transcript with importance badges](docs/screenshots/07-results-transcript.png) | ![Kazakh UI](docs/screenshots/09-results-kazakh-ui.png) |

More screens: [login](docs/screenshots/02-login.png), [history](docs/screenshots/05-history.png),
[profile](docs/screenshots/08-profile.png) · admin: [dashboard](docs/screenshots/10-admin-dashboard.png),
[users](docs/screenshots/11-admin-users.png), [user detail](docs/screenshots/12-admin-user-detail.png),
[change plan](docs/screenshots/13-admin-change-plan.png), [subscriptions](docs/screenshots/14-admin-subscriptions.png),
[jobs](docs/screenshots/15-admin-jobs.png).

## Importance scale

| Score | Meaning |
| --- | --- |
| 0 | Noise, filler, backchannel |
| 1 | Supporting detail |
| 2 | Useful information |
| 3 | Key information |
| 4 | Core point |

Segments with `score >= threshold` (default 2) are *kept* and go to the summarizer.

## Architecture

```mermaid
flowchart LR
    B[Browser<br/>React + TS + Vite] -- "/api (cookie JWT)" --> API[FastAPI<br/>uvicorn]
    B -. "presigned URL<br/>(audio playback)" .-> S3[(MinIO / S3)]
    API -- SQLAlchemy --> PG[(PostgreSQL 16)]
    API -- "upload audio" --> S3
    API -- "enqueue job" --> R[(Redis)]
    R --> W[Celery worker<br/>concurrency 1]
    W -- "download audio" --> S3
    W -- "run_pipeline()" --> P{{pipeline<br/>mock or real}}
    W -- "status, progress,<br/>segments, summaries" --> PG
    B -- "poll GET /api/jobs/id" --> API
```

1. `POST /api/jobs` validates the file (type, size, **duration read on the server**, plan limits), streams it to MinIO,
   creates a `jobs` row, enqueues a Celery task and returns `202 {job_id}`.
2. The worker downloads the audio, calls `get_pipeline()(…)` and maps `on_progress(stage, fraction)` to the job's
   `status` + `progress` (writes throttled to ~1/s). Segments, summaries and timings are saved in **one transaction**.
3. The frontend polls `GET /api/jobs/{id}` every 2.5 s and shows the stages *Uploading → Transcribing → Scoring
   importance → Summarizing*. The user can leave the page and come back later.

## Quick start

Requirements: Docker with Compose. No GPU needed.

```bash
cp .env.example .env        # optional: every value has the same default in docker-compose.yml
docker compose up --build
```

| What | URL |
| --- | --- |
| App | http://localhost:5173 |
| API docs (OpenAPI / Swagger) | http://localhost:8000/docs |
| Health (DB, Redis, MinIO) | http://localhost:8000/api/health |
| MinIO console | http://localhost:9001 (`minioadmin` / `minioadmin`) |

The first start runs the Alembic migrations and the seed script, which creates:

| Account | Email | Password | Plan |
| --- | --- | --- | --- |
| Admin | `ADMIN_EMAIL` (`admin@summyai.kz`) | `ADMIN_PASSWORD` (`ChangeMe123!`) | Free (admin role) |
| Demo user | `demo.free@summyai.kz` | `Demo12345!` | Free |
| Demo user | `demo.pro@summyai.kz` | `Demo12345!` | Pro (30 days) |

…plus **three finished demo jobs** (one per language: EN compare mode, RU filtered, KK baseline) so History and Results
can be explored without uploading anything. Change the passwords in `.env` before exposing the stack anywhere.

### MinIO image

The spec uses `minio/minio`, but **that image is no longer published on Docker Hub**, so `docker compose up` fails at
the pull step unless you provide an image. Set `MINIO_IMAGE` in `.env` to a MinIO build you trust (a mirror you already
use, an image you built from the MinIO sources, or another S3-compatible server). The code only uses the S3 API
(bucket, put/get/delete, presigned GET), so any S3-compatible server works; the compose service expects the MinIO
command line (`server /data --console-address ":9001"`) and the `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` variables.

## Plans, limits and quotas

| Plan | Audio per month | Max file length | Compare mode | Price (display only) |
| --- | --- | --- | --- | --- |
| Free | 60 min | 30 min | no | 0 |
| Pro | 600 min | 120 min | yes | 9.99 |

Placeholder numbers from the spec, seeded by `services/plans.py`. There are no payments: an admin assigns a plan with an
expiry date. Rules worth knowing:

* Minutes used = sum of `duration_sec` of the user's jobs created **this calendar month (UTC)**. Failed jobs do not
  consume quota; deleting a job gives its minutes back.
* The upload endpoint checks, in this order: `file_too_long_for_plan`, `plan_feature_unavailable` (compare mode),
  `quota_exceeded`.
* Subscriptions past `expires_at` are marked `expired` lazily (on `/api/me`, uploads and admin lists) and by a daily
  Celery beat task (the dev worker runs with `-B`); the user then falls back to a new Free subscription.
* New users get Free. Replaced subscriptions are marked `cancelled`, so the user detail page shows a full history.

## API

Interactive docs: `/docs`. Auth is a JWT in an **httpOnly cookie** (`access_token`, SameSite=Lax). Admin routes return
`403 forbidden` for non-admins. Lists are paginated: `{items, total, page, size, pages}` (`?page`, `?size`).

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/auth/register` · `/login` · `/logout` | Register (Free plan) / log in (rate limited) / log out |
| GET | `/api/me` | Profile, plan, minutes used / left this month, expiry |
| POST | `/api/jobs` | Multipart upload (`file`, `lang`, `mode`, `title?`, `threshold?`) → `202 {job_id}` |
| GET | `/api/jobs` | Own jobs, newest first (`?page ?status ?lang ?q`) |
| GET | `/api/jobs/{id}` | Status `queued / transcribing / scoring / summarizing / done / failed`, `progress` 0–100, `error` |
| GET | `/api/jobs/{id}/result` | Pipeline result + comparison `stats`; `409 job_not_ready` until done |
| GET | `/api/jobs/{id}/export?format=txt\|md\|json\|docx` | Summary + transcript (filtered-out segments are marked) |
| GET | `/api/jobs/{id}/audio` | Presigned MinIO URL for playback |
| POST | `/api/jobs/{id}/retry` · DELETE `/api/jobs/{id}` | Re-queue a failed job / delete job, results and audio |
| GET | `/api/health` | DB, Redis, MinIO checks (503 if any is down) |
| GET | `/api/admin/stats` · `/users` · `/users/{id}` · `/users/{id}/activity` · `/subscriptions` · `/jobs` · `/plans` · `/activity` | Admin panel data |
| PATCH | `/api/admin/users/{id}` | Block / unblock, change role |
| POST | `/api/admin/users/{id}/subscription` · `/api/admin/users` | Assign a plan with expiry / add a user |

**Errors** always have one shape, `{"code": "...", "message": "...", "details": {...}}`. The `code` values are stable
and translated by the frontend (`errors.<code>` in `frontend/src/i18n/locales/*.json`), e.g. `file_too_large`,
`unsupported_format`, `invalid_audio`, `audio_too_long`, `quota_exceeded`, `file_too_long_for_plan`,
`plan_feature_unavailable`, `job_not_found`, `job_not_ready`, `not_authenticated`, `invalid_credentials`,
`account_blocked`, `rate_limited`.

**Data model:** `users`, `plans`, `subscriptions`, `jobs` (+ `user_id`), `segments`, `summaries`, `stage_timings`,
`activity_events` (`login`, `upload`, `job_done`, `job_failed`, `export`, `delete`, `plan_changed`, `user_blocked`, plus
`user_unblocked` and `role_changed`). Every admin action is logged with the admin's id; passwords and transcript text
are never logged. See `backend/models/` and `backend/migrations/`.

## Development

```
backend/
  api/            FastAPI routers + schemas        core/       config, db, storage, security, errors
  models/         SQLAlchemy models                services/   plans/quotas, jobs, export, activity
  worker/         Celery app + tasks               pipeline/   interface.py, mock_pipeline.py (real one plugs in here)
  migrations/     Alembic                          scripts/    seed.py, export_openapi.py
  tests/          pytest
frontend/
  src/user/       landing, auth, upload, processing, history, profile     src/user/results/   results + compare
  src/admin/      admin panel (English only)       src/i18n/           EN / RU / KK
  e2e/            Playwright happy path
docker-compose.yml   .env.example   .github/workflows/ci.yml
```

### Tests

```bash
# backend: no Docker needed (SQLite + a fake object storage + the mock pipeline with zero sleeps)
cd backend
python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
ruff check . && pytest
TEST_DATABASE_URL=postgresql+psycopg://summyai:summyai@localhost:5432/summyai_test pytest   # same suite on PostgreSQL

# frontend
cd frontend
npm ci
npm run typecheck && npm run lint && npm test && npm run build

# end-to-end (against a running `docker compose up`, mock pipeline)
npx playwright install chromium && npm run e2e
```

CI (`.github/workflows/ci.yml`) runs ruff, pytest on SQLite and PostgreSQL, the Alembic migrations (`alembic check`
fails on model/migration drift), the frontend checks, an **API-contract check** (committed `frontend/openapi.json` and
`src/api/schema.d.ts` must match the backend) and `docker compose build`.

### Changing the API

```bash
cd backend && python -m scripts.export_openapi      # writes frontend/openapi.json
cd ../frontend && npm run gen:api                   # regenerates src/api/schema.d.ts
```

### Simulating failures

Set `MOCK_FAIL_STAGE=transcribing|scoring|summarizing` in `.env` and restart the worker: every job fails at that stage
(the UI shows the error and a Retry button). `MOCK_STAGE_SECONDS` (default 3) controls how long each mock stage sleeps.

## Switching to the real pipeline

The backend talks to the pipeline through **one function and one result shape**
([`backend/pipeline/interface.py`](backend/pipeline/interface.py) — do not change it without agreeing with Zhaniya):

```python
run_pipeline(audio_path, lang, mode, threshold=2, on_progress=None) -> PipelineResult
```

The real implementation lives in [`backend/pipeline/real/`](backend/pipeline/real/):

| Stage | Module | Model (env var) |
| --- | --- | --- |
| Transcribing | `asr.py` | WhisperX `large-v3` (`WHISPER_MODEL`) + wav2vec2 word alignment (en, ru; `ALIGN_MODEL_KK` optional) + pyannote diarization (`DIARIZE_MODEL`) |
| Scoring | `scorer.py` | our fine-tuned importance classifier (`MODEL_REPO_ID`, optional `MODEL_REPO_ID_EN/RU/KK`) |
| Summarizing | `summarizer.py` | instruction-tuned LLM, default `Qwen/Qwen3-8B` (`SUMMARIZER_MODEL`), greedy decoding, map-reduce for long transcripts |

The filtered and the baseline summary use the **same prompts and the same procedure**; only the input differs
(kept segments vs. all segments), so the comparison measures the effect of importance filtering.

### Running it on a GPU server

> **Public demo for testers** (Vercel + Neon + Upstash + Cloudflare R2 + a RunPod GPU worker): see
> [docs/DEPLOY.md](docs/DEPLOY.md). The section below is the single-VM alternative.

The whole stack runs on one rented GPU **VM** (Docker must run on it, so a provider that gives you a container
"pod" instead of a VM will not work). Requirements: NVIDIA driver, Docker with Compose ≥ 2.24.4, NVIDIA Container
Toolkit (`docker run --rm --gpus all ubuntu nvidia-smi` must print the GPU). GPU memory: 40–48 GB for the defaults
(e.g. L40S, A6000, A100 40 GB); on 24 GB set `SUMMARIZER_MODEL=Qwen/Qwen3-4B`.

1. On huggingface.co, accept the terms of `pyannote/speaker-diarization-community-1` and create a read token.
   If the importance model is in a private repo, the token's account needs access to it.
2. On the server: clone the repo, `cp .env.example .env`, set `MINIO_IMAGE`, `HF_TOKEN`, `MODEL_REPO_ID`
   (and `SCORER_CONTEXT` if the classifier was trained with neighbouring segments), a real `JWT_SECRET` and passwords.
3. Build and start:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
   # one-time: download every model into the `models` volume and check that all of them load
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm worker python -m pipeline.real prefetch
   # try one file without the web app
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -v "$PWD/sample.mp3:/tmp/a.mp3" \
     worker python -m pipeline.real run /tmp/a.mp3 --lang kk --mode both
   ```
4. All ports are bound to `127.0.0.1` on the server. Open the app through an SSH tunnel from your laptop:
   ```bash
   ssh -N -L 5173:localhost:5173 -L 8000:localhost:8000 -L 9000:localhost:9000 -L 9001:localhost:9001 user@server
   ```
   then use http://localhost:5173 as usual.

The worker loads the models on its first job (about a minute from the volume) and keeps them in GPU memory.

**Never commit model weights, tokens or datasets.** Weights live on a private Hugging Face repo or a GitHub Release and
are downloaded on worker start; `.gitignore` already excludes `*.bin`, `*.safetensors`, `*.pt`, `*.ckpt`, audio files
and `data/`.

## Configuration

Every setting is an environment variable (see [`.env.example`](.env.example)): `DATABASE_URL`, `REDIS_URL`,
`S3_ENDPOINT`, `S3_PUBLIC_ENDPOINT` (the address the *browser* uses for presigned URLs), `S3_BUCKET`, `S3_ACCESS_KEY`,
`S3_SECRET_KEY`, `MAX_UPLOAD_MB` (500), `MAX_AUDIO_MINUTES` (120), `PIPELINE_IMPL`, `MOCK_FAIL_STAGE`, `CORS_ORIGINS`,
`JWT_SECRET`, `COOKIE_SECURE`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, `SEED_ON_START`. Set a long random `JWT_SECRET` and
`COOKIE_SECURE=true` (HTTPS) before deploying; no secrets are committed.

## Not in scope (yet)

Production deployment (HTTPS, managed database), payment processing (plans are assigned by an admin),
password reset and e-mail verification.
