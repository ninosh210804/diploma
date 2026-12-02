# Deploying SummyAI for testers

Vercel serves the site and the API, Neon holds the database, Upstash Redis carries the job queue, Cloudflare R2 stores
the audio, and a RunPod GPU pod runs the ML worker.

```
            ┌───────────────────────── Vercel (free) ─────────────────────────┐
 browser ──▶│  frontend (static Vite build)     /api/*  →  FastAPI function   │
    │       └────────────────────────────────────────┬────────────────────────┘
    │ PUT audio (presigned URL)                     │ SQL           │ enqueue job
    ▼                                               ▼               ▼
 Cloudflare R2 (audio) ◀── download ──┐       Neon Postgres    Upstash Redis
                                       │            ▲               │
                                       │            │ progress,     │ job id
                                       │            │ results       ▼
                                  ┌────┴────────────┴──── RunPod GPU pod (pay per hour) ──┐
                                  │  Celery worker: WhisperX → importance model → Qwen3    │
                                  └────────────────────────────────────────────────────────┘
```

The site stays online when the GPU pod is stopped. Uploads then wait in the queue (status "queued") and run once the
pod is started again, so **stop the pod whenever nobody is testing**. It is the only part that costs real money.

Why the audio goes straight to R2: Vercel functions accept request bodies of at most 4.5 MB, so the browser asks the API
for a presigned upload URL, PUTs the file to R2, and then asks the API to create the job
(`/api/jobs/upload-url` → PUT → `/api/jobs/from-upload`). Local development uses the same flow against MinIO.

Region: put Neon, Upstash and the Vercel functions in the same region (Frankfurt, `eu-central-1` / `fra1`, is the
closest to Kazakhstan), because every API request talks to the database.

---

## 1. Neon (database)

1. Sign up at neon.tech → **Create project**, Postgres 16 or newer, region **AWS Europe Central 1 (Frankfurt)**.
2. On the project dashboard click **Connect**. Copy two connection strings:
   - **pooled** (Connection pooling **on**; the host contains `-pooler`) → for Vercel, as `DATABASE_URL`
   - **direct** (Connection pooling **off**) → for the GPU worker, which also runs the migrations
3. You can paste them as Neon shows them (`postgresql://...?sslmode=require...`); the backend adds the `+psycopg`
   driver itself.

Free plan: 1 GB storage, 100 CU-hours of compute per month, and the database sleeps after 5 idle minutes (the first
request after that takes a second or two, hence `DB_CONNECT_TIMEOUT=15`).

## 2. Upstash (Redis job queue)

1. Sign up at upstash.com → **Redis → Create database**, region **eu-central-1 (Frankfurt)**, TLS on (default).
2. Open the database → **Connect** → copy the **TCP** URL that starts with `rediss://default:...@...upstash.io:6379`.
   This is `REDIS_URL` on both Vercel and the pod.

Free plan: 500K commands per month. An idle worker polls the queue, so the pod's start script sets
`BROKER_POLLING_INTERVAL=30` (one blocking poll per 30 s) and turns off Celery's chatty extras. A pod that runs around the
clock all month can still go over the free allowance; stopping it when unused keeps you well below.

## 3. Cloudflare R2 (audio storage)

1. Cloudflare dashboard → **R2 Object Storage** → **Create bucket** → name `summyai`, location Automatic.
2. Bucket → **Settings → CORS policy → Add CORS policy**, paste (replace the Vercel domain after step 4; you can add a
   custom domain later):
   ```json
   [
     {
       "AllowedOrigins": ["https://YOUR-PROJECT.vercel.app", "http://localhost:5173"],
       "AllowedMethods": ["PUT", "GET", "HEAD"],
       "AllowedHeaders": ["content-type"],
       "MaxAgeSeconds": 3600
     }
   ]
   ```
   Without this rule the browser blocks the upload and the page says "File storage is unavailable".
3. R2 overview → **Manage API tokens → Create API token**: permission **Object Read & Write**, applied to the `summyai`
   bucket only. Copy the **Access Key ID** and **Secret Access Key** (shown once) and the S3 endpoint
   `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` (without the bucket name).

Free tier: 10 GB stored, no fees for downloads.

## 4. Vercel (site + API)

1. Push this branch to GitHub (your fork is fine; Vercel's Hobby plan deploys personal repositories).
2. vercel.com → **Add New → Project** → import the repository. Leave **Root Directory** at the repository root:
   `vercel.json` defines two services, `frontend/` (Vite) and `backend/` (FastAPI, `main:app`). If the project is
   created from a branch other than the default one, set **Settings → Git → Production Branch** to it.
3. **Settings → Environment Variables** (Production), then **Deployments → Redeploy** after any change:

   | Name | Value |
   |---|---|
   | `DATABASE_URL` | Neon **pooled** connection string |
   | `DB_CONNECT_TIMEOUT` | `15` |
   | `REDIS_URL` | Upstash `rediss://...` URL |
   | `S3_ENDPOINT` | `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` |
   | `S3_BUCKET` | `summyai` |
   | `S3_ACCESS_KEY` / `S3_SECRET_KEY` | the R2 token's keys |
   | `S3_REGION` | `auto` |
   | `JWT_SECRET` | 64 random characters: `openssl rand -hex 32` |
   | `COOKIE_SECURE` | `true` |
   | `CORS_ORIGINS` | `https://YOUR-PROJECT.vercel.app` |
   | `MAX_UPLOAD_MB` / `MAX_AUDIO_MINUTES` | `500` / `120` (same as on the pod) |
   | `PIPELINE_IMPL` | `real` (only shown in logs; the worker decides) |

4. **Settings → Functions → Function Region** → Frankfurt (`fra1`), then redeploy.
5. Put the production domain into the R2 CORS rule (step 3.2) and into `CORS_ORIGINS`.
6. Check `https://YOUR-PROJECT.vercel.app/api/health`: `db`, `redis` and `minio` (the storage check) should say `ok`.
   Logging in only works after the pod's first start (step 6), which creates the tables and the accounts.

Preview deployments (other branches) sit behind Vercel's login by default. Give testers the production URL.

## 5. The importance model on Hugging Face

The pod downloads every model from Hugging Face, so upload your trained classifier to a private repo once, from the
laptop that has `ml_models/xlmr_base`:

```bash
pip install -U huggingface_hub
hf auth login                      # a token with write access
hf upload YOUR_HF_NAME/summyai-xlmr ml_models/xlmr_base . --private
```

Then `MODEL_REPO_ID=YOUR_HF_NAME/summyai-xlmr` on the pod. Also accept the terms of
`pyannote/speaker-diarization-community-1` on huggingface.co with the same account, and create a **read** token for
the pod (`HF_TOKEN`).

## 6. RunPod (GPU worker)

1. runpod.io → add some credit → **Pods → Deploy**.
   - GPU with **24 GB**: RTX 4090, RTX A5000 or L4 (the summarizer is Qwen3-4B; on 40–48 GB set Qwen/Qwen3-8B).
   - Filter by **CUDA version 12.8** or newer: the ML requirements install torch 2.8 built for CUDA 12.8.
   - Template: **RunPod PyTorch** (any recent tag; the script creates its own Python 3.12 environment).
   - **Volume disk 80 GB** mounted at `/workspace` (models ~20 GB, Python packages ~10 GB). Container disk 20 GB.
   - No ports need to be exposed: the worker only connects out.
2. When the pod is running, open **Connect → Web terminal** (or SSH) and do the one-time setup:
   ```bash
   cd /workspace
   git clone -b YOUR_BRANCH https://github.com/YOUR_GITHUB/diploma.git diploma
   cp diploma/deploy/runpod/summyai.env.example summyai.env
   nano summyai.env          # Neon DIRECT url, Upstash url, R2 keys, HF_TOKEN, MODEL_REPO_ID, passwords
   bash diploma/deploy/runpod/start.sh
   ```
   The first run takes roughly 20–30 minutes (packages + model downloads) and ends with `worker running`. It also runs
   the database migrations and creates the admin account and the demo accounts `demo.free@summyai.kz` and
   `demo.pro@summyai.kz` (password `DEMO_PASSWORD`).
3. Watch the worker: `tail -f /workspace/worker.log`.

### Everyday use

- **Stop** the pod when nobody is testing (Pods → Stop). Storage on a stopped pod's volume is still billed, but only a
  little. Don't **Terminate** it: that deletes the volume with the models.
- **Start** the pod, open the web terminal, run `bash /workspace/diploma/deploy/runpod/start.sh` (1–2 minutes now:
  only ffmpeg is reinstalled). Queued jobs start right away.
- **Update the code**: `cd /workspace/diploma && git pull`, then `start.sh` again (it restarts the worker and applies
  new migrations). Vercel redeploys by itself on every push.
- Optional autostart: in the pod's template settings set the **Container Start Command** to
  `bash -c "bash /workspace/diploma/deploy/runpod/start.sh; /start.sh"`, so the worker starts without opening a
  terminal (`/start.sh` is the RunPod image's own command, which keeps SSH and the web terminal working).

## 7. Try it

1. Open the production URL, log in as `demo.pro@summyai.kz` (Pro has Compare mode), upload a short file.
2. The upload bar fills, then the job page moves through Transcribing → Scoring → Summarizing. The first job after a
   worker start also loads the models into GPU memory (about a minute).
3. Admin panel: log in with `ADMIN_EMAIL` / `ADMIN_PASSWORD`. Testers can register themselves (free plan); give them
   Pro in the admin panel if they need Compare mode or longer files.

## Troubleshooting

| What you see | Likely cause |
|---|---|
| "File storage is unavailable" right after choosing upload | R2 CORS rule doesn't list the exact site origin (scheme + domain, no trailing slash) |
| Job stays "Queued" | Pod stopped or worker not running: `tail /workspace/worker.log` |
| Job fails at "transcribing" with a CUDA / cuDNN error | Pod's driver is older than CUDA 12.8: deploy on a machine filtered by CUDA 12.8+ |
| Job fails with a 401/403 from Hugging Face | `HF_TOKEN` missing, pyannote terms not accepted, or no access to the private model repo |
| Login fails with a 500 / `/api/health` shows `db: error` | Wrong `DATABASE_URL` on Vercel, or the pod never ran `start.sh` (tables missing) |
| `/api/health` shows `redis: error` | `REDIS_URL` must be the `rediss://` TCP URL, not the REST URL |
| Upstash free limit reached | Worker left running for weeks: stop the pod when idle, or switch Upstash to pay-as-you-go |
