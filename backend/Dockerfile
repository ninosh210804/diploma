# Backend image: used by the api (uvicorn) and the worker (celery) with different commands.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg gives us ffprobe (duration fallback when mutagen can't read a file) and is needed by WhisperX later
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt

# GPU / real-pipeline image:  docker build --build-arg INSTALL_ML=1 ...  (adds requirements-ml.txt)
ARG INSTALL_ML=0
RUN if [ "$INSTALL_ML" = "1" ]; then pip install -r requirements-ml.txt; fi
# faster-whisper (CTranslate2) loads cuDNN / cuBLAS from the pip-installed NVIDIA wheels that come with torch.
# The paths don't exist in the dev image, which is harmless.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib

COPY . .
RUN chmod +x entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["./entrypoint.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
