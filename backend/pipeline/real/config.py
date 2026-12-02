"""Settings of the real pipeline, read from environment variables (see .env.example, "real pipeline").

Kept separate from core.config so the pipeline package stays self-contained and can run from the CLI
on a GPU box without the web app's settings.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class RealPipelineConfig:
    device: str = "cuda"
    model_dir: str = "/models"            # cache for every downloaded model (mount a volume here)
    hf_token: str = ""

    # 1. WhisperX
    whisper_model: str = "large-v3"
    whisper_compute_type: str = "float16"
    whisper_batch_size: int = 16
    diarize: bool = True
    diarize_model: str = "pyannote/speaker-diarization-community-1"
    # wav2vec2 alignment models per language; WhisperX has defaults for en and ru, none for kk
    align_models: dict[str, str] = field(default_factory=dict)

    # 2. importance classifier (trained by us); per-language override falls back to MODEL_REPO_ID
    scorer_model: str = ""
    scorer_models: dict[str, str] = field(default_factory=dict)
    scorer_context: int = 0               # neighbouring segments on each side given as context (0 = segment only)
    scorer_max_length: int = 0            # 0 = take max_len from the model's summy_config.json (else 256)
    scorer_thresholds: tuple[float, ...] = ()  # empty = summy_config.json "thresholds" (else 0.5/1.5/2.5/3.5)
    scorer_batch_size: int = 32

    # 3. summarizer LLM
    summarizer_model: str = "Qwen/Qwen3-8B"
    summary_max_new_tokens: int = 512
    summary_chunk_tokens: int = 6000      # transcript tokens per map step; longer inputs are summarized map-reduce

    def scorer_for(self, lang: str) -> str:
        return self.scorer_models.get(lang) or self.scorer_model


def load_config() -> RealPipelineConfig:
    langs = ("en", "ru", "kk")
    return RealPipelineConfig(
        device=_env("PIPELINE_DEVICE", "cuda"),
        model_dir=_env("MODEL_DIR", "/models"),
        hf_token=_env("HF_TOKEN"),
        whisper_model=_env("WHISPER_MODEL", "large-v3"),
        whisper_compute_type=_env("WHISPER_COMPUTE_TYPE", "float16"),
        whisper_batch_size=_int("WHISPER_BATCH_SIZE", 16),
        diarize=_bool("DIARIZE", True),
        diarize_model=_env("DIARIZE_MODEL", "pyannote/speaker-diarization-community-1"),
        align_models={lg: _env(f"ALIGN_MODEL_{lg.upper()}") for lg in langs if _env(f"ALIGN_MODEL_{lg.upper()}")},
        scorer_model=_env("MODEL_REPO_ID"),
        scorer_models={lg: _env(f"MODEL_REPO_ID_{lg.upper()}") for lg in langs if _env(f"MODEL_REPO_ID_{lg.upper()}")},
        scorer_context=_int("SCORER_CONTEXT", 0),
        scorer_max_length=_int("SCORER_MAX_LENGTH", 0),
        scorer_thresholds=tuple(float(x) for x in _env("SCORER_THRESHOLDS").split(",") if x.strip()),
        scorer_batch_size=_int("SCORER_BATCH_SIZE", 32),
        summarizer_model=_env("SUMMARIZER_MODEL", "Qwen/Qwen3-8B"),
        summary_max_new_tokens=_int("SUMMARY_MAX_NEW_TOKENS", 512),
        summary_chunk_tokens=_int("SUMMARY_CHUNK_TOKENS", 6000),
    )
