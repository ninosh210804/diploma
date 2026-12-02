"""Stage 1: WhisperX transcription -> word alignment (when a model exists for the language) -> pyannote diarization.

Models are loaded lazily on the first job and cached for the life of the worker process.
Heavy imports (torch, whisperx) happen inside functions, so importing this module is cheap and safe
in Celery's parent process before it forks.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

from .config import RealPipelineConfig

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
Progress = Callable[[float], None]  # fraction 0-1 of the transcribing stage


@dataclass
class RawSegment:
    start: float
    end: float
    text: str
    speaker: str


_cache: dict[str, object] = {}


def _whisper(cfg: RealPipelineConfig):
    if "whisper" not in _cache:
        import whisperx

        log.info("loading whisper model", extra={"model": cfg.whisper_model})
        _cache["whisper"] = whisperx.load_model(
            cfg.whisper_model, cfg.device, compute_type=cfg.whisper_compute_type,
            download_root=os.path.join(cfg.model_dir, "whisper"),
        )
    return _cache["whisper"]


def _aligner(cfg: RealPipelineConfig, lang: str):
    """(model, metadata) or None when there is no alignment model for this language (e.g. Kazakh by default)."""
    key = f"align:{lang}"
    if key not in _cache:
        import whisperx

        try:
            _cache[key] = whisperx.load_align_model(
                language_code=lang, device=cfg.device, model_name=cfg.align_models.get(lang),
                model_dir=os.path.join(cfg.model_dir, "align"),
            )
        except ValueError:
            log.warning("no alignment model, keeping Whisper segment timestamps", extra={"lang": lang})
            _cache[key] = None
    return _cache[key]


def _diarizer(cfg: RealPipelineConfig):
    if "diarize" not in _cache:
        from whisperx.diarize import DiarizationPipeline

        log.info("loading diarization model", extra={"model": cfg.diarize_model})
        _cache["diarize"] = DiarizationPipeline(
            model_name=cfg.diarize_model, token=cfg.hf_token or None, device=cfg.device,
            cache_dir=os.path.join(cfg.model_dir, "diarize"),
        )
    return _cache["diarize"]


def ensure_loaded(cfg: RealPipelineConfig, lang: str) -> None:
    """Load (or download) everything transcribe() needs for this language. Cached: instant after the first call."""
    _whisper(cfg)
    _aligner(cfg, lang)
    if cfg.diarize:
        _diarizer(cfg)


def preload(cfg: RealPipelineConfig, langs: tuple[str, ...] = ("en", "ru", "kk")) -> None:
    for lang in langs:
        ensure_loaded(cfg, lang)


def _sub(progress: Progress | None, lo: float, hi: float) -> Callable[[float], None]:
    """Map a WhisperX 0-100 callback into [lo, hi] of the stage."""
    def cb(pct: float) -> None:
        if progress:
            progress(lo + (hi - lo) * min(max(pct, 0.0), 100.0) / 100.0)
    return cb


def transcribe(audio_path: str, lang: str, cfg: RealPipelineConfig,
               progress: Progress | None = None) -> tuple[list[RawSegment], float]:
    """Returns (segments, duration_sec)."""
    import whisperx

    if progress:
        progress(0.0)
    audio = whisperx.load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE
    model = _whisper(cfg)
    result = model.transcribe(
        audio, batch_size=cfg.whisper_batch_size, language=lang, progress_callback=_sub(progress, 0.02, 0.55),
    )

    aligner = _aligner(cfg, lang)
    if aligner is not None and result["segments"]:
        align_model, meta = aligner
        result = whisperx.align(
            result["segments"], align_model, meta, audio, cfg.device,
            return_char_alignments=False, progress_callback=_sub(progress, 0.55, 0.75),
        )
    if progress:
        progress(0.75)

    if cfg.diarize and result["segments"]:
        diarize_df = _diarizer(cfg)(audio, progress_callback=_sub(progress, 0.75, 0.98))
        result = whisperx.assign_word_speakers(diarize_df, result)

    segments = [
        RawSegment(
            start=round(float(s["start"]), 2), end=round(float(s["end"]), 2),
            text=s["text"].strip(), speaker=s.get("speaker") or "SPEAKER_00",
        )
        for s in result["segments"]
        if s.get("text", "").strip()
    ]
    if progress:
        progress(1.0)
    return segments, duration
