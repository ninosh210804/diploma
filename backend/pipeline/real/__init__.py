"""Real SummyAI pipeline: WhisperX (+ alignment + pyannote diarization) -> importance classifier -> LLM summarizer.

Same signature and result shape as the mock (see ../interface.py). Selected with PIPELINE_IMPL=real.
Models load on the first job and stay in GPU memory for the life of the worker process.

CLI (inside the GPU worker container):
    python -m pipeline.real prefetch                              # download + load every model once (smoke test)
    python -m pipeline.real run audio.mp3 --lang kk --mode both   # run one file, print the JSON result
"""
from __future__ import annotations

import logging
import os
import time

from ..interface import Lang, Mode, PipelineError, PipelineResult, ProgressCallback, Segment, Summaries
from . import asr, scorer, summarizer
from .config import RealPipelineConfig, load_config

log = logging.getLogger(__name__)


def _stage_progress(on_progress: ProgressCallback | None, stage: str):
    if on_progress is None:
        return None
    return lambda fraction: on_progress(stage, fraction)  # type: ignore[arg-type]


def _wrap(stage: str, exc: Exception) -> PipelineError:
    if isinstance(exc, PipelineError):
        return exc
    name = type(exc).__name__
    if "OutOfMemory" in name:
        return PipelineError(stage, "the GPU ran out of memory (try a smaller WHISPER_BATCH_SIZE or a bigger GPU)")
    log.exception("pipeline stage crashed", extra={"stage": stage})
    return PipelineError(stage, f"{name}: {str(exc)[:300]}")


def preload(cfg: RealPipelineConfig | None = None) -> None:
    cfg = cfg or load_config()
    asr.preload(cfg)
    scorer.preload(cfg)
    summarizer.preload(cfg)


def run_pipeline(
    audio_path: str,
    lang: Lang,
    mode: Mode,
    threshold: int = 2,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    if lang not in summarizer.LANG_NAMES:
        raise PipelineError("transcribing", f"unsupported language: {lang}")
    if mode not in ("filtered", "baseline", "both"):
        raise PipelineError("transcribing", f"unsupported mode: {mode}")
    if not 0 <= threshold <= 4:
        raise PipelineError("scoring", f"threshold must be 0-4, got {threshold}")
    if not os.path.isfile(audio_path):
        raise PipelineError("transcribing", f"file not found: {audio_path}")

    cfg = load_config()
    timings: dict[str, float] = {}
    use_scores = mode in ("filtered", "both")

    # 0. load every model this job needs BEFORE the stage timers start: otherwise the first job after a worker
    #    (re)start would count model download / loading time as transcribing / summarizing time
    t0 = time.perf_counter()
    for stage, load in (
        ("transcribing", lambda: asr.ensure_loaded(cfg, lang)),
        ("scoring", lambda: scorer.ensure_loaded(cfg, lang) if use_scores else None),
        ("summarizing", lambda: summarizer.ensure_loaded(cfg)),
    ):
        try:
            load()
        except Exception as exc:
            raise _wrap(stage, exc) from exc
    log.info("models ready", extra={"seconds": round(time.perf_counter() - t0, 1)})

    # 1. transcription + alignment + diarization
    t0 = time.perf_counter()
    try:
        raw, duration = asr.transcribe(audio_path, lang, cfg, _stage_progress(on_progress, "transcribing"))
    except Exception as exc:
        raise _wrap("transcribing", exc) from exc
    timings["transcribing"] = round(time.perf_counter() - t0, 3)
    if not raw:
        raise PipelineError("transcribing", "no speech was recognized in the recording")

    # 2. importance scoring (skipped in baseline-only mode)
    scores: list[int | None] = [None] * len(raw)
    if use_scores:
        t0 = time.perf_counter()
        try:
            scores = list(scorer.score([s.text for s in raw], lang, cfg, _stage_progress(on_progress, "scoring")))
        except Exception as exc:
            raise _wrap("scoring", exc) from exc
        timings["scoring"] = round(time.perf_counter() - t0, 3)

    segments = [
        Segment(
            idx=i, speaker=s.speaker, start=s.start, end=s.end, text=s.text,
            score=sc, kept=(sc >= threshold) if use_scores and sc is not None else True,
        )
        for i, (s, sc) in enumerate(zip(raw, scores, strict=True))
    ]

    # 3. summarization: the same procedure for the kept segments and for the full transcript
    summaries = Summaries()
    progress = _stage_progress(on_progress, "summarizing")
    try:
        if mode in ("filtered", "both"):
            t0 = time.perf_counter()
            kept = [f"[{s.speaker}] {s.text}" for s in segments if s.kept]
            summaries.filtered = summarizer.summarize(kept, lang, cfg, progress)
            timings["summarizing_filtered"] = round(time.perf_counter() - t0, 3)
        if mode in ("baseline", "both"):
            t0 = time.perf_counter()
            everything = [f"[{s.speaker}] {s.text}" for s in segments]
            summaries.baseline = summarizer.summarize(everything, lang, cfg, progress)
            timings["summarizing_baseline"] = round(time.perf_counter() - t0, 3)
    except Exception as exc:
        raise _wrap("summarizing", exc) from exc

    return PipelineResult(
        language=lang,
        duration_sec=round(duration, 2),
        segments=segments,
        summaries=summaries,
        timings_sec=timings,
    )


__all__ = ["run_pipeline", "preload"]
