"""Real pipeline without ML dependencies: orchestration with fake stages + the pure helpers of each stage."""
import pytest

import pipeline.real as real
from pipeline.interface import PipelineError
from pipeline.real import asr, scorer, summarizer
from pipeline.real.asr import RawSegment

RAW = [
    RawSegment(0.0, 4.0, "Uh-huh.", "SPEAKER_00"),
    RawSegment(4.0, 9.5, "The key decision is to launch in three languages.", "SPEAKER_01"),
    RawSegment(9.5, 14.0, "By the way, I read about this.", "SPEAKER_00"),
]
SCORES = [0, 4, 1]


@pytest.fixture(autouse=True)
def no_model_loading(monkeypatch):
    """The real loaders would import torch / whisperx; record which ones run instead."""
    loaded = []
    monkeypatch.setattr(asr, "ensure_loaded", lambda cfg, lang: loaded.append(("asr", lang)))
    monkeypatch.setattr(scorer, "ensure_loaded", lambda cfg, lang: loaded.append(("scorer", lang)))
    monkeypatch.setattr(summarizer, "ensure_loaded", lambda cfg: loaded.append(("summarizer", None)))
    return loaded


@pytest.fixture
def audio(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"fake")
    return str(p)


@pytest.fixture
def fake_stages(monkeypatch):
    calls = {"summarize": []}

    def transcribe(path, lang, cfg, progress=None):
        if progress:
            progress(0.0)
            progress(1.0)
        return list(RAW), 14.0

    def score(texts, lang, cfg, progress=None):
        assert texts == [s.text for s in RAW]
        if progress:
            progress(1.0)
        return list(SCORES)

    def summarize(lines, lang, cfg, progress=None):
        calls["summarize"].append(lines)
        if progress:
            progress(0.0)
            progress(1.0)
        return f"summary of {len(lines)} lines"

    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(scorer, "score", score)
    monkeypatch.setattr(summarizer, "summarize", summarize)
    return calls


def test_both_mode_shapes_and_filtering(audio, fake_stages):
    events = []
    res = real.run_pipeline(audio, "en", "both", threshold=2, on_progress=lambda st, f: events.append((st, f)))

    assert [s.score for s in res.segments] == SCORES
    assert [s.kept for s in res.segments] == [False, True, False]
    assert res.segments[1].speaker == "SPEAKER_01" and res.duration_sec == 14.0
    # the filtered summary gets only kept segments, the baseline gets everything, both as "[speaker] text" lines
    kept_lines, all_lines = fake_stages["summarize"]
    assert kept_lines == ["[SPEAKER_01] The key decision is to launch in three languages."]
    assert len(all_lines) == 3
    assert res.summaries.filtered == "summary of 1 lines" and res.summaries.baseline == "summary of 3 lines"
    assert set(res.timings_sec) == {"transcribing", "scoring", "summarizing_filtered", "summarizing_baseline"}
    assert {st for st, _ in events} == {"transcribing", "scoring", "summarizing"}


def test_models_load_before_the_timers(audio, fake_stages, no_model_loading, monkeypatch):
    order = []
    original = asr.transcribe
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: (order.append(list(no_model_loading)), original(*a, **k))[1])
    real.run_pipeline(audio, "ru", "both")
    assert order[0] == [("asr", "ru"), ("scorer", "ru"), ("summarizer", None)]


def test_model_loading_failure_names_the_stage(audio, fake_stages, monkeypatch):
    def gated(cfg):
        raise OSError("401 Client Error: access to model Qwen/Qwen3-8B is restricted")

    monkeypatch.setattr(summarizer, "ensure_loaded", gated)
    with pytest.raises(PipelineError) as exc:
        real.run_pipeline(audio, "en", "both")
    assert exc.value.stage == "summarizing" and "401" in exc.value.message


def test_baseline_mode_skips_scoring(audio, fake_stages, no_model_loading, monkeypatch):
    monkeypatch.setattr(scorer, "score", lambda *a, **k: pytest.fail("scoring must not run in baseline mode"))
    res = real.run_pipeline(audio, "kk", "baseline")
    assert ("scorer", "kk") not in no_model_loading
    assert all(s.score is None and s.kept for s in res.segments)
    assert res.summaries.filtered is None and res.summaries.baseline == "summary of 3 lines"
    assert "scoring" not in res.timings_sec


def test_threshold_zero_keeps_everything(audio, fake_stages):
    res = real.run_pipeline(audio, "ru", "filtered", threshold=0)
    assert all(s.kept for s in res.segments) and res.summaries.baseline is None


def test_stage_errors_become_pipeline_errors(audio, fake_stages, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("weights not found")

    monkeypatch.setattr(scorer, "score", boom)
    with pytest.raises(PipelineError) as exc:
        real.run_pipeline(audio, "en", "filtered")
    assert exc.value.stage == "scoring" and "weights not found" in exc.value.message


def test_gpu_out_of_memory_has_a_readable_message(audio, fake_stages, monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    def oom(*a, **k):
        raise OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(summarizer, "summarize", oom)
    with pytest.raises(PipelineError) as exc:
        real.run_pipeline(audio, "en", "both")
    assert exc.value.stage == "summarizing" and "out of memory" in exc.value.message


def test_no_speech_fails_at_transcribing(audio, monkeypatch):
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: ([], 3.0))
    with pytest.raises(PipelineError) as exc:
        real.run_pipeline(audio, "en", "both")
    assert exc.value.stage == "transcribing"


@pytest.mark.parametrize(
    ("args", "stage"),
    [(("de", "both", 2), "transcribing"), (("en", "fast", 2), "transcribing"), (("en", "both", 5), "scoring")],
)
def test_invalid_arguments(audio, args, stage):
    with pytest.raises(PipelineError) as exc:
        real.run_pipeline(audio, *args)
    assert exc.value.stage == stage


# ------------------------------------------------------------------ scorer helpers


@pytest.mark.parametrize(("label", "index", "expected"), [("3", 0, 3), ("LABEL_4", 1, 4), ("score_0", 2, 0), ("low", 2, 2)])
def test_label_to_score(label, index, expected):
    assert scorer.label_to_score(label, index) == expected


def test_label_outside_scale_is_rejected():
    with pytest.raises(ValueError):
        scorer.label_to_score("LABEL_7", 7)


def test_regression_to_score_default_is_round_half_up_and_clipped():
    assert [scorer.regression_to_score(v) for v in (-0.7, 0.5, 1.4, 2.5, 2.6, 9.0)] == [0, 1, 1, 3, 3, 4]


def test_regression_to_score_with_tuned_thresholds():
    tuned = (0.5, 1.571, 2.607, 3.319)
    assert [scorer.regression_to_score(v, tuned) for v in (0.49, 1.55, 2.55, 2.61, 3.2, 3.4)] == [0, 1, 2, 3, 3, 4]


@pytest.mark.parametrize("bad", [(0.5, 1.5, 2.5), (0.5, 2.5, 1.5, 3.5)])
def test_regression_thresholds_are_validated(bad):
    with pytest.raises(ValueError):
        scorer.regression_to_score(1.0, bad)


def test_build_inputs_context():
    texts = ["a", "b", "c", "d"]
    assert scorer.build_inputs(texts, 0) == (texts, None)
    _, ctx = scorer.build_inputs(texts, 1)
    assert ctx == ["b", "a c", "b d", "c"]


# ------------------------------------------------------------------ summarizer helpers


def words(text: str) -> int:
    return len(text.split())


def test_chunk_lines_packs_whole_lines():
    lines = ["one two three", "four five", "six", "seven eight nine ten"]
    chunks = summarizer.chunk_lines(lines, words, max_tokens=7)
    assert chunks == ["one two three\nfour five", "six\nseven eight nine ten"]


def test_short_transcript_is_one_call():
    prompts = []
    out = summarizer.summarize_lines(["[S0] hello there"], "kk", lambda p: prompts.append(p) or "done", words, 100)
    assert out == "done" and len(prompts) == 1 and "Kazakh" in prompts[0] and "hello there" in prompts[0]


def test_long_transcript_is_map_reduce():
    prompts, fractions = [], []
    lines = [f"[S0] sentence number {i} with some words" for i in range(30)]
    out = summarizer.summarize_lines(
        lines, "ru", lambda p: prompts.append(p) or "notes", words, chunk_tokens=50, progress=fractions.append,
    )
    n_chunks = len(summarizer.chunk_lines(lines, words, 50))
    assert n_chunks > 1
    assert len(prompts) == n_chunks + 1  # map calls + one reduce
    assert all("Russian" in p for p in prompts) and out == "notes"
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)


def test_nothing_kept_needs_no_llm():
    assert summarizer.summarize([], "en", cfg=None) == summarizer.NOTHING_KEPT["en"]
