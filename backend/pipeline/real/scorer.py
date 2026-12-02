"""Stage 2: importance scoring 0-4 with our fine-tuned Hugging Face sequence classifier.

Supported model heads
- classification with 5 labels: the label names must be "0".."4" (or "LABEL_0".."LABEL_4"); the predicted
  label's number is the score.
- regression with 1 output (our xlm-roberta-base model): the value is cut into 0-4 by four thresholds.
  The thresholds and max_len come from `summy_config.json` next to the weights (written by the training script);
  without that file: 0.5 / 1.5 / 2.5 / 3.5, i.e. round half up (Python's round() would give 2.5 -> 2).

Besides the integer score, every segment gets a continuous importance value:
- regression: the raw model output;
- classification: the expected score, sum(p_k * k) over the softmax.
The value is what `keep_top` ranks by. A regression model trained with MSE squeezes its outputs towards the mean
(most segments end up between 1.5 and 2.5, i.e. "2"), so a fixed threshold keeps either too little (>= 3) or almost
everything (>= 2); the order of the raw values is still informative, so keeping the top share works.

SCORER_CONTEXT=k feeds the k previous and k next segments as a second text (tokenizer text pair). Use it only
if the model was trained the same way; the default 0 scores each segment on its own.
"""
from __future__ import annotations

import bisect
import json
import logging
import math
import os
import re
from collections.abc import Callable

from .config import RealPipelineConfig

log = logging.getLogger(__name__)

_cache: dict[str, tuple] = {}


def label_to_score(label: str, index: int) -> int:
    """'3' / 'LABEL_3' / 'score_3' -> 3; falls back to the class index when the name has no number."""
    m = re.search(r"(\d+)\s*$", str(label))
    value = int(m.group(1)) if m else index
    if not 0 <= value <= 4:
        raise ValueError(f"label {label!r} does not map to an importance score 0-4")
    return value


DEFAULT_THRESHOLDS = (0.5, 1.5, 2.5, 3.5)
DEFAULT_MAX_LENGTH = 256


def regression_to_score(value: float, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS) -> int:
    """Number of thresholds the raw value reaches: the same cut as np.searchsorted(thresholds, value, 'right')."""
    if len(thresholds) != 4 or list(thresholds) != sorted(thresholds):
        raise ValueError(f"need 4 increasing thresholds, got {thresholds}")
    return bisect.bisect_right(thresholds, value)


def keep_top(values: list[float], ratio: float) -> list[bool]:
    """Keep the `ratio` share of segments with the highest importance value (at least one segment).

    Ties are broken by position (earlier first), so the result is deterministic.
    """
    if not values:
        return []
    if not 0 < ratio <= 1:
        raise ValueError(f"keep ratio must be in (0, 1], got {ratio}")
    k = max(1, math.ceil(len(values) * ratio))
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    chosen = set(order[:k])
    return [i in chosen for i in range(len(values))]


def _training_config(repo_id: str, cfg: RealPipelineConfig) -> dict:
    """summy_config.json from the model folder / HF repo, or {} when it is not there."""
    try:
        if os.path.isdir(repo_id):
            path = os.path.join(repo_id, "summy_config.json")
            if not os.path.isfile(path):
                return {}
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id, "summy_config.json", token=cfg.hf_token or None, cache_dir=f"{cfg.model_dir}/hf")
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:  # missing file is fine; the defaults are used
        log.warning("no summy_config.json with the model, using default thresholds", extra={"error": str(exc)[:200]})
        return {}


def build_inputs(texts: list[str], context: int) -> tuple[list[str], list[str] | None]:
    """(segment texts, context texts or None). Context = up to `context` segments before and after."""
    if context <= 0:
        return texts, None
    pairs = []
    for i in range(len(texts)):
        before = texts[max(0, i - context):i]
        after = texts[i + 1:i + 1 + context]
        pairs.append(" ".join(before + after))
    return texts, pairs


def _load(repo_id: str, cfg: RealPipelineConfig):
    if repo_id not in _cache:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not repo_id:
            raise RuntimeError("MODEL_REPO_ID is not set: point it to the trained importance classifier")
        log.info("loading importance model", extra={"model": repo_id})
        kw = {"token": cfg.hf_token or None, "cache_dir": f"{cfg.model_dir}/hf"}
        tok = AutoTokenizer.from_pretrained(repo_id, **kw)
        model = AutoModelForSequenceClassification.from_pretrained(repo_id, **kw).to(cfg.device).eval()
        n = model.config.num_labels
        if n == 1:
            mapping = None  # regression
        else:
            mapping = [label_to_score(model.config.id2label.get(i, str(i)), i) for i in range(n)]
        train_cfg = _training_config(repo_id, cfg)
        thresholds = tuple(cfg.scorer_thresholds or train_cfg.get("thresholds") or DEFAULT_THRESHOLDS)
        max_length = cfg.scorer_max_length or int(train_cfg.get("max_len") or DEFAULT_MAX_LENGTH)
        regression_to_score(0.0, thresholds)  # validate now, not on the first segment
        if train_cfg.get("use_context") and cfg.scorer_context <= 0:
            log.warning("the model was trained WITH context but SCORER_CONTEXT=0: scores will be off")
        log.info("importance model ready", extra={"heads": n, "thresholds": thresholds, "max_length": max_length})
        _cache[repo_id] = (tok, model, mapping, torch, thresholds, max_length)
    return _cache[repo_id]


def ensure_loaded(cfg: RealPipelineConfig, lang: str) -> None:
    _load(cfg.scorer_for(lang), cfg)


def preload(cfg: RealPipelineConfig, langs: tuple[str, ...] = ("en", "ru", "kk")) -> None:
    for repo in {cfg.scorer_for(lang) for lang in langs}:
        _load(repo, cfg)


def score_detailed(texts: list[str], lang: str, cfg: RealPipelineConfig,
                   progress: Callable[[float], None] | None = None) -> tuple[list[int], list[float]]:
    """(integer scores 0-4, continuous importance values) for every segment."""
    tok, model, mapping, torch, thresholds, max_length = _load(cfg.scorer_for(lang), cfg)
    seg_texts, ctx_texts = build_inputs(texts, cfg.scorer_context)
    scores: list[int] = []
    values: list[float] = []
    bs = max(cfg.scorer_batch_size, 1)
    for start in range(0, len(seg_texts), bs):
        batch = seg_texts[start:start + bs]
        pair = ctx_texts[start:start + bs] if ctx_texts is not None else None
        enc = tok(batch, pair, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(cfg.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc).logits.float().cpu()
        if mapping is None:
            raw = logits[:, 0].tolist()
            values += raw
            scores += [regression_to_score(v, thresholds) for v in raw]
        else:
            probs = logits.softmax(dim=-1)
            label_scores = torch.tensor(mapping, dtype=probs.dtype)
            values += (probs * label_scores).sum(dim=-1).tolist()
            scores += [mapping[i] for i in logits.argmax(dim=-1).tolist()]
        if progress:
            progress(min((start + len(batch)) / len(seg_texts), 1.0))
    if values:
        ordered = sorted(values)
        log.info("importance values", extra={
            "min": round(ordered[0], 3), "median": round(ordered[len(ordered) // 2], 3), "max": round(ordered[-1], 3),
            "per_score": {s: scores.count(s) for s in range(5)},
        })
    return scores, values


def score(texts: list[str], lang: str, cfg: RealPipelineConfig,
          progress: Callable[[float], None] | None = None) -> list[int]:
    """Integer scores only (kept for callers and tests that use the old interface)."""
    return score_detailed(texts, lang, cfg, progress)[0]