"""Stage 3: summarization with an instruction-tuned LLM running on the same GPU.

The filtered summary (kept segments only) and the baseline summary (all segments) go through exactly the same
procedure, so the comparison in the UI measures the effect of importance filtering and nothing else:

- the transcript is rendered as "[SPEAKER_00] text" lines;
- if it fits in SUMMARY_CHUNK_TOKENS, one LLM call writes the summary;
- otherwise map-reduce: each chunk -> notes, then the notes -> the final summary (repeated if the notes are still too long);
- the summary length (sentences, bullets) grows with the length of the full recording, the same for both;
- the final summary is cleaned: if the model wrote its bullet list twice, only the first list is kept.

Decoding is greedy (no sampling), so the same input always gives the same summary.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable

from .config import RealPipelineConfig

log = logging.getLogger(__name__)

LANG_NAMES = {"en": "English", "ru": "Russian", "kk": "Kazakh"}

NOTHING_KEPT = {
    "en": "No segment reached the importance threshold, so there is nothing to summarize.",
    "ru": "Ни один фрагмент не достиг порога важности, поэтому сводку составить не из чего.",
    "kk": "Бірде-бір үзінді маңыздылық шегіне жетпеді, сондықтан қорытынды жасауға мәтін жоқ.",
}

SYSTEM = (
    "You summarize transcripts of recorded speech: lectures, meetings, interviews, podcasts. "
    "Write in the third person and refer to people by role or label (the speaker, the interviewer, SPEAKER_01), "
    "never as 'I' or 'we'. Use only information that is in the transcript. Transcripts come from speech "
    "recognition and may contain errors; if a word looks misrecognised and the meaning is unclear, leave it out."
)

FINAL_PROMPT = (
    "Summarize the transcript below in {language}.\n\n"
    "Start with one paragraph of {sentences} sentences: what the recording is and its main points. "
    "Then write a list of {bullets} bullet points, each line starting with \"- \". One bullet per key point or topic; "
    "if the recording covers several topics, every topic gets at least one bullet. Each bullet is a complete "
    "sentence with the concrete details (names, places, numbers, reasons).\n\n"
    "Write the paragraph and the list once each. Do not number the paragraph. No headings, no labels, "
    "no second list, nothing after the last bullet. Write only the summary, in {language}.\n\nTranscript:\n{text}"
)

MAP_PROMPT = (
    "This is part {i} of {n} of a long transcript. Write concise notes in {language}, in the third person, "
    "with the key points, facts, names and numbers from this part. Write only the notes.\n\n"
    "Transcript part:\n{text}"
)

REDUCE_PROMPT = (
    "Below are notes from consecutive parts of one transcript. Combine them into one summary in {language}.\n\n"
    "Start with one paragraph of {sentences} sentences, then a list of {bullets} bullet points, each line starting with \"- \" "
    "and each a complete sentence. Every topic in the notes gets at least one bullet. Third person, do not number "
    "the paragraph, no headings or labels, no repetition, nothing after the last bullet.\n\nNotes:\n{text}"
)

Generate = Callable[[str], str]
CountTokens = Callable[[str], int]

def summary_length(tokens: int) -> dict[str, str]:
    """Target size of the summary, growing with the length of the recording (in tokens of the full transcript).

    The bullet count is an exact number, not a range: small models given "3-7" almost always write 3.
    """
    if tokens < 800:        # up to ~5 minutes of speech
        return {"sentences": "2-3", "bullets": "exactly 4"}
    if tokens < 3000:       # up to ~20 minutes
        return {"sentences": "3-4", "bullets": "exactly 7"}
    return {"sentences": "4-6", "bullets": "exactly 10"}


_REPEATED_DASH = re.compile(r"^(\s*)(?:[-*•]\s+){2,}")
_BULLET = re.compile(r"\s*([-*•]|\d+[.)])\s+")
_LEADING_NUMBER = re.compile(r"^\s*1[.)]\s+")


def keep_first_list(text: str) -> str:
    """Keep the text up to the end of the first bullet list; drop a repeated list or anything written after it.

    A list only counts as finished once it has at least two items, so a paragraph the model numbered "1." is not
    mistaken for a one-item list (and the stray "1." is removed).
    """
    lines = text.strip().splitlines()
    if lines and _LEADING_NUMBER.match(lines[0]) and not any(_BULLET.match(l) for l in lines[1:2]):
        lines[0] = _LEADING_NUMBER.sub("", lines[0], count=1)
    out, items, list_done = [], 0, False
    for line in lines:
        line = _REPEATED_DASH.sub(r"\1- ", line)  # "- - point" -> "- point"
        if _BULLET.match(line):
            if list_done:
                break
            items += 1
        elif items >= 2:
            if line.strip():
                break  # prose after the list
            list_done = True  # blank line after the list: a second list after it gets cut
            continue
        out.append(line)
    return "\n".join(out).strip()


def chunk_lines(lines: list[str], count_tokens: CountTokens, max_tokens: int) -> list[str]:
    """Greedy packing of whole lines into chunks of at most max_tokens (a single over-long line gets its own chunk)."""
    chunks, current, size = [], [], 0
    for line in lines:
        n = count_tokens(line) + 1
        if current and size + n > max_tokens:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += n
    if current:
        chunks.append("\n".join(current))
    return chunks


def summarize_lines(lines: list[str], lang: str, generate: Generate, count_tokens: CountTokens, chunk_tokens: int,
                    progress: Callable[[float], None] | None = None, length_tokens: int | None = None) -> str:
    language = LANG_NAMES[lang]
    if not lines:
        return NOTHING_KEPT[lang]
    if progress:
        progress(0.0)
    if length_tokens is None:
        length_tokens = sum(count_tokens(line) for line in lines)
    size = summary_length(length_tokens)
    chunks = chunk_lines(lines, count_tokens, chunk_tokens)
    if len(chunks) == 1:
        out = generate(FINAL_PROMPT.format(language=language, text=chunks[0], **size))
        if progress:
            progress(1.0)
        return out

    # map-reduce; the progress estimate counts the map calls plus one reduce call
    total_calls, done = len(chunks) + 1, 0
    notes = []
    for i, chunk in enumerate(chunks, 1):
        notes.append(generate(MAP_PROMPT.format(i=i, n=len(chunks), language=language, text=chunk)))
        done += 1
        if progress:
            progress(min(done / total_calls, 0.95))
    while True:
        joined = "\n\n".join(notes)
        if count_tokens(joined) <= chunk_tokens or len(notes) == 1:
            break
        # still too long: merge groups of notes and try again
        groups = chunk_lines(notes, count_tokens, chunk_tokens)
        if len(groups) == len(notes):  # every note is already a chunk on its own: merging cannot shrink it
            break
        notes = [generate(REDUCE_PROMPT.format(language=language, text=g, **size)) for g in groups]
    out = generate(REDUCE_PROMPT.format(language=language, text=joined, **size))
    if progress:
        progress(1.0)
    return out


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_cache: dict[str, tuple] = {}


def _load(cfg: RealPipelineConfig):
    key = cfg.summarizer_model
    if key not in _cache:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("loading summarizer", extra={"model": key})
        kw = {"token": cfg.hf_token or None, "cache_dir": f"{cfg.model_dir}/hf"}
        tok = AutoTokenizer.from_pretrained(key, **kw)
        dtype = torch.bfloat16 if cfg.device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(key, torch_dtype=dtype, **kw).to(cfg.device).eval()
        _cache[key] = (tok, model, torch)
    return _cache[key]


def ensure_loaded(cfg: RealPipelineConfig) -> None:
    _load(cfg)


def preload(cfg: RealPipelineConfig) -> None:
    _load(cfg)


def _llm(cfg: RealPipelineConfig) -> tuple[Generate, CountTokens]:
    tok, model, torch = _load(cfg)

    def count_tokens(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    def generate(prompt: str) -> str:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        # enable_thinking=False switches off Qwen3's reasoning mode; other chat templates ignore the flag
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(cfg.device)
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=cfg.summary_max_new_tokens, do_sample=False,
                repetition_penalty=1.1, pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        answer = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return _THINK.sub("", answer).strip()

    return generate, count_tokens


def summarize(lines: list[str], lang: str, cfg: RealPipelineConfig,
              progress: Callable[[float], None] | None = None,
              length_lines: list[str] | None = None) -> str:
    """Summary of `lines`; its length is set from `length_lines` (default: `lines` themselves).

    For the filtered/baseline comparison pass the FULL transcript as `length_lines` in both calls, so both
    summaries get the same length budget and differ only in what the summarizer was shown.
    """
    if not lines:
        return NOTHING_KEPT[lang]
    generate, count_tokens = _llm(cfg)
    length_tokens = sum(count_tokens(line) for line in length_lines) if length_lines else None
    summary = summarize_lines(lines, lang, generate, count_tokens, cfg.summary_chunk_tokens, progress, length_tokens)
    # cleaned only here, on the final summary: the map-step notes may legitimately contain several lists
    return keep_first_list(summary)