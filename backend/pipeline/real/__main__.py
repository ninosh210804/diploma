"""CLI for the real pipeline. See the module docstring of pipeline.real."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace

from . import preload, run_pipeline
from .config import load_config


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="python -m pipeline.real", description="SummyAI real pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prefetch", help="download and load every model once (checks HF token / gated access too)")
    run = sub.add_parser("run", help="process one audio file and print the result as JSON")
    run.add_argument("audio")
    run.add_argument("--lang", default="en", choices=["en", "ru", "kk"])
    run.add_argument("--mode", default="both", choices=["filtered", "baseline", "both"])
    run.add_argument("--threshold", type=int, default=2)
    args = ap.parse_args()

    if args.cmd == "prefetch":
        t0 = time.perf_counter()
        cfg = load_config()
        print(f"config: {replace(cfg, hf_token='***' if cfg.hf_token else '')}", flush=True)  # never print the token
        preload(cfg)
        print(f"all models ready in {time.perf_counter() - t0:.0f} s", flush=True)
        return

    last: dict[str, int] = {}

    def show(stage: str, fraction: float) -> None:
        pct = int(fraction * 100) // 10 * 10
        if last.get(stage) != pct:
            last[stage] = pct
            print(f"  {stage:<12} {pct:3d}%", file=sys.stderr, flush=True)

    res = run_pipeline(args.audio, args.lang, args.mode, args.threshold, on_progress=show)
    print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
