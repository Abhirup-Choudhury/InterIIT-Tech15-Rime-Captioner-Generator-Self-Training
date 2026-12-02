"""convert.py - convert one captioner's descriptions to schema 3.2 claims JSON with the frozen dataset converter
(prompt v7 without thinking, DeepSeek V4 Flash on baidu/fp8, api-3, pp-3), in parallel, crash-safe.

One prediction file (one captioner) -> one state DB + one claims file:
    out/<name>.sqlite          state, results, per-call cost / time / errors (a restart continues from it)
    out/<name>.claims.jsonl    the benchmark file, rewritten at the end of every run

    python convert.py --input preds/qwen_audio.jsonl --dry-run --limit 3   # read the file, show prompts; no API calls
    python convert.py --input preds/qwen_audio.jsonl --limit 5             # a small live trial
    python convert.py --input preds/qwen_audio.jsonl                       # everything; Ctrl-C = clean stop, rerun = resume
    python convert.py --input preds/all.jsonl --captioner moss             # one captioner out of a combined file
    python convert.py --db out/qwen_audio.sqlite --status                  # progress (works during a run)
    python convert.py --db out/qwen_audio.sqlite --report                  # cost / latency / cache / quality analysis
    python convert.py --input preds/qwen_audio.jsonl --retry-failed        # re-queue failed clips, then continue
    python convert.py --db out/qwen_audio.sqlite --export-jsonl other/path.jsonl

Exit codes: 0 finished, 1 interrupted, 2 circuit breaker, 3 stop-class error (auth / credits / budget / provider /
max-cost / DB / input / converter differs from the frozen one), 4 stale converter version in the DB.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # benchmarking_converter/: pipeline + converter

from pipeline import runner  # noqa: E402
from pipeline.config import load_config  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("inputs / outputs")
    g.add_argument("--input", help="the captioner's prediction file: JSONL (or JSON list / CSV) with clip_id + description")
    g.add_argument("--captioner", help="use only the lines whose \"model\" is this (file with several captioners)")
    g.add_argument("--desc-field", help="field that holds the description (default: description, final_description, ...)")
    g.add_argument("--max-words", type=int, help="cut descriptions to their first N words before converting (default "
                                                 "300, the PS rule; 0 = no cut)")
    g.add_argument("--db", help="state DB (default out/<input name>.sqlite)")
    g.add_argument("--out", help="claims JSONL written after each run (default: next to the DB, <name>.claims.jsonl)")
    g.add_argument("--config", help="config.toml to read (default: benchmarking_converter/config.toml)")
    g.add_argument("--api-key", help="OpenRouter key (default: OPENROUTER_API_KEY from the environment or .env)")
    g = ap.add_argument_group("concurrency")
    g.add_argument("--workers", type=int, help="clips in flight (each makes up to 5 calls at once)")
    g.add_argument("--max-calls", type=int, help="ceiling of concurrent API calls")
    g = ap.add_argument_group("selection")
    g.add_argument("--limit", type=int, help="process at most N clips this run")
    g.add_argument("--clips", help="comma-separated clip_ids")
    g.add_argument("--clips-file", help="file with one clip_id per line (# comments allowed)")
    g = ap.add_argument_group("state")
    g.add_argument("--retry-failed", action="store_true", help="re-queue failed_retryable clips first")
    g.add_argument("--redo-stale", action="store_true", help="redo results made with another converter version")
    g.add_argument("--redo-changed", action="store_true",
                   help="the prediction file has new descriptions for clips already in the DB: convert those again")
    g.add_argument("--redo", help="comma-separated clip_ids to convert again from scratch")
    g = ap.add_argument_group("modes")
    g.add_argument("--dry-run", action="store_true", help="read the input + show the scope and the first clip's prompts; no API calls")
    g.add_argument("--status", action="store_true", help="print the progress line + summary from the DB and exit")
    g.add_argument("--report", action="store_true", help="post-run analysis from the DB and exit")
    g.add_argument("--export-jsonl", metavar="FILE", help="write the claims file to FILE and exit")
    g.add_argument("--export-dir", metavar="DIR", help="write DIR/<clip_id>.json for every converted clip and exit")
    g.add_argument("--repostprocess", action="store_true", help="rebuild claims_json from the saved group results and exit")
    g = ap.add_argument_group("safety")
    g.add_argument("--ignore-balance", action="store_true", help="start even if the key balance looks too low")
    g.add_argument("--max-cost", type=float, metavar="USD", help="stop (exit 3) when this DB's spend passes USD")
    g.add_argument("--unfrozen", action="store_true",
                   help="allow converter settings that differ from the dataset's (experiments only, never the benchmark)")
    ap.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging in the log file")
    a = ap.parse_args(argv)
    if not a.input and not a.db:
        ap.error("give --input (a prediction file) or --db (an existing state DB)")
    return a


def read_clips_file(path: str) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.split("#", 1)[0].strip()
            if s:
                out.append(s)
    return out


def _abs(p: str | None) -> str | None:
    return os.path.abspath(p) if p else None


def main(argv=None) -> int:
    a = parse_args(argv)
    clips = None
    if a.clips:
        clips = [c.strip() for c in a.clips.split(",") if c.strip()]
    if a.clips_file:
        clips = (clips or []) + read_clips_file(a.clips_file)
    overrides = {
        "input": _abs(a.input), "captioner": a.captioner, "desc_field": a.desc_field, "max_words": a.max_words,
        "db": _abs(a.db), "export": _abs(a.out), "api_key": a.api_key,
        "workers": a.workers, "max_calls": a.max_calls,
        "limit": a.limit, "clips": tuple(clips) if clips is not None else None,
        "retry_failed": a.retry_failed, "redo_stale": a.redo_stale, "redo_changed": a.redo_changed,
        "redo": tuple(c.strip() for c in a.redo.split(",") if c.strip()) if a.redo else (),
        "dry_run": a.dry_run, "status": a.status, "report": a.report, "export_jsonl": _abs(a.export_jsonl),
        "export_dir": _abs(a.export_dir), "repostprocess": a.repostprocess, "verbose": a.verbose,
        "ignore_balance": a.ignore_balance, "max_cost_usd": a.max_cost, "unfrozen": a.unfrozen,
    }
    cfg = load_config(a.config, overrides)
    if (a.status or a.report or a.export_jsonl or a.export_dir or a.repostprocess) and not os.path.isfile(cfg.db):
        print(f"no such DB: {cfg.db}")
        return 3
    return runner.main(cfg)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    sys.exit(main())
