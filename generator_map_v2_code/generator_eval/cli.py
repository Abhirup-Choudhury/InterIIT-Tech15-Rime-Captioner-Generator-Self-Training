"""Generator evaluator command line.
  python cli.py selfcheck --language hindi [--n 500] [--skip-b]
  python cli.py reference --language hindi --n 1000 [--include eval_set.txt] [--force]
  python cli.py estimate  --run-dir runs/r1 --profile dev [--items eval_set.txt | --jsonl items.jsonl] [--limit N]
  python cli.py run       --run-dir runs/r1 --mode eval --profile dev [--ckpt-hash H] [--budget 2.5] [--limit N] [--items ... | --jsonl ...]
  python cli.py compare   --run runs/r2 --against runs/r1
  python cli.py rescore   --run runs/r2"""
import argparse
import json
import sqlite3
from pathlib import Path

from core import data, settings
from relevance.claims import open_store, store_get


def load_items(run_dir: Path, items_file: str | None, jsonl: str | None) -> list[dict]:
    """Items of a run: a JSONL file, or clip_ids (from --items, else the clip folders of the run) from the database."""
    if jsonl:
        return data.items_from_jsonl(jsonl)
    if items_file:
        ids = [l.strip() for l in open(items_file, encoding="utf-8") if l.strip()]
    else:
        ids = sorted(p.name for p in run_dir.iterdir() if p.is_dir() and p.name != "results")
    con = data.connect()
    missing = [c for c in ids if not con.execute("SELECT 1 FROM training_clips WHERE clip_id = ?", (c,)).fetchone()]
    if missing:
        raise SystemExit(f"{len(missing)} clip_ids are not in the database, e.g. {missing[:3]}; use --jsonl for them")
    return [data.load_item(con, c) for c in ids]


def judge_call_cost() -> tuple[float, str]:
    """Mean cost of the judge calls in the LLM cache (the pilot's), else the starting guess."""
    path = settings.CACHE_DIR / "llm_cache.sqlite"
    if path.is_file():
        n, mean = sqlite3.connect(path).execute(
            "SELECT COUNT(*), AVG(cost_usd) FROM calls WHERE kind = 'judge'").fetchone()
        if n:
            return float(mean), f"mean of {n} cached judge calls"
    return settings.LLM_COST_GUESS_USD["judge"], "LLM_COST_GUESS_USD (no judge call cached yet; run scripts.pilot)"


def estimate(run_dir: Path, profile: str, items: list[dict]) -> dict:
    """LLM calls and cost a run would need at most (cache hits make it cheaper). Spends nothing."""
    from scoring.report import limited
    prof = settings.PROFILES[profile]
    items = limited(items, profile)
    k = max(data.count_generated(run_dir, i.get("clip_id") or i["item_id"]) for i in items)
    judged = k if prof["judged"] is None else min(prof["judged"], k)
    cstore = open_store()
    converts = sum(1 for i in items if not i.get("claims_json") and store_get(cstore, i["description"]) is None)
    per_call, source = judge_call_cost()
    if settings.LLM_BACKEND == "local":
        per_call, source = 0.0, f"local model {settings.LOCAL_LLM_ID}: no cost, GPU time only (~3-8 s per judge call)"
    cost = len(items) * judged * per_call + converts * settings.LLM_COST_GUESS_USD["convert"]
    return {"items": len(items), "k": k, "judge_calls": len(items) * judged, "convert_calls": converts,
            "cost_per_judge_call": round(per_call, 6), "cost_source": source, "max_cost_usd": round(cost, 4),
            "budget_usd": prof["budget_usd"],
            "fits_budget": None if prof["budget_usd"] is None else cost <= prof["budget_usd"]}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck", help="ground-truth self-check (SPEC 7)")
    s.add_argument("--language", choices=["hindi", "tamil"], required=True)
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--skip-b", action="store_true")
    s = sub.add_parser("reference", help="build the frozen naturalness reference (SPEC 10.5)")
    s.add_argument("--language", choices=["hindi", "tamil"], required=True)
    s.add_argument("--n", type=int, default=1000)
    s.add_argument("--include")
    s.add_argument("--force", action="store_true")
    for name in ("estimate", "run"):
        s = sub.add_parser(name, help="LLM calls and cost, spends nothing" if name == "estimate" else "score a run")
        s.add_argument("--run-dir", type=Path, required=True)
        s.add_argument("--profile", choices=list(settings.PROFILES), required=True)
        g = s.add_mutually_exclusive_group()
        g.add_argument("--items", help="file of clip_ids (default: the clip folders of the run)")
        g.add_argument("--jsonl", help="items without a database row: item_id, language, text, description")
        s.add_argument("--limit", type=int, help="score at most N items (overrides ITEM_LIMIT; 1 = a single item)")
        if name == "run":
            s.add_argument("--mode", choices=["train", "eval"], required=True)
            s.add_argument("--ckpt-hash", help="generator checkpoint hash, recorded in the manifest")
            s.add_argument("--budget", type=float, help="LLM budget in USD for this run (overrides the profile's)")
    s = sub.add_parser("compare", help="run vs run (round vs round, per-item differences)")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--against", type=Path, required=True)
    s.add_argument("--model", type=Path, help=f"preference model (default {settings.PROXY_MODEL})")
    s = sub.add_parser("rescore", help="scores and reports again from the stored tables")
    s.add_argument("--run", type=Path, required=True)
    a = p.parse_args(argv)
    if getattr(a, "limit", None) is not None:
        settings.ITEM_LIMIT = a.limit

    if a.cmd == "selfcheck":
        from scripts import gt_selfcheck
        gt_selfcheck.main(["--language", a.language, "--n", str(a.n)] + (["--skip-b"] if a.skip_b else []))
    elif a.cmd == "reference":
        from scripts import build_reference
        build_reference.main(["--language", a.language, "--n", str(a.n)] + (["--include", a.include] if a.include
                                                                             else []) + (["--force"] if a.force else []))
    elif a.cmd == "estimate":
        print(json.dumps(estimate(a.run_dir, a.profile, load_items(a.run_dir, a.items, a.jsonl)), indent=1))
    elif a.cmd == "run":
        from scoring import report
        if a.budget is not None:
            settings.PROFILES[a.profile] = {**settings.PROFILES[a.profile], "budget_usd": a.budget}
        rep = report.run(load_items(a.run_dir, a.items, a.jsonl), a.run_dir, a.mode, a.profile, a.ckpt_hash)
        print(json.dumps({"status": rep.status, "incomplete_reason": rep.incomplete_reason, "points": rep.points,
                          "llm_usage": rep.llm_usage, "results": str(a.run_dir / "results")}, indent=1))
    elif a.cmd == "compare":
        from scoring import report
        print(json.dumps(report.compare(a.against, a.run, a.model), indent=1))
    else:
        from scoring import report
        rep = report.rescore(a.run / "results")
        print(json.dumps({"status": rep.status, "points": rep.points, "headline": rep.headline}, indent=1))


if __name__ == "__main__":
    main()
