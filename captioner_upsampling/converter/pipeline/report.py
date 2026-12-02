"""Post-run analysis from the reference dataset.sqlite only (works during a run):

    python convert.py --db out/<name>.sqlite --report
    python -m the reference run.pipeline.report --db the reference dataset [--json]

Counts, cost and latency by group, cache hit rate, tokens, errors and throttles, runs and throughput, quality metrics
by language, post-processor rule counts, skipped / failed reasons, slowest clips, projection for the clips left."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from collections import Counter

from .state import METRIC_KEYS, Db


def _fmt_h(s: float | None) -> str:
    if s is None:
        return "?"
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def collect(db: Db) -> dict:
    c = db.conn
    out: dict = {"db": db.path, "summary": db.summary()}
    # runs: start / stop pairs from run_log
    runs = []
    cur = None
    for ts, ev, data in c.execute("SELECT ts, event, data FROM run_log WHERE event IN ('start','stop') ORDER BY ts"):
        d = json.loads(data) if data else {}
        if ev == "start":
            cur = {"start": ts, "scope": d.get("scope_total"), "workers": (d.get("config") or {}).get("workers"),
                   "max_calls": (d.get("config") or {}).get("max_calls")}
            runs.append(cur)
        elif cur is not None:
            cur.update(end=ts, reason=d.get("reason"), exit_code=d.get("exit_code"), finished=d.get("finished_this_run"),
                       spent_usd=d.get("spent_this_run_usd"), elapsed_s=d.get("elapsed_s"))
            cur = None
    out["runs"] = runs
    # throughput over the last hour of activity
    last = c.execute("SELECT MAX(started_at) FROM calls").fetchone()[0]
    if last:
        since = last - 3600
        n_calls = c.execute("SELECT COUNT(*) FROM calls WHERE ok=1 AND started_at>=?", (since,)).fetchone()[0]
        first = c.execute("SELECT MIN(started_at) FROM calls WHERE started_at>=?", (since,)).fetchone()[0]
        span = max(1.0, last - first) if first else 3600.0
        n_done = c.execute("SELECT COUNT(*) FROM status WHERE status='done' AND updated_at>=?", (since,)).fetchone()[0]
        out["recent"] = {"window_s": round(span), "calls_ok": n_calls, "calls_per_s": n_calls / span,
                         "clips_done": n_done, "clips_per_h": n_done / span * 3600}
    # projection for what is left
    counts = out["summary"]["counts"]
    left = counts["ready"] + counts["failed_retryable"]
    cost_per = out["summary"]["cost_usd"] / counts["done"] if counts["done"] else None
    rate = (out.get("recent") or {}).get("clips_per_h")
    out["projection"] = {"clips_left": left, "cost_usd": left * cost_per if cost_per else None,
                         "time_s": left / rate * 3600 if rate else None}
    # metrics by language
    by_lang = {}
    for lang, in c.execute("SELECT DISTINCT language FROM status WHERE status='done' ORDER BY language"):
        row = {}
        for k in METRIC_KEYS:
            v = c.execute(f"SELECT AVG(json_extract(metrics, '$.{k}')) FROM status WHERE status='done' AND language IS ? "
                          "AND metrics IS NOT NULL", (lang,)).fetchone()[0]
            if v is not None:
                row[k] = round(v, 4)
        row["n"] = c.execute("SELECT COUNT(*) FROM status WHERE status='done' AND language IS ?", (lang,)).fetchone()[0]
        by_lang[lang or "?"] = row
    out["metrics_by_language"] = by_lang
    # issue counts (scorer) over done clips
    issues: Counter = Counter()
    for (m,) in c.execute("SELECT metrics FROM status WHERE status='done' AND metrics IS NOT NULL"):
        issues.update((json.loads(m).get("issues") or {}))
    out["issues"] = dict(issues.most_common())
    # token totals
    p, cch, w, comp, cost = c.execute("SELECT SUM(prompt_tokens), SUM(cached_tokens), SUM(cache_write_tokens), "
                                      "SUM(completion_tokens), SUM(cost_usd) FROM calls").fetchone()
    out["tokens"] = {"prompt": p or 0, "cached": cch or 0, "cache_write": w or 0, "completion": comp or 0,
                     "cost_usd": cost or 0.0, "estimated_cost_calls": c.execute(
                         "SELECT COUNT(*) FROM calls WHERE cost_estimated=1").fetchone()[0]}
    # cache over time (per 1000 ok calls)
    series = []
    rows = c.execute("SELECT prompt_tokens, cached_tokens FROM calls WHERE ok=1 ORDER BY started_at").fetchall()
    for i in range(0, len(rows), 1000):
        chunk = rows[i:i + 1000]
        pt = sum(r[0] or 0 for r in chunk)
        series.append(round(sum(r[1] or 0 for r in chunk) / pt, 3) if pt else None)
    out["cache_series"] = series
    out["throttles"] = c.execute("SELECT COUNT(*) FROM calls WHERE ok=0 AND error_type IN ('rate','in_flight')").fetchone()[0]
    out["slowest"] = [dict(r) for r in c.execute(
        "SELECT clip_id, grp, total_s, prompt_tokens, completion_tokens FROM calls WHERE ok=1 ORDER BY total_s DESC LIMIT 5")]
    out["failed"] = [dict(r) for r in c.execute(
        "SELECT clip_id, status, last_error FROM status WHERE status IN ('failed_retryable') ORDER BY updated_at DESC LIMIT 20")]
    out["skipped_with_description"] = [dict(r) for r in c.execute(
        "SELECT clip_id, last_error FROM status WHERE status='skipped' AND TRIM(COALESCE(description_used, '')) != '' ORDER BY updated_at DESC LIMIT 20")]
    return out


def print_report(db: Db) -> None:
    r = collect(db)
    s = r["summary"]
    c = s["counts"]
    print(f"DB {r['db']}")
    print("status:  " + ", ".join(f"{k} {c[k]:,}" for k in ("ready", "done", "skipped", "failed_retryable", "total")))
    t = r["tokens"]
    print(f"cost:    ${t['cost_usd']:.4f} total" + (f", ${t['cost_usd'] / c['done']:.6f} per done clip" if c["done"] else "")
          + (f" ({t['estimated_cost_calls']} calls with an estimated cost)" if t["estimated_cost_calls"] else ""))
    print(f"tokens:  prompt {t['prompt']:,} (cached {t['cached']:,} = "
          f"{100 * t['cached'] / t['prompt'] if t['prompt'] else 0:.0f}%, cache writes {t['cache_write']:,}), "
          f"completion {t['completion']:,}")
    print("\nby group:")
    for grp, g in s["groups"].items():
        print(f"  {grp:<19s} {g['calls_ok']:>6d} ok {g['calls_failed']:>4d} failed | latency mean {(g['latency_mean_s'] or 0):.1f} s "
              f"p95 {(g['latency_p95_s'] or 0):.1f} s max {(g['latency_max_s'] or 0):.1f} s | in {(g['prompt_tokens_mean'] or 0):.0f} "
              f"(cached {(g['cached_tokens_mean'] or 0):.0f}) out {(g['completion_tokens_mean'] or 0):.0f} | "
              f"${(g['cost_mean_usd'] or 0):.6f}/call ${g['cost_sum_usd']:.4f}")
    if r["cache_series"]:
        print("cache hit rate per 1,000 calls: " + " ".join("-" if x is None else f"{100 * x:.0f}%" for x in r["cache_series"][-20:]))
    print(f"throttles (429 / in-flight 402): {r['throttles']}")
    if s["errors"]:
        print("errors:  " + ", ".join(f"{k} x{v}" for k, v in s["errors"].items()))
    if s["providers"]:
        print("served:  " + ", ".join(f"{k} x{v}" for k, v in s["providers"].items()))
    print("\nruns:")
    for run in r["runs"]:
        st = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["start"]))
        if "end" in run:
            print(f"  {st}  {_fmt_h(run.get('elapsed_s')):>8s}  {run.get('finished') or 0:>6,} clips  "
                  f"${run.get('spent_usd') or 0:.4f}  workers {run.get('workers')} calls<= {run.get('max_calls')}  -> {run.get('reason')}")
        else:
            print(f"  {st}  (running or killed without a stop event)  scope {run.get('scope')}")
    if r.get("recent"):
        rc = r["recent"]
        print(f"recent:  last {rc['window_s'] / 60:.0f} min of activity: {rc['calls_per_s']:.2f} calls/s, {rc['clips_per_h']:.0f} clips/h")
    p = r["projection"]
    print(f"left:    {p['clips_left']:,} clips" + (f" ~ ${p['cost_usd']:.2f}" if p["cost_usd"] else "")
          + (f" ~ {_fmt_h(p['time_s'])} at the recent rate" if p["time_s"] else ""))
    if s["metrics_mean"]:
        print("\nquality (claims scored against their own description, eval-5):")
        print("  all      " + ", ".join(f"{k} {v:.3f}" for k, v in s["metrics_mean"].items()))
        for lang, m in r["metrics_by_language"].items():
            print(f"  {lang:<8s} " + ", ".join(f"{k} {v:.3f}" for k, v in m.items() if k != "n") + f"  (n={m['n']:,})")
    if r["issues"]:
        print("scorer issues: " + ", ".join(f"{k} x{v}" for k, v in r["issues"].items()))
    cl = s["claims"]
    if cl["mean_kept"]:
        print(f"claims:  {cl['mean_kept']:.1f} kept per clip of {cl['mean_raw']:.1f} raw; {cl['invalid_total'] or 0} rejected by the schema")
    if s["postprocess"]:
        print("post-processor: " + ", ".join(f"{k} x{v}" for k, v in s["postprocess"].items()))
    if s["skipped_reasons"]:
        print("skipped: " + ", ".join(f"{k} x{v}" for k, v in s["skipped_reasons"].items()))
    if s["failed_reasons"]:
        print("failed:  " + ", ".join(f"{k} x{v}" for k, v in s["failed_reasons"].items()))
    if r["slowest"]:
        print("slowest calls: " + "; ".join(f"{x['clip_id']} {x['grp']} {x['total_s']:.0f} s" for x in r["slowest"]))
    if r["failed"]:
        print("failed_retryable (latest): " + "; ".join(f"{x['clip_id']}: {x['last_error']}" for x in r["failed"][:5]))
    if r["skipped_with_description"]:
        print("skipped despite a description (latest): " + "; ".join(
            f"{x['clip_id']}: {x['last_error']}" for x in r["skipped_with_description"][:5]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isfile(a.db):
        print(f"no such DB: {a.db}")
        return 1
    db = Db(a.db, "?", "?", [])          # read-only use: no seeding, no writes
    try:
        if a.json:
            print(json.dumps(collect(db), indent=1, ensure_ascii=False, default=str))
        else:
            print_report(db)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
