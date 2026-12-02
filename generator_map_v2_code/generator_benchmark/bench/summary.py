"""One table across models from each model's results/run_report.json (+ generation_report.json)."""
import csv
import json
from pathlib import Path


def _g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def collect(run_root: Path, models: list[str]) -> list[dict]:
    rows = []
    for m in models:
        d = run_root / m
        gen = json.loads((d / "generation_report.json").read_text()) if (d / "generation_report.json").exists() else {}
        rp = d / "results" / "run_report.json"
        rep = json.loads(rp.read_text()) if rp.exists() else {}
        h = rep.get("headline", {}) or {}
        rows.append({"model": m, "status": rep.get("status", "not evaluated"), "samples": gen.get("expected"),
                     "generated": (gen.get("n", 0) - gen.get("failed", 0)) if gen else None, "placeholders": gen.get("placeholders"), "rtf": gen.get("rtf"),
                     **{f"points_{k}": v for k, v in (rep.get("points") or {}).items()},
                     **{f"headline_{k}": v for k, v in h.items() if isinstance(v, (int, float))}})
    return rows


def write(run_root: Path, models: list[str]) -> list[dict]:
    rows = collect(run_root, models)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(run_root / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (run_root / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def pretty(rows: list[dict]) -> str:
    pts = [c for c in rows[0] if c.startswith("points_")] if rows else []
    cols = ["model", "status", "generated", "placeholders", "rtf"] + pts
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    line = lambda r: "  ".join(str(r.get(c, "") if r.get(c) is not None else "-").ljust(w[c]) for c in cols)
    return "\n".join([line({c: c for c in cols}), *map(line, rows)])
