"""Agreement of a candidate converter with the converter that built the GT claims (dataset_22k, v4-flash/Baidu, v7).

For each clip, the candidate's claims are matched one-to-one (greedy, per atom) with the stored GT claims of the SAME
description. A pair matches when: same atom, same polarity, same value (when either has one), the number within the
rubric tolerance (rubric_config.TOLERANCES; counts: COUNT_RULE), and, when both are timed, start and end within 0.25 s.
Reports precision / recall / F1 per atom and per group, plus cost per caption from the candidate's call log.

    rime_grpo/.venv/bin/python loop/calibrate_converter.py loop/runs/calib/qwen37/gt200.claims.jsonl [more.claims.jsonl ...]
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUBRIC = ROOT / "rime_rubric_v3_scoring_9786" / "code" / "rubric_v3"
ATOMS = ROOT / "rime_rubric_v3_scoring_9786" / "code" / "converter" / "converter" / "schema" / "atoms_v3.json"
sys.path.insert(0, str(RUBRIC))
from configs import rubric_config as RC  # noqa: E402

GROUP = {a: s["group"] for a, s in json.load(open(ATOMS))["atoms"].items()}
TIME_TOL = 0.25


def tol(atom, v):
    s = RC.TOLERANCES.get(atom)
    if not s:
        return 0.0
    return float(s["abs"]) if s["kind"] == "abs" else max(s["rel"] * abs(v), s.get("min", 0.0))


def same(c, g) -> bool:
    if c.get("atom") != g.get("atom"):
        return False
    if (c.get("polarity") or "present") != (g.get("polarity") or "present"):
        return False
    if (c.get("value") or g.get("value")) and c.get("value") != g.get("value"):
        return False
    cn, gn = c.get("number"), g.get("number")
    if cn is not None and gn is not None and abs(cn - gn) > tol(c["atom"], gn):
        return False
    cc, gc = c.get("count"), g.get("count")
    if cc is not None and gc is not None and abs(cc - gc) > max(RC.COUNT_RULE["abs_min"], RC.COUNT_RULE["rel"] * gc):
        return False
    if c.get("start") is not None and g.get("start") is not None:
        if abs(c["start"] - g["start"]) > TIME_TOL:
            return False
        ce, ge = c.get("end"), g.get("end")
        if ce is not None and ge is not None and abs(ce - ge) > TIME_TOL:
            return False
    return True


def match(cand: list, gt: list) -> tuple[dict, dict, dict]:
    """-> per atom: matched, n_cand, n_gt."""
    m, nc, ng = defaultdict(int), defaultdict(int), defaultdict(int)
    for c in cand:
        nc[c["atom"]] += 1
    for g in gt:
        ng[g["atom"]] += 1
    used = set()
    for g in gt:
        for i, c in enumerate(cand):
            if i not in used and same(c, g):
                used.add(i)
                m[g["atom"]] += 1
                break
    return m, nc, ng


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def report(path: Path) -> dict:
    gt = {}
    con = sqlite3.connect(f"file:{ROOT / 'dataset_22k' / 'dataset_22k.sqlite'}?mode=ro", uri=True)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        x = con.execute("select claims_json from status where clip_id=?", (r["clip_id"],)).fetchone()
        gt[r["clip_id"]] = json.loads(x[0])["claims"]
    M, NC, NG = defaultdict(int), defaultdict(int), defaultdict(int)
    for r in rows:
        m, nc, ng = match(r.get("claims") or [], gt[r["clip_id"]])
        for d, s in ((M, m), (NC, nc), (NG, ng)):
            for k, v in s.items():
                d[k] += v
    per_atom = {}
    for a in sorted(set(NC) | set(NG)):
        p = M[a] / NC[a] if NC[a] else 0.0
        rc = M[a] / NG[a] if NG[a] else 0.0
        per_atom[a] = {"group": GROUP.get(a, "?"), "gt": NG[a], "cand": NC[a], "P": round(p, 3), "R": round(rc, 3),
                       "F1": round(f1(p, rc), 3)}
    per_group = {}
    for gname in sorted({GROUP.get(a, "?") for a in per_atom}):
        mm = sum(M[a] for a in per_atom if GROUP.get(a) == gname)
        cc = sum(NC[a] for a in per_atom if GROUP.get(a) == gname)
        gg = sum(NG[a] for a in per_atom if GROUP.get(a) == gname)
        p, rc = (mm / cc if cc else 0.0), (mm / gg if gg else 0.0)
        per_group[gname] = {"gt": gg, "cand": cc, "P": round(p, 3), "R": round(rc, 3), "F1": round(f1(p, rc), 3)}
    mm, cc, gg = sum(M.values()), sum(NC.values()), sum(NG.values())
    overall = {"clips": len(rows), "gt": gg, "cand": cc, "P": round(mm / cc, 3), "R": round(mm / gg, 3),
               "F1": round(f1(mm / cc, mm / gg), 3)}
    db = path.with_suffix("").with_suffix(".sqlite")
    cost = None
    if db.exists():
        c2 = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        tot = c2.execute("select sum(cost_usd) from calls").fetchone()[0] or 0.0
        done = c2.execute("select count(*) from status where status='done'").fetchone()[0]
        cost = {"usd_total": round(tot, 4), "usd_per_caption": round(tot / max(1, done), 6)}
    return {"file": str(path), "overall": overall, "per_group": per_group, "per_atom": per_atom, "cost": cost}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        rep = report(Path(p))
        out = Path(p).with_name(Path(p).name.replace(".claims.jsonl", ".agreement.json"))
        out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"== {p}\n overall {rep['overall']}  cost {rep['cost']}")
        for g, v in rep["per_group"].items():
            print(f"  {g:20s} {v}")
        low = [(a, v) for a, v in rep["per_atom"].items() if v["gt"] >= 10 and v["F1"] < 0.8]
        print("  atoms F1<0.8 (gt>=10):", ", ".join(f"{a} {v['F1']} (P{v['P']} R{v['R']}, n{v['gt']})" for a, v in low))
