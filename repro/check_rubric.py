#!/usr/bin/env python3
"""Platform-tolerant version of rubric_scorer/verify_reproduce.py.

verify_reproduce.py demands byte-identical files, but its reference outputs were written on Windows (CRLF line
endings) and floating-point sums differ in the last digit between numpy builds. This script runs the same
verify_reproduce.py (which rebuilds example_run_c1_200/reproduced/) and then compares the outputs with:
  * line endings normalised,
  * every number equal within a relative tolerance of 1e-9 (absolute 1e-12),
  * every other value identical.
Exit 0 = the rubric reproduces its reference run on this machine.

The reference run (example_run_c1_200/: 200 clips of reference truth, the c1 predictions and the expected results) is
data and evaluation evidence, so it ships in evaluation.zip, not in this repository. Give its folder with --example or
RIME_RUBRIC_EXAMPLE (repro/paths.env). It is copied to repro/_work/rubric_example/ and run there, so the given folder is
never written to. Without it the check is skipped (exit 0, with a message).

    rime_grpo/.venv/bin/python repro/check_rubric.py --example /path/evaluation/example_run_c1_200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def close(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def same_json(p: Path, q: Path) -> bool:
    return close(json.loads(p.read_text(encoding="utf-8")), json.loads(q.read_text(encoding="utf-8")))


def same_jsonl(p: Path, q: Path) -> bool:
    a = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b = [ln for ln in q.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(a) == len(b) and all(close(json.loads(x), json.loads(y)) for x, y in zip(a, b))


def same_text(p: Path, q: Path) -> bool:
    return p.read_text(encoding="utf-8").replace("\r\n", "\n") == q.read_text(encoding="utf-8").replace("\r\n", "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", default=str(REPO / "rime_grpo" / "evaluation" / "rubric_scorer"))
    ap.add_argument("--example", default=os.environ.get("RIME_RUBRIC_EXAMPLE", ""),
                    help="the example_run_c1_200 folder from evaluation.zip (default: $RIME_RUBRIC_EXAMPLE)")
    ap.add_argument("--no-run", action="store_true", help="only compare (reproduced/ already rebuilt)")
    a = ap.parse_args()
    pkg = Path(a.pkg).resolve()
    src = Path(a.example) if a.example else pkg / "example_run_c1_200"
    if not (src / "expected" / "results_v3.json").is_file():
        print("rubric self-check SKIPPED: the reference run example_run_c1_200/ (in evaluation.zip) was not given; "
              "set RIME_RUBRIC_EXAMPLE or pass --example")
        return 0
    run = REPO / "repro" / "_work" / "rubric_example"
    if not a.no_run:
        if run.exists():
            shutil.rmtree(run)
        shutil.copytree(src, run, ignore=shutil.ignore_patterns("reproduced", "*.log"))
        p = subprocess.run([sys.executable, "verify_reproduce.py"], cwd=pkg, capture_output=True, text=True,
                           env=dict(os.environ, RUBRIC_EXAMPLE_RUN=str(run)))
        (run / "verify_reproduce_strict.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    exp, rep = run / "expected", run / "reproduced" / "results"
    checks = {
        "results_v3.json": same_json(exp / "results_v3.json", rep / "results_v3.json"),
        "report_v3.md": same_text(exp / "report_v3.md", rep / "report_v3.md"),
        "fact_results_c1_default.jsonl": same_jsonl(exp / "fact_results_c1_default.jsonl",
                                                    rep / "fact_results_c1_default.jsonl"),
    }
    res = json.loads((rep / "results_v3.json").read_text(encoding="utf-8"))
    scores = {m: round(v["policies"]["default"]["score"], 2) for m, v in res["models"].items()
              if v.get("status") == "ok"}
    want = {"c1": 2.96, "teacher_gt": 8.91, "control:golden": 9.88, "control:empty": 0.0, "control:generic": 0.0}
    for m, s in want.items():
        checks[f"score {m} = {s}"] = scores.get(m) == s
    for k, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    ok = all(checks.values())
    print("RUBRIC REPRODUCED (tolerant: line endings + 1e-9 relative)" if ok else "RUBRIC NOT REPRODUCED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
