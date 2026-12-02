"""Reproduce the reference rubric v3.0.0 run (C1 on 200 clips) and check it matches, number for number.

    python verify_reproduce.py

Runs, with this Python, from code/rubric_v3:
  1. the rubric test suite (63 tests)
  2. scripts.build_gt      -> truth facts + overlay + planted items     (example_run_c1_200/reproduced/)
  3. scripts.score_all     -> scores, report, results_v3.json            (.../reproduced/results/)
  4. scripts.export_facts  -> one row per truth fact for model c1
Then compares the stamps and hashes with EXPECTED and the files with example_run_c1_200/expected/.
Exit 0 = PASS (identical). No network, no GPU, no API key needed (the C1 claims are already converted).
"""
import filecmp
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code" / "rubric_v3"
# the reference run (200 clips of data + expected results) ships in evaluation.zip, not with the code:
# RUBRIC_EXAMPLE_RUN = its folder (repro/check_rubric.py sets it to a working copy)
RUN = Path(os.environ.get("RUBRIC_EXAMPLE_RUN") or ROOT / "example_run_c1_200")
OUT = RUN / "reproduced"
EXPECTED = {"config_hash": "v3-75afff991f15", "overlay_hash": "a16c7b9e3c3d", "results_sha256": "a4a66ecc4b6f932b",
            "c1": "2.96", "teacher_gt": "8.91"}


def run(args, env):
    p = subprocess.run([sys.executable, "-m", *args], cwd=CODE, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f"FAILED: python -m {' '.join(args)}")
    return p.stdout


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", BENCH_DATA_ROOT=str(RUN / "truth_input"),
               BENCH_OUT_ROOT=str(OUT), BENCH_JUDGE_BACKEND=os.environ.get("BENCH_JUDGE_BACKEND", "lexical"))
    checks = []
    t = run(["tests.run_all"], dict(os.environ, PYTHONIOENCODING="utf-8"))
    passed = [int(a) for a, b in re.findall(r"(\d+)/(\d+) passed", t)]
    total = [int(b) for a, b in re.findall(r"(\d+)/(\d+) passed", t)]
    checks.append(("tests", sum(passed) == sum(total) and sum(total) > 0, f"{sum(passed)}/{sum(total)} passed"))
    b = run(["scripts.build_gt", "--timestamp", "2026-11-30T00:00:00Z"], env)
    s = run(["scripts.score_all", "--preds", str(RUN / "preds")], env)
    run(["scripts.export_facts", "--model", "c1", "--preds", str(RUN / "preds")], env)
    m = re.search(r"config_hash=(\S+) overlay_hash=(\S+)", b)
    checks.append(("config_hash", m and m.group(1) == EXPECTED["config_hash"], m and m.group(1)))
    checks.append(("overlay_hash", m and m.group(2) == EXPECTED["overlay_hash"], m and m.group(2)))
    h = re.search(r"results sha256: (\S+)", s)
    checks.append(("results_sha256", h and h.group(1) == EXPECTED["results_sha256"], h and h.group(1)))
    for model in ("c1", "teacher_gt"):
        mm = re.search(rf"^{model}\s+(\d+\.\d+)", s, re.M)
        checks.append((f"score {model}", mm and mm.group(1) == EXPECTED[model], mm and mm.group(1)))
    for f in ("results_v3.json", "report_v3.md", "fact_results_c1_default.jsonl"):
        same = filecmp.cmp(OUT / "results" / f, RUN / "expected" / f, shallow=False)
        checks.append((f"file {f}", same, "identical" if same else "DIFFERS"))
    ok = all(c[1] for c in checks)
    for name, good, val in checks:
        print(f"{'PASS' if good else 'FAIL'}  {name:36s} {val}")
    print("\nREPRODUCED: identical to the reference run" if ok else "\nNOT REPRODUCED: see FAIL lines")
    print(s.strip())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
