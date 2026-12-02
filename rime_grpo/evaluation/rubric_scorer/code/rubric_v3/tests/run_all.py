"""Run every test module: python -m tests.run_all"""
import subprocess
import sys

MODULES = ["test_matchers", "test_rubric", "test_pred_format", "test_truth", "test_false_other",
           "test_config", "test_runner", "test_determinism"]

if __name__ == "__main__":
    bad = []
    for m in MODULES:
        r = subprocess.run([sys.executable, "-m", f"tests.{m}"], capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        print(f"{m:20s} {'OK  ' if r.returncode == 0 else 'FAIL'} {last}")
        if r.returncode:
            bad.append(m)
            print(r.stdout[-3000:], r.stderr[-3000:])
    sys.exit(1 if bad else 0)
