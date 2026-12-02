"""Re-render the markdown report from a saved results JSON.

    python -m scripts.make_report artifacts/results/results_v3.json
"""
import json
import sys
from pathlib import Path

from scoring import report

if __name__ == "__main__":
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/results/results_v3.json")
    res = json.loads(p.read_text(encoding="utf-8"))
    out = p.with_name("report_v3.md")
    out.write_text(report.render(res), encoding="utf-8")
    print("wrote", out)
