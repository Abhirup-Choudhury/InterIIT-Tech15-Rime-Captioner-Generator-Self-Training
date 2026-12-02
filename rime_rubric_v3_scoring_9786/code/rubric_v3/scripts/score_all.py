"""Score every captioner + controls under the three truth policies and write results + report.

    python -m scripts.score_all                       # preds from configs.paths.PREDS_DIR
    python -m scripts.score_all --preds path/to/preds_dir --out artifacts/results
"""
import argparse
import hashlib
import json
from pathlib import Path

from configs import paths
from scoring import report, runner


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(paths.PREDS_DIR))
    ap.add_argument("--out", default=str(paths.RESULTS_DIR))
    a = ap.parse_args(argv)
    res = runner.run(preds_dir=a.preds)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(res, sort_keys=True, ensure_ascii=False, indent=1, default=str)
    (out / "results_v3.json").write_text(blob, encoding="utf-8")
    md = report.render(res)
    (out / "report_v3.md").write_text(md, encoding="utf-8")
    st = res["stamps"]
    print(f"config_hash={st['config_hash']} overlay_hash={st['overlay_hash']} judge={st['judge_backend']}")
    for m, r in res["models"].items():
        if r.get("status") != "ok":
            print(f"{m:32s} {r['status']}")
        else:
            d = r["policies"]["default"]
            print(f"{m:32s} {d['score']:.2f}  [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]  n={d['n_clips']}")
    print("results sha256:", hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16])
    return res


if __name__ == "__main__":
    main()
