"""Regression comparison: ranking of the captioners under rubric v2.0.1 vs v3.0.0 on the SAME predictions.

The v2.0.1 scorer lives in the team repo (not in this package). Run it there, save its scores as
JSON ({"model": score, ...} or {"models": {"model": {"score": x}}}), then:

    python -m scripts.compare_v2_v3 --v2 v2_scores.json --v3 artifacts/results/results_v3.json
"""
import argparse
import json

from scoring import stats as ST


def _v2(path):
    d = json.load(open(path, encoding="utf-8"))
    d = d.get("models", d)
    return {m: (v["score"] if isinstance(v, dict) else v) for m, v in d.items()
            if not m.startswith("control:") and (v if not isinstance(v, dict) else v.get("score")) is not None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", required=True)
    ap.add_argument("--v3", default="artifacts/results/results_v3.json")
    a = ap.parse_args(argv)
    v2 = _v2(a.v2)
    r3 = json.load(open(a.v3, encoding="utf-8"))
    v3 = {m: r["policies"]["default"]["score"] for m, r in r3["models"].items()
          if r.get("status") == "ok" and not m.startswith("control:")}
    common = sorted(set(v2) & set(v3))
    o2 = sorted(common, key=lambda m: (-v2[m], m))
    o3 = sorted(common, key=lambda m: (-v3[m], m))
    print("v2.0.1:", " > ".join(f"{m} ({v2[m]:.2f})" for m in o2))
    print("v3.0.0:", " > ".join(f"{m} ({v3[m]:.2f})" for m in o3))
    print(f"Kendall tau = {ST.kendall_tau(o2, o3):.3f}")
    for m in common:
        if o2.index(m) != o3.index(m):
            pt = r3["models"][m]["policies"]["default"]["per_type"]
            print(f"RANK CHANGE {m}: v2 #{o2.index(m) + 1} -> v3 #{o3.index(m) + 1}; v3 per-type:",
                  {t: (round(v["score"], 2) if v["score"] is not None else "n/e") for t, v in pt.items()})
    if not common:
        print("no common captioners")


if __name__ == "__main__":
    main()
