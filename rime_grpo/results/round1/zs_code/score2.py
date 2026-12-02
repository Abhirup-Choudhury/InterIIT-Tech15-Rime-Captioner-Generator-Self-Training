"""Rubric score (PS formula) and per-field confidence."""
import collections
from consensus import stability


def rubric(recs):
    tot = sum(r["w"] for r in recs) or 1.0
    gain = sum(r["w"] for r in recs if r["status"] == "stated")
    loss = sum(r["w"] for r in recs if r["status"] == "contradicted")
    ax = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in recs:
        a = ax[r["axis"]]; a[0] += r["w"]; a[1] += r["w"] * (r["status"] == "stated"); a[2] += r["w"] * (r["status"] == "contradicted")
    return {"score": round(max(0.0, (gain - loss) / tot), 4), "gain": round(gain, 3), "loss": round(loss, 3), "total": round(tot, 3),
            "stated": sum(r["status"] == "stated" for r in recs), "n": len(recs),
            "by_axis": {k: round(max(0.0, (v[1] - v[2]) / v[0]), 3) for k, v in ax.items()},
            "status_counts": dict(collections.Counter(r["status"] for r in recs))}


def field_confidence(gts, runs_atoms, run_recs, s_thr=0.6, c_thr=0.6, a_thr=0.6):
    """Per ground-truth atom: stability s (5-run agreement), judge trust t, confidence c = s*t, accuracy over runs, strategy."""
    out = []; n = len(run_recs)
    for i, g in enumerate(gts):
        s = stability(g, runs_atoms)
        t = sum(rr[i]["trust"] for rr in run_recs) / n
        acc = sum(rr[i]["status"] == "stated" for rr in run_recs) / n
        wrong = collections.Counter(rr[i]["status"] for rr in run_recs if rr[i]["status"] != "stated").most_common(1)
        c = round(s * t, 3); stable = s >= s_thr
        strong = c >= c_thr and acc >= a_thr
        strat = "keep" if strong else ("systematic_error" if stable else ("unstable_but_often_right" if acc >= a_thr else "unstable_and_wrong"))
        w = run_recs[0][i]["w"]
        out.append({"i": i, "id": g["id"], "item": g["item"], "axis": run_recs[0][i]["axis"], "w": w, "gt": run_recs[0][i]["gt"],
                    "stability": round(s, 3), "trust": round(t, 3), "confidence": c, "accuracy": round(acc, 3),
                    "main_failure": wrong[0][0] if wrong else None, "strategy": strat, "weak": not strong,
                    "priority": round(w * (1 - acc) + 0.5 * w * (1 - c), 3)})
    return out
