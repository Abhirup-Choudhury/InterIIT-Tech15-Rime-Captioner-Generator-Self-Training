"""Score vs size vs compute in one figure. Two compute measures are shown because they differ for a reason that is not the model:
  * single-stream RTF: one sample per call (what the first 1-item benchmark measured), the same for every model;
  * batched RTF: from the full run, where Parler / Svara / IndicSpeak / Qwen3 generate the 10 samples of an item in one call and
    Maya2 / VoxCPM2 do not (no batch support in our adapters), which flatters the batched ones.
A model is on the 3-D frontier if no other model is at least as good on score, size AND single-stream RTF (and better on one).
    python -m bench.plot3d runs/<run>"""
import csv
import sys
from pathlib import Path

SINGLE_RTF = {"indic-parler-tts": 0.699, "maya2": 0.204, "qwen3-tts": 1.006, "qwen3-tts-voicedesign": 1.031, "svara": 1.322,
              "indic-speak": 1.32, "voxcpm2": 0.479, "qwen2.5-omni-3b": 0.966}      # measured with batch = 1 (1 item x 10 samples)


def frontier(pts):
    """pts: (cost1, cost2, score) -> flags; costs lower is better."""
    return [not any(o[0] <= p[0] and o[1] <= p[1] and o[2] >= p[2] and (o[0] < p[0] or o[1] < p[1] or o[2] > p[2]) for o in pts) for p in pts]


def main(run: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in csv.DictReader(open(run / "pareto_and_ci.csv")) if r["points_total"]]
    for r in rows:
        r.update(p=float(r["params_b"]), s=float(r["points_total"]), lo=float(r["ci_lo"]), hi=float(r["ci_hi"]),
                 rb=float(r["rtf"]), r1=SINGLE_RTF[r["model"]])
    fl = frontier([(r["p"], r["r1"], r["s"]) for r in rows])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a, (xk, xl) in zip(ax, (("p", "parameters (billions)"), ("r1", "single-stream RTF (batch 1; lower = faster)"),
                                ("rb", "RTF in the full run (some models batched; lower = faster)"))):
        for r, on in zip(rows, fl):
            a.errorbar(r[xk], r["s"], yerr=[[r["s"] - r["lo"]], [r["hi"] - r["s"]]], fmt="o", ms=9 if on else 6, capsize=3,
                       color="tab:green" if on else "tab:gray")
            a.annotate(r["model"], (r[xk], r["s"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        a.set_xlabel(xl)
        a.set_ylabel("points / 8 (relevance + diversity + intelligibility), 95% CI")
        a.grid(alpha=.3)
    ax[0].set_title("green = on the 3-D frontier (score, size, single-stream RTF)")
    fig.tight_layout()
    fig.savefig(run / "pareto_3d.png", dpi=140)
    print("on the 3-D frontier:", [r["model"] for r, on in zip(rows, fl) if on])
    print("dominated:", [r["model"] for r, on in zip(rows, fl) if not on])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
