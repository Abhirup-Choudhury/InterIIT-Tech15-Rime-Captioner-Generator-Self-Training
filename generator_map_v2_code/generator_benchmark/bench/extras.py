"""What the PS asks for besides the scores: GPU-hours (failed runs included), bootstrap CIs, and a Pareto frontier of quality vs size / compute.

  * ledger.jsonl (one line per worker attempt / evaluation, written while running): GPU-hours = the time at least one job was running
    (the card is busy), also shown as process-hours (sum over jobs; larger when jobs overlapped);
  * model size = parameter count read from the safetensors headers in models/<name>/;
  * compute per model = generation seconds per second of audio (RTF) and total worker seconds;
  * quality = PS points (relevance + diversity + intelligibility; naturalness CMOS is judged by Rime) with the Appendix A bootstrap CI."""
import csv
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

from .paths import MODELS, ROOT

FOLDER = {"indic-parler-tts": "indic-parler-tts", "maya2": "maya2", "qwen3-tts": "qwen3-tts", "qwen3-tts-voicedesign": "qwen3-tts-voicedesign",
          "svara": "svara", "indic-speak": "indic-speak", "voxcpm2": "voxcpm2", "qwen2.5-omni-3b": "qwen2.5-omni-3b"}


def ledger_add(run_root: Path, kind: str, model: str, t0: float, t1: float, note: str = "") -> None:
    with open(run_root / "ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "model": model, "start": t0, "end": t1, "note": note}) + "\n")


def gpu_hours(run_root: Path) -> dict:
    rows = [json.loads(l) for l in open(run_root / "ledger.jsonl")] if (run_root / "ledger.jsonl").exists() else []
    busy, last_end = 0.0, 0.0
    for r in sorted(rows, key=lambda r: r["start"]):                 # union of intervals
        s, e = max(r["start"], last_end), r["end"]
        if e > s:
            busy += e - s
        last_end = max(last_end, e)
    return {"gpu_hours": busy / 3600, "process_hours": sum(r["end"] - r["start"] for r in rows) / 3600, "jobs": len(rows)}


def measured_rtf(run_root: Path, model: str) -> tuple[float | None, float]:
    """(generation seconds / seconds of audio, audio hours). Generation seconds = the time the model's workers ran (from the ledger:
    includes loading and any restarts), so it is an upper bound of the pure synthesis time."""
    import soundfile as sf
    audio = sum(sf.info(str(f)).duration for f in (run_root / model).glob("*/*.wav"))
    rows = [json.loads(l) for l in open(run_root / "ledger.jsonl")] if (run_root / "ledger.jsonl").exists() else []
    gen = sum(r["end"] - r["start"] for r in rows if r["kind"] == "generate" and r["model"] == model)
    return (round(gen / audio, 3) if audio and gen else None), audio / 3600


def params_b(model: str) -> float | None:
    total = 0
    for f in (MODELS / FOLDER.get(model, model)).rglob("*.safetensors"):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                c = 1
                for d in v["shape"]:
                    c *= d
                total += c
    return round(total / 1e9, 3) if total else None


def pareto_flags(pts: list[tuple[float, float]]) -> list[bool]:
    """(cost, quality): a point is on the frontier if no other point is at most as costly and at least as good (and one strictly)."""
    return [not any(o[0] <= p[0] and o[1] >= p[1] and (o[0] < p[0] or o[1] > p[1]) for o in pts) for p in pts]


def bootstrap_ci(results: Path, seed: int) -> dict:
    py = ROOT.parent / "venv" / "bin" / "python"
    r = subprocess.run([str(py), "-m", "scoring.bootstrap", str(results), "--seed", str(seed)], cwd=ROOT.parent / "generator_eval",
                       capture_output=True, text=True)
    f = results / "bootstrap_ci.json"
    return json.loads(f.read_text()) if f.exists() else {}


def write_report(run_root: Path, models: list[str], seed: int = 123) -> str:
    gh = gpu_hours(run_root)
    rows = []
    for m in models:
        d = run_root / m
        gen = json.loads((d / "generation_report.json").read_text()) if (d / "generation_report.json").exists() else {}
        ci = bootstrap_ci(d / "results", seed) if (d / "results" / "run_report.json").exists() else {}
        t = ci.get("total", {})
        rtf, audio_h = measured_rtf(run_root, m)
        rtf = rtf or gen.get("rtf")
        rows.append({"model": m, "params_b": params_b(m), "rtf": rtf, "audio_hours": round(audio_h, 2),
                     "worker_hours": round(sum(json.loads(l)["end"] - json.loads(l)["start"] for l in open(run_root / "ledger.jsonl")
                                               if json.loads(l)["kind"] == "generate" and json.loads(l)["model"] == m) / 3600, 3) if (run_root / "ledger.jsonl").exists() else None,
                     "points_total": t.get("value"), "ci_lo": t.get("lo"), "ci_hi": t.get("hi"), "n_items": t.get("n_items"),
                     **{f"{k}": ci.get(k, {}).get("value") for k in ("relevance", "diversity", "intelligibility")}})
    for key in ("params_b", "rtf"):
        ok = [r for r in rows if r["points_total"] is not None and r[key] is not None]
        flags = dict(zip([r["model"] for r in ok], pareto_flags([(r[key], r["points_total"]) for r in ok])))
        for r in rows:
            r[f"pareto_vs_{key}"] = flags.get(r["model"])
    with open(run_root / "pareto_and_ci.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (run_root / "compute.json").write_text(json.dumps(gh, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, key, lab in ((ax[0], "params_b", "parameters (billions)"), (ax[1], "rtf", "generation time / audio time (RTF)")):
            for r in rows:
                if r["points_total"] is None or r[key] is None:
                    continue
                a.errorbar(r[key], r["points_total"], yerr=[[r["points_total"] - (r["ci_lo"] or r["points_total"])], [(r["ci_hi"] or r["points_total"]) - r["points_total"]]], fmt="o", capsize=3)
                a.annotate(r["model"], (r[key], r["points_total"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
            a.set_xlabel(lab)
            a.set_ylabel("points (rel + div + intell, max 8)")
            a.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(run_root / "pareto.png", dpi=150)
    except Exception as e:
        print(f"  (no pareto plot: {type(e).__name__}: {e})")
    return f"GPU-hours (card busy): {gh['gpu_hours']:.2f}   process-hours: {gh['process_hours']:.2f}   jobs: {gh['jobs']}   -> {run_root / 'pareto_and_ci.csv'}"
