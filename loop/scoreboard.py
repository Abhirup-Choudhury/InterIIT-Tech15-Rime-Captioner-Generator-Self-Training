"""Held-out scores over a run: how much the captioner and the generator changed, and which versions are best.

Every evaluation scores the same held-out clips, so a change is measured clip by clip (paired) against the first
evaluation (before any training) and against the previous one, with a 95 % bootstrap interval over the clips: if the
interval includes 0, the change is not distinguishable from noise.

runs/<run>/
  scores.csv                     one row per evaluation: both scores, their changes, intervals, best flags
  eval/step_<N>.jsonl            per held-out clip: the caption and its score, the generator's score and CER
  best/captioner_lora/           best captioner so far (PEFT LoRA on models/moss_r1_grpo200) + best/captioner_info.json
  best/generator/                best generator so far (merged, loads with infer.py --ckpt) + best/generator_info.json
Captioner score = rubric score out of 10 (higher is better). Generator score = share of the requested measurable facts
the audio delivers (rubric DSP relevance, higher is better); a version whose CER is more than 0.02 above the starting
CER cannot become best.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

CER_SLACK = 0.02
COLUMNS = ["step_AB", "captioner_score_x10", "captioner_change_from_start", "captioner_change_from_start_lo",
           "captioner_change_from_start_hi", "captioner_change_from_prev", "captioner_is_best",
           "generator_dsp_relevance", "generator_change_from_start", "generator_change_from_start_lo",
           "generator_change_from_start_hi", "generator_change_from_prev", "generator_cer", "generator_cer_change",
           "generator_voice_cos", "generator_is_best", "captioner_noise_band", "generator_noise_band"]


def paired_change(now: dict, ref: dict, scale: float = 1.0, n_boot: int = 10000, seed: int = 12345) -> dict:
    """Mean of (now - ref) over the clips in both, times scale, with a 95 % bootstrap interval over clips."""
    ids = sorted(c for c in now if c in ref and now[c] is not None and ref[c] is not None)
    if not ids:
        return {"delta": None, "lo": None, "hi": None, "n": 0}
    d = np.array([now[c] - ref[c] for c in ids], dtype=np.float64) * scale
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return {"delta": round(float(d.mean()), 4), "lo": round(float(np.quantile(boot, 0.025)), 4),
            "hi": round(float(np.quantile(boot, 0.975)), 4), "n": len(ids)}


def noise_floor(repeat: dict, first: dict, scale: float = 1.0) -> dict:
    """Two evaluations of the SAME weights: how much a score moves with no training. `band` is the 95 % range of the
    mean change expected from run-to-run randomness alone (1.96 x sd of the per-clip differences / sqrt(n))."""
    ids = sorted(c for c in repeat if c in first and repeat[c] is not None and first[c] is not None)
    if len(ids) < 2:
        return {"diff": None, "band": None, "clip_abs_diff": None, "n": len(ids)}
    d = np.array([repeat[c] - first[c] for c in ids], dtype=np.float64) * scale
    return {"diff": round(float(d.mean()), 4), "band": round(float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), 4),
            "clip_abs_diff": round(float(np.abs(d).mean()), 4), "n": len(ids)}


def mean_by_type(rows: list[dict], scale: float = 1.0) -> dict:
    """Mean per rubric item type over the clips that have that type."""
    acc: dict[str, list] = {}
    for r in rows:
        for t, v in (r or {}).items():
            if v is not None:
                acc.setdefault(t, []).append(v)
    return {t: round(scale * float(np.mean(v)), 4) for t, v in sorted(acc.items())}


# ---- best versions --------------------------------------------------------------------------------------------------
def info_path(run_dir, model: str) -> Path:
    return Path(run_dir) / "best" / f"{model}_info.json"


def read_info(run_dir, model: str) -> dict | None:
    p = info_path(run_dir, model)
    return json.loads(p.read_text()) if p.is_file() else None


def write_info(run_dir, model: str, info: dict) -> None:
    p = info_path(run_dir, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(p)


def best_from_disk(run_dir, best: dict) -> dict:
    """After a resume the exported best/ folders can be newer than the checkpoint: never replace them by worse ones."""
    out = dict(best)
    for model in ("captioner", "generator"):
        info = read_info(run_dir, model)
        if info and info["score"] > out.get(model, {}).get("score", float("-inf")):
            out[model] = {"step": info["step"], "score": info["score"]}
    return out


def is_new_best(best: dict, model: str, score: float, cer: float | None = None, start_cer: float | None = None) -> bool:
    if model == "generator" and cer is not None and start_cer is not None and cer > start_cer + CER_SLACK:
        return False
    return score > best.get(model, {}).get("score", float("-inf"))


# ---- the table ------------------------------------------------------------------------------------------------------
def table(eval_rows: list[dict]) -> list[dict]:
    """One row per evaluated step (a step re-evaluated after a resume keeps its latest values)."""
    latest = {r["step"]: r for r in eval_rows}
    out = []
    for s in sorted(latest):
        r = latest[s]
        out.append({"step_AB": s / 2 if s % 2 else s // 2, "captioner_score_x10": r["cap_score_x10"],
                    "captioner_change_from_start": r["cap_change_start"]["delta"],
                    "captioner_change_from_start_lo": r["cap_change_start"]["lo"],
                    "captioner_change_from_start_hi": r["cap_change_start"]["hi"],
                    "captioner_change_from_prev": r["cap_change_prev"]["delta"],
                    "captioner_is_best": int(r["best_captioner"]), "generator_dsp_relevance": r["gen_rel_dsp"],
                    "generator_change_from_start": r["gen_change_start"]["delta"],
                    "generator_change_from_start_lo": r["gen_change_start"]["lo"],
                    "generator_change_from_start_hi": r["gen_change_start"]["hi"],
                    "generator_change_from_prev": r["gen_change_prev"]["delta"], "generator_cer": r["gen_cer"],
                    "generator_cer_change": r["gen_cer_change_start"]["delta"],
                    "generator_voice_cos": r["gen_voice_cos"], "generator_is_best": int(r["best_generator"]),
                    "captioner_noise_band": (r.get("noise") or {}).get("captioner", {}).get("band"),
                    "generator_noise_band": (r.get("noise") or {}).get("generator", {}).get("band")})
    return out


def write_csv(run_dir, eval_rows: list[dict]) -> Path:
    p = Path(run_dir) / "scores.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(table(eval_rows))
    return p


def format_table(eval_rows: list[dict]) -> str:
    sign = lambda x: "   -   " if x is None else f"{x:+.3f}"  # noqa: E731
    lines = ["  A+B step | captioner /10   change from start [95% interval]   | generator DSP   change [95% interval]"
             "          CER"]
    for r in table(eval_rows):
        lines.append(f"  {r['step_AB']:8} | {r['captioner_score_x10']:7.3f}{'*' if r['captioner_is_best'] else ' '}  "
                     f"{sign(r['captioner_change_from_start'])} [{sign(r['captioner_change_from_start_lo'])}, "
                     f"{sign(r['captioner_change_from_start_hi'])}] | {r['generator_dsp_relevance']:7.3f}"
                     f"{'*' if r['generator_is_best'] else ' '}  {sign(r['generator_change_from_start'])} "
                     f"[{sign(r['generator_change_from_start_lo'])}, {sign(r['generator_change_from_start_hi'])}]  "
                     f"{r['generator_cer']:.3f}")
    noise = next((r["noise"] for r in reversed(eval_rows) if r.get("noise")), None)
    if noise:
        lines.append(f"  noise floor (same weights evaluated twice): captioner +-{noise['captioner']['band']}, generator "
                     f"+-{noise['generator']['band']}: smaller changes are not evidence of learning")
    lines.append("  * = new best at that evaluation (best/ holds the latest starred version)")
    return "\n".join(lines)
