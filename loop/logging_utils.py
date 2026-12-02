"""Run logging of the alternating loop, laid out like rime_grpo's (rime_grpo/train/logging_utils.py).

Files in runs/<run>/ (written by the rank-0 process unless noted):
  train.log            config, data report, one line per step, evaluations, checkpoints
  rank<r>.log          each GPU's own log (per-phase lines when log.verbose)
  train_log.jsonl      one row per step with every metric
  eval_log.jsonl       one row per held-out evaluation
  memory.jsonl         peak GPU memory per phase, per step
  converter.jsonl      converter calls / retries / 429s / cache / cost, per step
  timing.jsonl         phase seconds per step (script, stage, gpus, seconds, gpu_hours): the GPU-hour record
  tb/                  TensorBoard scalars        plots/dashboard.png   the same curves as one picture
  samples/step_N.jsonl best / worst captions of a few clips (P1), judge captions (P2)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from config import ROOT  # noqa: F401
from rime_grpo.train.logging_utils import MemSampler, append_jsonl, read_jsonl, setup_logging

P1_KEYS = ("reward", "claim", "claim_score_x10", "audio", "length", "words", "n_claims", "kl_per_tok", "grad_norm",
           "lr", "sync_lp_abs", "truncated")
P2_KEYS = ("rel_dsp", "rel_cap", "cer", "broken", "div", "voice_cos", "grad_norm", "lr_scale")


class RunLogger:
    def __init__(self, run_dir: Path, gpus: int, tensorboard: bool = True):
        self.run_dir, self.gpus = Path(run_dir), gpus
        (self.run_dir / "plots").mkdir(exist_ok=True)
        (self.run_dir / "samples").mkdir(exist_ok=True)
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(self.run_dir / "tb"))
            except Exception:  # noqa: BLE001
                self.tb = None

    def step(self, row: dict) -> None:
        append_jsonl(self.run_dir / "train_log.jsonl", row)
        s, ph = row["step"], row["phase"]
        sec = row["seconds"]["step_total"]
        append_jsonl(self.run_dir / "memory.jsonl", {"step": s, "phase": ph, "gib": row["gpu_gib"]})
        append_jsonl(self.run_dir / "converter.jsonl", {"step": s, "phase": ph, "usd_total": row["converter_usd_total"],
                                                         **row["converter"]})
        append_jsonl(self.run_dir / "timing.jsonl",
                     {"script": "loop", "stage": f"step_{ph}", "step": s, "gpus": self.gpus, "seconds": sec,
                      "gpu_hours": round(sec * self.gpus / 3600, 6), "phases": row["seconds"]})
        if self.tb is not None:
            for k in (P1_KEYS if ph == "P1" else P2_KEYS):
                if isinstance(row.get(k), (int, float)):
                    self.tb.add_scalar(f"{ph}/{k}", row[k], s)
            for k, v in row["seconds"].items():
                self.tb.add_scalar(f"time_{ph}/{k}", v, s)
            self.tb.add_scalar("converter/usd_total", row["converter_usd_total"], s)
            self.tb.flush()

    def eval(self, row: dict) -> None:
        append_jsonl(self.run_dir / "eval_log.jsonl", row)
        if self.tb is not None:
            for k, v in row.items():
                if k != "step" and isinstance(v, (int, float)):
                    self.tb.add_scalar(f"eval/{k}", v, row["step"])
            self.tb.flush()

    def samples(self, step: int, rows: list[dict]) -> None:
        with open(self.run_dir / "samples" / f"step_{step:06d}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def plot(self) -> str | None:
        try:
            return plot_dashboard(self.run_dir)
        except Exception as e:  # noqa: BLE001  (a plot must never stop training)
            logging.getLogger("grpo").warning("dashboard plot failed: %r", e)
            return None

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()


def plot_dashboard(run_dir) -> str:
    """runs/<run>/plots/dashboard.png from train_log.jsonl and eval_log.jsonl (whole run, so it survives resumes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    rows = read_jsonl(run_dir / "train_log.jsonl")
    evals = read_jsonl(run_dir / "eval_log.jsonl")
    if not rows:
        return ""
    p1 = [r for r in rows if r["phase"] == "P1"]
    p2 = [r for r in rows if r["phase"] == "P2"]
    xs = lambda rs: [r["step"] for r in rs]  # noqa: E731
    col = lambda rs, k: [r.get(k) for r in rs]  # noqa: E731
    fig, ax = plt.subplots(3, 4, figsize=(23, 13))
    fig.suptitle(f"{run_dir.name}   step {rows[-1]['step']}   ({len(p1)} captioner, {len(p2)} generator steps)", fontsize=13)

    def lines(a, rs, keys, title):
        for k, lab in keys:
            a.plot(xs(rs), col(rs, k), label=lab)
        a.set_title(title)
        a.legend(fontsize=8)

    lines(ax[0][0], p1, (("reward", "reward"), ("claim", "claim"), ("audio", "audio round trip"), ("length", "length")),
          "P1 captioner reward")
    a = ax[0][1]
    a.plot(xs(p1), col(p1, "claim_score_x10"), label="train (sampled)")
    if evals:
        a.plot(xs(evals), col(evals, "cap_score_x10"), "o-", color="tab:red", label="held-out (greedy)")
    a.set_title("captioner rubric score /10")
    a.legend(fontsize=8)
    lines(ax[0][2], p1, (("words", "words"), ("n_claims", "claims")), "caption length / claims")
    ax[0][2].axhline(300, color="tab:red", ls=":", lw=1)
    lines(ax[0][3], p1, (("kl_per_tok", "KL to C0 (per token)"),), "captioner KL")

    lines(ax[1][0], p2, (("rel_dsp", "DSP relevance"), ("rel_cap", "heard facts (caption)"), ("div", "voice spread")),
          "P2 generator rewards")
    a = ax[1][1]
    a.plot(xs(p2), col(p2, "cer"), label="train CER")
    if evals:
        a.plot(xs(evals), col(evals, "gen_cer"), "o-", color="tab:red", label="held-out CER")
    a.set_title("intelligibility (CER, lower is better)")
    a.legend(fontsize=8)
    a = ax[1][2]
    ev = [e for e in evals if e.get("cap_change_start", {}).get("delta") is not None]
    for key, lab, scale, color in (("cap_change_start", "captioner (score /10)", 1.0, "tab:blue"),
                                   ("gen_change_start", "generator (DSP relevance x10)", 10.0, "tab:orange")):
        if ev and all(e[key]["delta"] is not None for e in ev):
            y = [scale * e[key]["delta"] for e in ev]
            err = [[scale * (e[key]["delta"] - e[key]["lo"]) for e in ev], [scale * (e[key]["hi"] - e[key]["delta"]) for e in ev]]
            a.errorbar(xs(ev), y, yerr=err, fmt="o-", capsize=3, color=color, label=lab)
    a.axhline(0.0, color="black", lw=0.8)
    a.set_title("held-out change since the start (95% interval)")
    if ev:
        a.legend(fontsize=8)
    a = ax[1][3]
    a.plot(xs(p1), col(p1, "grad_norm"), label="captioner")
    a.plot(xs(p2), col(p2, "grad_norm"), label="generator")
    a.set_title("gradient norm (before clipping)")
    a.set_yscale("log")
    a.legend(fontsize=8)

    for a, rs, ph in ((ax[2][0], p1, "P1"), (ax[2][1], p2, "P2")):
        if rs:
            names = sorted({k for r in rs for k in r["seconds"] if k != "step_total"},
                           key=lambda k: -sum(r["seconds"].get(k, 0.0) for r in rs))[:8]
            a.stackplot(xs(rs), *[[r["seconds"].get(k, 0.0) for r in rs] for k in names], labels=names)
            a.plot(xs(rs), [r["seconds"]["step_total"] for r in rs], color="black", lw=1, label="step total")
            a.legend(fontsize=7, loc="upper left")
        a.set_title(f"{ph} seconds per step (slowest GPU per phase)")
    a = ax[2][2]
    a.plot(xs(rows), [max((v for k, v in r["gpu_gib"].items() if not k.endswith("_torch")), default=None) for r in rows])
    a.axhline(47.4, color="tab:red", ls=":", lw=1)
    a.set_title("peak GPU memory per step (GiB, NVML)")
    a = ax[2][3]
    a.plot(xs(rows), col(rows, "converter_usd_total"), color="tab:green", label="spend ($)")
    a2 = a.twinx()
    a2.plot(xs(rows), [r["converter"].get("rate_limited") for r in rows], color="tab:orange", label="429s")
    a2.plot(xs(rows), [r["converter"].get("failed_items") for r in rows], color="tab:red", label="failed")
    a.set_title("converter cost and errors")
    a.legend(loc="upper left", fontsize=8)
    a2.legend(loc="lower right", fontsize=8)
    for r_ in ax:
        for a in r_:
            a.set_xlabel("step")
            a.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = run_dir / "plots" / "dashboard.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


__all__ = ["MemSampler", "RunLogger", "append_jsonl", "read_jsonl", "setup_logging", "plot_dashboard"]
