"""Run logging for the GRPO trainer: text logs, per-step JSONL, TensorBoard, dashboard PNG, GPU memory sampling.

Files in runs/<run>/ (written by the rank-0 process unless noted):
  train.log            everything rank 0 logs (config, data report, one line per step, eval, checkpoints)
  rank<r>.log          each GPU's own log, including per-phase lines when log.verbose is on (written by rank r)
  train_log.jsonl      one row per optimizer step with every metric
  eval_log.jsonl       one row per evaluation
  memory.jsonl         peak GPU memory per phase, per GPU, per step
  examiner.jsonl       examiner calls / retries / rate limits / cache / cost, per step
  timing.jsonl         phase seconds per step (PhaseTimer convention: script, stage, gpus, seconds, gpu_hours)
  tb/                  TensorBoard scalars           plots/dashboard.png   the same curves as one picture
  samples/step_N.jsonl best and worst rollout of a few clips with their rewards
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path


def setup_logging(run_dir: Path, rank: int, verbose: bool) -> logging.Logger:
    log = logging.getLogger("grpo")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter(f"%(asctime)s [gpu{rank}] %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(run_dir / f"rank{rank}.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    if rank == 0:
        th = logging.FileHandler(run_dir / "train.log")
        th.setLevel(logging.INFO)
        th.setFormatter(fmt)
        log.addHandler(th)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else (logging.INFO if rank == 0 else logging.WARNING))
    sh.setFormatter(fmt)
    log.addHandler(sh)
    log.propagate = False
    return log


class MemSampler(threading.Thread):
    """Polls the device-level memory of one GPU (NVML, so it sees vLLM's allocator too) and keeps the peak."""

    def __init__(self, gpu_index: int, interval_s: float = 0.25):
        super().__init__(daemon=True)
        self.interval_s, self.peak, self.now = interval_s, 0.0, 0.0
        self._stop_evt = threading.Event()
        self._h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except Exception:  # noqa: BLE001
            self._h = None

    def run(self) -> None:
        while not self._stop_evt.is_set() and self._h is not None:
            try:
                self.now = self._nv.nvmlDeviceGetMemoryInfo(self._h).used / 2**30
                self.peak = max(self.peak, self.now)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval_s)

    def take(self) -> float:
        """Peak GiB since the previous take()."""
        p, self.peak = max(self.peak, self.now), 0.0
        return round(p, 2)

    def stop(self) -> None:
        self._stop_evt.set()


def append_jsonl(path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RunLogger:
    """Rank-0 sink for step / eval rows: JSONL + TensorBoard + dashboard."""

    TB_KEYS = ("reward", "esr", "ectr", "length_r", "words", "reward_std_in_group", "kl", "policy_loss", "grad_norm",
               "lr", "seconds", "zero_spread_groups", "dropped_groups", "sync_lp_abs_vs_policy",
               "esr_correct_share", "esr_abstain_share", "esr_wrong_share", "completion_tokens", "truncated")

    def __init__(self, run_dir: Path, gpus: int):
        self.run_dir, self.gpus = Path(run_dir), gpus
        (self.run_dir / "plots").mkdir(exist_ok=True)
        (self.run_dir / "samples").mkdir(exist_ok=True)
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.run_dir / "tb"))
        except Exception:  # noqa: BLE001
            self.tb = None

    def step(self, row: dict) -> None:
        append_jsonl(self.run_dir / "train_log.jsonl", row)
        s = row["step"]
        append_jsonl(self.run_dir / "memory.jsonl", {"step": s, "gib_peak_per_gpu": row["mem_gib"]})
        append_jsonl(self.run_dir / "examiner.jsonl", {"step": s, **row["examiner"]})
        append_jsonl(self.run_dir / "timing.jsonl",
                     {"script": "rime_train", "stage": "step", "step": s, "gpus": self.gpus,
                      "seconds": row["seconds"], "gpu_hours": round(row["seconds"] * self.gpus / 3600, 6),
                      "phases": row["phases"]})
        if self.tb is not None:
            for k in self.TB_KEYS:
                if isinstance(row.get(k), (int, float)):
                    self.tb.add_scalar(f"train/{k}", row[k], s)
            for k, v in row["phases"].items():
                self.tb.add_scalar(f"time/{k}", v, s)
            for g, m in enumerate(row["mem_gib"]):
                for k, v in m.items():
                    self.tb.add_scalar(f"mem_gib/gpu{g}_{k}", v, s)
            ex = row["examiner"]
            for k in ("cost_usd_total", "cost_usd_step", "latency_p50_s", "retries", "rate_limited", "cached_share"):
                if isinstance(ex.get(k), (int, float)):
                    self.tb.add_scalar(f"examiner/{k}", ex[k], s)
            self.tb.flush()

    def eval(self, row: dict) -> None:
        append_jsonl(self.run_dir / "eval_log.jsonl", row)
        if self.tb is not None:
            for k in ("reward", "esr", "ectr", "length_r", "words"):
                self.tb.add_scalar(f"eval/{k}", row[k], row["step"])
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
    x = [r["step"] for r in rows]
    col = lambda k: [r.get(k) for r in rows]  # noqa: E731
    fig, ax = plt.subplots(3, 4, figsize=(22, 13))
    fig.suptitle(f"{run_dir.name}   step {x[-1]} of {rows[-1].get('of', '?')}", fontsize=13)

    a = ax[0][0]
    a.plot(x, col("reward"), label="train (sampled rollouts)", color="tab:blue")
    if evals:
        a.plot([e["step"] for e in evals], [e["reward"] for e in evals], "o-", label="held-out (greedy)", color="tab:red")
    a.set_title("reward"); a.legend()

    a = ax[0][1]
    for k, lab in (("esr", "ESR (facts)"), ("ectr", "ECTR (timing)"), ("length_r", "length")):
        a.plot(x, col(k), label=lab)
    if evals:
        a.plot([e["step"] for e in evals], [e["esr"] for e in evals], "o--", label="ESR held-out", color="tab:red")
    a.set_title("reward components"); a.legend()

    a = ax[0][2]
    a.stackplot(x, col("esr_correct_share"), col("esr_abstain_share"), col("esr_wrong_share"),
                labels=["correct", "not given", "wrong"], colors=["tab:green", "lightgray", "tab:red"])
    a.set_ylim(0, 1); a.set_title("examiner answers (share of questions)"); a.legend(loc="lower left")

    a = ax[0][3]
    a.plot(x, col("reward_std_in_group"), label="reward std within a group")
    a2 = a.twinx()
    a2.bar(x, col("zero_spread_groups"), alpha=0.3, color="tab:orange", label="groups without spread")
    a2.bar(x, col("dropped_groups"), alpha=0.5, color="tab:red", label="groups dropped (examiner)")
    a.set_title("learning signal"); a.legend(loc="upper left", fontsize=8); a2.legend(loc="lower right", fontsize=8)

    a = ax[1][0]
    a.plot(x, col("kl"), color="tab:purple"); a.set_title("KL to the reference (per token)")
    a = ax[1][1]
    a.plot(x, col("grad_norm"), color="tab:brown"); a.set_title("gradient norm (before clipping)")
    a = ax[1][2]
    a.plot(x, col("lr"), color="tab:gray"); a.set_title("learning rate"); a.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    a = ax[1][3]
    a.plot(x, col("words"), label="words per caption")
    a.axhline(300, color="tab:red", ls=":", lw=1, label="scorer cut (300)")
    a.set_title("caption length"); a.legend()

    a = ax[2][0]
    names = [k for k in ("vllm_wake_sync", "generate", "vllm_sleep", "ref_forward", "score_wait", "policy_fwd_bwd",
                         "grad_exchange", "wait_other_gpu", "optimizer", "eval", "checkpoint") if any(k in r["phases"] for r in rows)]
    a.stackplot(x, *[[r["phases"].get(k, 0.0) for r in rows] for k in names], labels=names)
    a.plot(x, col("seconds"), color="black", lw=1, label="step total")
    a.set_title("seconds per step (slowest GPU per phase; the line is the wall time)"); a.legend(fontsize=7, loc="upper left")

    a = ax[2][1]
    n_gpu = len(rows[-1]["mem_gib"])
    for g in range(n_gpu):
        for k, ls in (("generate", "-"), ("train", "--")):
            a.plot(x, [r["mem_gib"][g].get(k) if g < len(r["mem_gib"]) else None for r in rows], ls, label=f"gpu{g} {k}")
    a.set_title("peak GPU memory (GiB)"); a.legend(fontsize=7)

    a = ax[2][2]
    a.plot(x, [r["examiner"].get("cost_usd_total") for r in rows], color="tab:green", label="cumulative cost ($)")
    a2 = a.twinx()
    a2.plot(x, [r["examiner"].get("latency_p50_s") for r in rows], color="tab:orange", label="latency p50 (s)")
    a2.plot(x, [r["examiner"].get("score_seconds") for r in rows], color="tab:blue", ls=":", label="scoring a step (s)")
    a.set_title("examiner cost and speed"); a.legend(loc="upper left"); a2.legend(loc="lower right")

    a = ax[2][3]
    a.plot(x, [r["examiner"].get("retries") for r in rows], label="retries")
    a.plot(x, [r["examiner"].get("rate_limited") for r in rows], label="429s")
    a.plot(x, [r["examiner"].get("failures") for r in rows], label="failed captions")
    a2 = a.twinx()
    a2.plot(x, col("sync_lp_abs_vs_policy"), color="tab:purple", ls="--", label="weight-sync check")
    a.set_title("examiner errors per step / weight sync"); a.legend(loc="upper left"); a2.legend(loc="upper right")

    for row in ax:
        for a in row:
            a.set_xlabel("step"); a.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = run_dir / "plots" / "dashboard.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)
