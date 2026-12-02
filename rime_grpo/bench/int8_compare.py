#!/usr/bin/env python
"""Compare the bf16 baseline with the int8-backbone benchmark runs -> runs/int8_compare.md (and stdout).

Per run (steps 2.. only: step 1 includes start-up effects): median s/step, s/clip, phase breakdown (slowest GPU),
peak GiB per phase (max over GPUs), sync check, KL, reward, examiner $/step, held-out eval before/after, and the
projected hours for one epoch of sample_10k (9,415 clips) and sample_20k (21,045) at the run's clips/step and G.

Run:  .venv/bin/python bench/int8_compare.py [run ...]     (default: the runs below that exist)
"""
import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUNS = [
    ("A bf16 (baseline)", "sample64_g8"),
    ("B int8", "bench_int8"),
    ("C int8 + every_2", "bench_int8_every2"),
    ("D int8, 32 clips/step, vLLM 0.70", "bench_int8_b32"),
    ("old loop, 1 GPU + local examiner", "grpo_g8_partial256"),
]
PHASES = ["vllm_wake_sync", "generate", "ref_forward", "score_wait", "policy_fwd_bwd", "grad_exchange",
          "wait_other_gpu", "optimizer", "checkpoint"]
POOLS = {"10k": 9415, "20k": 21045}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def load(run: str) -> dict | None:
    d = ROOT / "runs" / run
    if not ((d / "config.resolved.yaml").is_file() or (d / "config.json").is_file()):
        return None
    tl = d / "train_log.jsonl"
    rows = [json.loads(x) for x in open(tl) if x.strip()] if tl.is_file() else []
    rows = [r for r in rows if "step" in r and "seconds" in r]
    cfg_p = d / "config.resolved.yaml"
    cfg = yaml.safe_load(open(cfg_p)) if cfg_p.is_file() else json.load(open(d / "config.json"))
    crashed = not (d / "finished.json").is_file() and not (d / "adapter_final").exists()
    use = [r for r in rows if r["step"] >= 2] or rows
    t = cfg["train"]
    G = cfg["rollout"]["G"]
    cps = t["clips_per_step"]
    out = {"run": run, "steps": len(rows), "crashed": crashed, "int8": (d / "int8.json").is_file(),
           "clips_per_step": cps, "G": G, "grad_ckpt": t.get("grad_ckpt", "all"),
           "vllm_mem": cfg["vllm"]["gpu_memory_utilization"], "lr": t["lr"]}
    if not rows:
        return out
    s = med([r["seconds"] for r in use])
    out.update(s_step=s, s_clip=s / cps, phases={p: med([r.get("phases", {}).get(p) for r in use]) for p in PHASES})
    mem = {}
    for r in use:
        m = r.get("mem_gib")
        for g in (m if isinstance(m, list) else [m] if m else []):
            for k, v in g.items():
                mem[k] = max(mem.get(k, 0), v)
    out["mem"] = mem
    out["sync"] = med([r.get("sync_lp_abs_vs_policy") for r in use])
    out["sync_max"] = max([r.get("sync_lp_abs_vs_policy") or 0 for r in use])
    out["kl"] = med([r.get("kl") for r in use])
    out["reward"] = statistics.fmean(r["reward"] for r in rows)
    out["cost_step"] = med([(r.get("examiner") or {}).get("cost_usd_step") for r in use])
    ev = d / "eval_log.jsonl"
    if ev.is_file():
        e = [json.loads(x) for x in open(ev) if x.strip()]
        out["eval"] = (e[0]["reward"], e[-1]["reward"]) if e else None
    out["hours"] = {k: n / cps * s / 3600 for k, n in POOLS.items()}
    return out


def f(x, nd=1, unit=""):
    return "–" if x is None else f"{x:.{nd}f}{unit}"


def main() -> int:
    runs = [(lbl, r) for lbl, r in RUNS if not sys.argv[1:] or r in sys.argv[1:]]
    res = [(lbl, load(r)) for lbl, r in runs]
    res = [(lbl, x) for lbl, x in res if x]
    L = ["# int8 Qwen backbone vs bf16: GRPO step benchmark", "",
         "2x RTX 6000 Ada 48 GB, sample_10k, G=8, LoRA r=32 on the LLM projections, API examiner. Medians over "
         "steps 2.. (step 1 excluded). Times are the slowest GPU's phases; memory is the peak over both GPUs.", "",
         "| run | clips/step | ckpt | s/step | s/clip | gen | ref | fwd/bwd | xchg | wait | GiB gen | GiB train | sync | KL | $/step | eval before→after | h 10k | h 20k |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lbl, x in res:
        if "s_step" not in x:
            L.append(f"| {lbl} | {x['clips_per_step']} | {x['grad_ckpt']} | crashed before step 1 (out of memory) "
                     "| | | | | | | | | | | | | | |")
            continue
        p = x["phases"]
        ev = x.get("eval")
        L.append("| " + " | ".join([
            lbl, str(x["clips_per_step"]), x["grad_ckpt"], f(x["s_step"]), f(x["s_clip"], 2), f(p["generate"]),
            f(p["ref_forward"]), f(p["policy_fwd_bwd"]), f(p["grad_exchange"]), f(p["wait_other_gpu"]),
            f(x["mem"].get("generate")), f(x["mem"].get("train", x["mem"].get("train_device"))),
            f(x["sync"], 4), f(x["kl"], 5), f(x["cost_step"], 4),
            f"{ev[0]:.3f}→{ev[1]:.3f}" if ev else "–", f(x["hours"]["10k"]), f(x["hours"]["20k"])]) + " |")
    L += ["", "h 10k / h 20k = one epoch of the usable clips (9,415 / 21,045) at this run's s/step and clips/step, "
          "no eval or checkpoint time. The old-loop row ran on the partial set with a local examiner on the other "
          "GPU; listed for reference only."]
    txt = "\n".join(L) + "\n"
    (ROOT / "runs" / "int8_compare.md").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
