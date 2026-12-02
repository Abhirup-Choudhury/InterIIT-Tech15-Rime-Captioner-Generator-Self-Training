"""One trainer process of the data-parallel GRPO run (started once per GPU by scripts/rime_train.py).

Each process sees exactly one GPU and holds the trainable PyTorch copy of the captioner (LoRA) and an in-process
vLLM rollout engine that sleeps while the PyTorch copy trains. A step, on every GPU in parallel on its share of the
clips:

  1. wake + sync   vLLM wakes, the merged LoRA weights are pushed in                 (rime_grpo.train.moss_policy)
  2. generate      its clips x G rollouts
  3. sleep         vLLM frees the GPU
  4. score         examiner (API or local server) in a background thread, while ...
     reference     ... the reference pass runs (LoRA off, no grad)                    [skipped when beta = 0]
  5. advantages    per group; groups with a failed examiner call are dropped
  6. policy pass   prompt once + G completions per clip, forward + backward
  7. exchange      gradients summed over the GPUs (rime_grpo.train.comm), divided by the global token count
  8. update        clip, AdamW; weight fingerprints compared across GPUs

Everything that decides control flow (stop, failure rate, total steps) is computed from the exchanged data, so all
processes take the same decisions.

Run by the launcher:  python -m rime_grpo.train.loop --run-dir runs/<run> --rank R --world N [--resume-from DIR]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import signal
import statistics
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def chatml(system: str, user: str) -> str:
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def lr_at(step: int, total: int, base: float, warmup_ratio: float, schedule: str) -> float:
    warm = math.ceil(warmup_ratio * total)
    if step < warm:
        return base * (step + 1) / warm
    if schedule == "constant":
        return base
    prog = (step - warm) / max(1, total - warm)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def plan_steps(n_clips: int, clips_per_step: int, epochs: int, max_steps: int, seed: int) -> list[list[int]]:
    """Clip indices of every step. Each epoch is a new seeded shuffle; an incomplete last batch is dropped."""
    per_epoch = n_clips // clips_per_step
    steps = []
    for ep in range(epochs):
        idx = list(range(n_clips))
        random.Random(seed * 1000 + ep).shuffle(idx)
        steps += [idx[i * clips_per_step:(i + 1) * clips_per_step] for i in range(per_epoch)]
    return steps[:max_steps] if max_steps else steps


def share_of_rank(clips: list[dict], rank: int, world: int) -> list[dict]:
    """Longest clips first, dealt round-robin: every GPU gets the same number and a similar total length."""
    return sorted(clips, key=lambda c: (-c["duration_s"], c["clip_id"]))[rank::world]


class AsyncRunner:
    """An event loop in a background thread: examiner calls run there while the GPU works."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)


def make_examiner(cfg: dict, world: int):
    e = cfg["examiner"]
    if e["backend"] == "api":
        from ..examiner.api_client import ApiExaminer
        a = e["api"]
        return ApiExaminer(model=a["model"], provider=a["provider"], prompt_version=a["prompt_version"],
                           cache=a["cache"], warmup_after_s=a["warmup_after_s"],
                           concurrency=max(1, a["concurrency"] // world),
                           min_concurrency=max(1, a["min_concurrency"] // world), rpm=a["rpm"] // world,
                           max_retries=a["max_retries"], backoff_base_s=a["backoff_base_s"],
                           backoff_max_s=a["backoff_max_s"], timeout_s=a["timeout_s"], max_tokens=a["max_tokens"])
    from ..examiner.client import Examiner
    return Examiner(base_url=e["local"]["base_url"], model="examiner",
                    max_concurrency=max(1, e["local"]["concurrency"] // world), use_cache=False)


def examiner_snapshot(ex) -> dict:
    if hasattr(ex.stats, "snapshot"):
        return ex.stats.snapshot()
    s = ex.stats
    lat = sorted(s.latencies)
    return {"calls": s.calls, "attempts": s.calls, "retries": 0, "rate_limited": 0, "server_errors": 0,
            "bad_output": 0, "failures": s.failures, "warmups": 0, "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens, "cached_tokens": s.cached_prompt_tokens,
            "cache_write_tokens": 0, "cost_usd": 0.0, "concurrency_now": ex.max_concurrency,
            "latency_p50_s": round(lat[len(lat) // 2], 2) if lat else None,
            "latency_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else None}


COUNTERS = ("calls", "attempts", "retries", "rate_limited", "server_errors", "bad_output", "failures", "warmups",
            "prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens", "cost_usd")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--resume-from", default="")
    a = ap.parse_args()
    run_dir, rank, world = Path(a.run_dir), a.rank, a.world

    cpus = os.environ.get("RIME_CPUS", "")
    if cpus:
        try:
            os.sched_setaffinity(0, {c for part in cpus.split(",") for c in
                                     (range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1))})
        except (OSError, ValueError):
            pass
    # the in-process vLLM engine initialises torch.distributed for itself: a world of one per process
    os.environ.update({"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": str(int(os.environ.get("RIME_PORT_BASE", "29600")) + rank),
                       "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    sys.path.insert(0, str(ROOT))
    from . import ckpt as CK
    from . import config as C
    from .comm import Comm
    from .logging_utils import MemSampler, RunLogger, setup_logging

    cfg = C.load_resolved(run_dir / "config.resolved.yaml")
    log = setup_logging(run_dir, rank, cfg["log"]["verbose"])
    stop = {"flag": False}

    def on_signal(signum, _frame):
        if not stop["flag"]:
            log.warning("signal %s: finishing the current step, then checkpoint and stop", signum)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    comm = None
    try:
        comm = Comm(rank, world, os.environ.get("RIME_SOCK") or str(run_dir / "comm.sock"), bytes.fromhex(os.environ["RIME_COMM_KEY"]))
        train(cfg, run_dir, rank, world, a.resume_from, comm, log, stop, CK, MemSampler, RunLogger)
        code = 0
    except BaseException:  # noqa: BLE001
        log.error("trainer process failed:\n%s", traceback.format_exc())
        code = 1
    finally:
        if comm is not None:
            comm.close()
        for h in log.handlers:
            h.flush()
    # leave without interpreter teardown: vLLM's sleep-mode allocator prints a CUDA error when torn down at exit
    os._exit(code)


def train(cfg, run_dir, rank, world, resume_from, comm, log, stop, CK, MemSampler, RunLogger) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from vllm import LLM, SamplingParams

    from ..rewards.combine import RewardWeights
    from ..rewards.scorer import RewardScorer
    from .data import read_jsonl
    from .moss_policy import (TARGETS, checksum, flat_grad, load_policy, named_trainable, packed_logprobs,
                              set_flat_grad, sync_vllm_weights)

    dev = torch.device("cuda:0")
    r, t, w, v = cfg["rollout"], cfg["train"], cfg["reward"], cfg["vllm"]
    G, B = r["G"], t["clips_per_step"]
    train_clips = read_jsonl(run_dir / "train_clips.jsonl")
    eval_clips = read_jsonl(run_dir / "eval_clips.jsonl")
    system = (run_dir / "system_prompt.txt").read_text(encoding="utf-8")
    steps = plan_steps(len(train_clips), B, t["epochs"], t["max_steps"], cfg["seed"])
    total_steps = len(steps)
    if total_steps == 0:
        raise RuntimeError(f"{len(train_clips)} clips give no step of {B} clips: lower train.clips_per_step")
    mem = MemSampler(int(os.environ.get("RIME_GPU", "0")))
    mem.start()
    rl = RunLogger(run_dir, world) if rank == 0 else None

    # ---- models: vLLM first (it sizes its KV cache from the free memory), then the PyTorch copy
    t0 = time.perf_counter()
    llm = LLM(model=str(ROOT / cfg["model"]), gpu_memory_utilization=v["gpu_memory_utilization"],
              max_model_len=v["max_model_len"], max_num_seqs=v["max_num_seqs"],
              max_num_batched_tokens=v["max_num_batched_tokens"], enable_sleep_mode=True, enable_prefix_caching=True,
              distributed_executor_backend="external_launcher", enable_extensible_kv_cache=False,
              limit_mm_per_prompt={"audio": 1}, seed=cfg["seed"] + rank,
              trust_remote_code=True)          # the checkpoint's 31-line config class
    vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model
    time.sleep(0.6)
    mem.take()
    m_vllm = mem.now                            # settled value (start-up profiling briefly uses the whole GPU)
    torch.manual_seed(cfg["seed"])              # same LoRA initialisation on every GPU (checked below)
    model, core, proc, params = load_policy(str(ROOT / cfg["model"]), dev, t["lora_r"], t["lora_alpha"],
                                            t["lora_dropout"], TARGETS[t["lora_targets"]], t["grad_ckpt"])
    named = named_trainable(model)
    assert [id(p) for _, p in named] == [id(p) for p in params]
    opt = torch.optim.AdamW(params, lr=t["lr"], betas=(t["adam_beta1"], t["adam_beta2"]),
                            weight_decay=t["weight_decay"])
    n_lora = sum(p.numel() for p in params)
    tok = proc._base_tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    time.sleep(0.6)
    log.info("models loaded in %.0f s: vLLM engine %.1f GiB, with the PyTorch copy %.1f GiB; LoRA %.1fM parameters "
             "(r=%d, targets %s, grad_ckpt %s)", time.perf_counter() - t0, m_vllm, mem.now, n_lora / 1e6,
             t["lora_r"], t["lora_targets"], t["grad_ckpt"])

    start_step, state = 0, {"examiner_cost_usd": 0.0, "trained_seconds": 0.0, "best_eval": None}
    weights_current = True                      # vLLM loaded the checkpoint the policy starts from
    if resume_from:
        state.update(CK.load(resume_from, named, opt, dev))
        start_step = int(state["step"])
        llm.sleep(level=2)                      # next wake pushes the resumed weights into vLLM
        weights_current = False
        log.info("resumed from %s: %d of %d steps done", Path(resume_from).name, start_step, total_steps)
    objs, _ = comm.reduce({"checksum": checksum(params), "n": n_lora, "steps": total_steps})
    if len({(round(o["checksum"], 6), o["n"], o["steps"]) for o in objs}) != 1:
        raise RuntimeError(f"the GPUs do not start from the same weights / plan: {objs}")

    ex = make_examiner(cfg, world)
    runner = AsyncRunner()
    by_id = {c["clip_id"]: c for c in train_clips + eval_clips}
    scorer = RewardScorer({k: c["questions"] for k, c in by_id.items()}, {k: c["anchors"] for k, c in by_id.items()},
                          ex, weights=RewardWeights(w["esr"], w["ectr"], w["length"]), tau1=w["tau1"],
                          tau2=w["tau2"], max_caption_words=w["examiner_max_words"])
    ex_prev = {k: 0 for k in COUNTERS}

    def ex_delta() -> dict:
        nonlocal ex_prev
        snap = examiner_snapshot(ex)
        d = {k: snap[k] - ex_prev[k] for k in COUNTERS}
        ex_prev = {k: snap[k] for k in COUNTERS}
        d.update({k: snap.get(k) for k in ("latency_p50_s", "latency_p95_s", "concurrency_now")})
        if hasattr(ex.stats, "take_latencies"):
            ex.stats.take_latencies()
        else:
            ex.stats.latencies.clear()
        return d

    def load_audio(c):
        y, sr = sf.read(str(ROOT / c["wav"]), dtype="float32", always_2d=True)
        return y.mean(axis=1), sr

    def requests(clips, audios):
        return [{"prompt": chatml(system, c["prompt_user"]), "multi_modal_data": {"audio": au}}
                for c, au in zip(clips, audios)]

    phases: dict[str, float] = {}

    @contextmanager
    def ph(name: str):
        t_ = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t_
            phases[name] = phases.get(name, 0.0) + dt
            log.debug("  %-15s %6.1f s   gpu %.1f GiB", name, dt, mem.now)

    def cap_row(clip_id, k, s, n_tok=0, trunc=False) -> dict:
        return {"c": clip_id, "k": k, "r": s.reward, "esr": s.esr, "ectr": s.ectr, "len": s.length, "w": s.words,
                "ok": s.esr_correct, "E": s.esr_abstained, "x": s.esr_wrong + s.esr_invalid, "nq": s.esr_n,
                "found": s.ectr_found, "na": s.ectr_n, "failed": s.failed, "tok": n_tok, "trunc": trunc}

    def sync(first: bool) -> None:
        nonlocal weights_current
        if weights_current:
            return
        info = sync_vllm_weights(llm, vmodel, core, check_coverage=first)
        if first:
            log.info("weight sync: %s", info)
            if info["vllm_params_missing"] or info["vllm_params_loaded"] != info["vllm_params"]:
                raise RuntimeError(f"weight sync left vLLM parameters unloaded: {info}")
        weights_current = True

    def run_eval(step_done: int) -> float | None:
        """Greedy captions for this GPU's share of the held-out clips. vLLM must be awake with current weights."""
        mine = eval_clips[rank::world]
        caps = []
        if mine:
            outs = llm.generate(requests(mine, [load_audio(c) for c in mine]),
                                SamplingParams(temperature=0.0, max_tokens=r["max_new_tokens"],
                                               skip_special_tokens=True), use_tqdm=False)
            texts = [o.outputs[0].text.strip() for o in outs]
            res = runner.submit(scorer.score_async([c["clip_id"] for c in mine], texts)).result()
            caps = [cap_row(c["clip_id"], 0, s, len(o.outputs[0].token_ids), o.outputs[0].finish_reason == "length")
                    for c, s, o in zip(mine, res, outs)]
        objs, _ = comm.reduce({"eval": caps, "ex": ex_delta()})
        allc = [c for o in objs for c in o["eval"]]
        good = [c for c in allc if not c["failed"]]
        if not good:
            return None
        row = {"step": step_done, "clips": len(good), "failed": len(allc) - len(good),
               "reward": round(statistics.fmean(c["r"] for c in good), 4),
               "esr": round(statistics.fmean(c["esr"] for c in good), 4),
               "ectr": round(statistics.fmean(c["ectr"] for c in good), 4),
               "length_r": round(statistics.fmean(c["len"] for c in good), 4),
               "words": round(statistics.fmean(c["w"] for c in good), 1),
               "esr_correct_share": round(sum(c["ok"] for c in good) / max(1, sum(c["nq"] for c in good)), 4),
               "truncated": sum(c["trunc"] for c in good),
               "cost_usd": round(sum(o["ex"]["cost_usd"] for o in objs), 5)}
        state["examiner_cost_usd"] += row["cost_usd"]
        if rank == 0:
            rl.eval(row)
            log.info("EVAL after %d steps: held-out reward %.3f (ESR %.3f, ECTR %.3f, length %.2f, %.0f words) on "
                     "%d clips%s", step_done, row["reward"], row["esr"], row["ectr"], row["length_r"], row["words"],
                     row["clips"], f", {row['failed']} not scored" if row["failed"] else "")
        best = state.get("best_eval")
        if best is None or row["reward"] > best["reward"]:
            state["best_eval"] = {"step": step_done, "reward": row["reward"]}
        return row["reward"]

    ev = cfg["eval"]
    stop_after = int(os.environ.get("RIME_STOP_AFTER_STEP", "0") or 0)     # self-test: behave as if Ctrl-C came
    if start_step >= total_steps:
        log.info("nothing to do: %d of %d steps are already done (raise --steps / --epochs to train further)",
                 start_step, total_steps)
        mem.stop()
        return
    t_run = time.perf_counter()
    log.info("training: steps %d..%d of %d, %d clips per step (%d per GPU) x G=%d, lr %.2g, beta %.3g",
             start_step + 1, total_steps, total_steps, B, B // world, G, t["lr"], t["beta"])
    step = start_step
    for step in range(start_step, total_steps):
        t_step = time.perf_counter()
        phases.clear()
        mem.take()
        mine = share_of_rank([train_clips[i] for i in steps[step]], rank, world)
        lr = lr_at(step, total_steps, t["lr"], t["warmup_ratio"], t["lr_schedule"])
        for gr in opt.param_groups:
            gr["lr"] = lr
        audios = [load_audio(c) for c in mine]
        # 1. wake + weight sync
        with ph("vllm_wake_sync"):
            sync(first=(step == start_step))
        if eval_clips and ((ev["at_start"] and step == 0) or (ev["every"] and step and step % ev["every"] == 0)):
            with ph("eval"):
                run_eval(step)
        # 2. rollouts
        with ph("generate"):
            sp = SamplingParams(n=G, temperature=r["temperature"], top_p=r["top_p"], top_k=r["top_k"],
                                max_tokens=r["max_new_tokens"], skip_special_tokens=True, logprobs=0,
                                seed=(cfg["seed"] * 1_000_003 + step * 1009 + rank) % (2**31))
            outs = llm.generate(requests(mine, audios), sp, use_tqdm=False)
        m_gen = mem.take()
        # 3. vLLM gives the GPU to the trainer
        with ph("vllm_sleep"):
            llm.sleep(level=2)
            weights_current = False
            torch.cuda.empty_cache()
        time.sleep(0.3)
        mem.take()                                 # training peak is measured from here (vLLM asleep)
        m_asleep = mem.now
        comps, texts, vlps, trunc = [], [], [], []
        for o in outs:
            cs, ts, ls, tr = [], [], [], []
            for c in o.outputs:
                ids = list(c.token_ids)
                ls.append([d[tk].logprob for d, tk in zip(c.logprobs, c.token_ids)] if c.logprobs else [])
                cut = c.finish_reason == "length"
                if not cut and (not ids or ids[-1] != im_end):
                    ids.append(im_end)             # finished captions end with <|im_end|>; truncated ones do not
                cs.append(ids); ts.append(c.text.strip()); tr.append(cut)
            comps.append(cs); texts.append(ts); vlps.append(ls); trunc.append(tr)
        # 4. examiner in the background, reference pass meanwhile
        t_score = time.perf_counter()
        fut = runner.submit(scorer.score_async([c["clip_id"] for c in mine for _ in range(G)],
                                               [x for tx in texts for x in tx]))
        encoded = []
        for c, (y, _sr) in zip(mine, audios):
            inp = proc(text=chatml(system, c["prompt_user"]), audios=[y], return_tensors="pt")
            encoded.append((inp["input_ids"][0], inp["audio_data"].to(dev, torch.bfloat16),
                            inp["audio_data_seqlens"].to(dev)))
        ref_lps = [None] * len(mine)
        if t["beta"] > 0:
            with ph("ref_forward"):
                for i, (pids, ad, sl) in enumerate(encoded):
                    with torch.no_grad(), model.disable_adapter():
                        ref_lps[i] = packed_logprobs(core, proc, pids, comps[i], ad, sl, dev,
                                                     head_chunk=t["head_chunk"])[0]
        with ph("score_wait"):
            res = fut.result()
        score_seconds = time.perf_counter() - t_score
        # 5. advantages; a group with any unscored caption is dropped
        caps, keep, adv, n_zero, n_drop = [], [], [], 0, 0
        for i, c in enumerate(mine):
            rs = res[i * G:(i + 1) * G]
            caps += [cap_row(c["clip_id"], k, s, len(comps[i][k]), trunc[i][k]) for k, s in enumerate(rs)]
            if any(s.failed for s in rs):
                n_drop += 1
                adv.append(None)
                continue
            rew = [s.reward for s in rs]
            mu, sd = statistics.fmean(rew), statistics.pstdev(rew)
            zero = sd < 1e-9
            n_zero += zero
            adv.append([(x - mu) / (sd + t["adv_eps"]) if t["scale_rewards"] else (x - mu) for x in rew])
            if not (zero and t["skip_zero_spread"]):
                keep.append(i)
        n_tok = sum(len(c) for i in keep for c in comps[i])
        # 6. policy pass: sum of per-token losses; the division by the global token count happens after the exchange
        kl_sum = pl_sum = sync_abs = sync_ref_abs = 0.0
        sync_n = 0
        opt.zero_grad(set_to_none=True)
        with ph("policy_fwd_bwd"):
            for i in keep:
                pids, ad, sl = encoded[i]
                lp, m, handles = packed_logprobs(core, proc, pids, comps[i], ad, sl, dev, keep_hooks=True,
                                                 head_chunk=t["head_chunk"], head_ckpt=t["head_ckpt"])
                A = torch.tensor(adv[i], device=dev).unsqueeze(1)
                ratio = torch.exp(lp - lp.detach())            # one update per batch: old policy = current policy
                per_tok = -(ratio * A)
                pl_sum += float((per_tok.detach() * m).sum())
                if t["beta"] > 0:
                    d = ref_lps[i] - lp
                    kl = torch.exp(d) - d - 1                  # k3 estimator, as in TRL
                    per_tok = per_tok + t["beta"] * kl
                    kl_sum += float((kl.detach() * m).sum())
                (per_tok * m).sum().backward()
                for h in handles:                              # DeepStack hooks stay until backward is done
                    h.remove()
                # weight-sync check: vLLM's log-probs of the tokens it sampled vs the trainer's, same weights
                lpd = lp.detach()
                for k, vl in enumerate(vlps[i]):
                    n = len(vl)
                    if n:
                        vt = torch.tensor(vl, device=dev)
                        sync_abs += float((lpd[k, :n] - vt).abs().sum())
                        if ref_lps[i] is not None:
                            sync_ref_abs += float((ref_lps[i][k, :n] - vt).abs().sum())
                        sync_n += n
                del lp, per_tok, ratio
                ref_lps[i] = None
        m_train = mem.take()
        # 7. gradients summed over the GPUs
        samples = None
        if cfg["log"]["samples_every"] and (step + 1) % cfg["log"]["samples_every"] == 0:
            samples = []
            for i in keep[:2]:
                rs = res[i * G:(i + 1) * G]
                hi, lo = max(range(G), key=lambda k: rs[k].reward), min(range(G), key=lambda k: rs[k].reward)
                samples.append({"clip_id": mine[i]["clip_id"], "rewards": [round(s.reward, 4) for s in rs],
                                "best": {"k": hi, "reward": rs[hi].reward, "esr": rs[hi].esr, "ectr": rs[hi].ectr,
                                         "words": rs[hi].words, "text": texts[i][hi]},
                                "worst": {"k": lo, "reward": rs[lo].reward, "esr": rs[lo].esr, "ectr": rs[lo].ectr,
                                          "words": rs[lo].words, "text": texts[i][lo]}})
        with ph("grad_exchange"):
            g_local = flat_grad(params).cpu().numpy() if keep else np.zeros(n_lora, dtype=np.float32)
            objs, g_sum = comm.reduce({"n_tok": n_tok, "caps": caps, "zero": n_zero, "dropped": n_drop,
                                       "kl_sum": kl_sum, "pl_sum": pl_sum, "sync_abs": sync_abs,
                                       "sync_ref_abs": sync_ref_abs, "sync_n": sync_n,
                                       "stop": stop["flag"] or (stop_after and step + 1 >= stop_after),
                                       "ex": ex_delta(), "score_seconds": score_seconds, "samples": samples,
                                       "error": getattr(ex, "last_error", "") if n_drop else ""}, g_local)
        tot_tok = sum(o["n_tok"] for o in objs)
        all_caps = [c for o in objs for c in o["caps"]]
        good = [c for c in all_caps if not c["failed"]]
        fail_rate = 1 - len(good) / max(1, len(all_caps))
        stop_now = any(o["stop"] for o in objs)
        # 8. the same update on every GPU
        gnorm = 0.0
        with ph("optimizer"):
            if tot_tok > 0:
                set_flat_grad(params, torch.from_numpy(g_sum).to(dev) / tot_tok)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, t["grad_clip"]))
                opt.step()
            opt.zero_grad(set_to_none=True)
            del g_sum
        done = step + 1
        cs_objs, _ = comm.reduce({"checksum": checksum(params)})
        sums = [o["checksum"] for o in cs_objs]
        if max(sums) - min(sums) > 1e-6 * max(1.0, abs(sums[0])):
            raise RuntimeError(f"step {done}: LoRA weights differ between the GPUs after the update: {sums}")
        sync_n_all = sum(o["sync_n"] for o in objs)
        sync_mean = max((o["sync_abs"] / o["sync_n"] for o in objs if o["sync_n"]), default=0.0)
        last = done == total_steps or stop_now
        state["examiner_cost_usd"] += sum(o["ex"]["cost_usd"] for o in objs)
        if rank == 0 and (last or (cfg["ckpt"]["every"] and done % cfg["ckpt"]["every"] == 0)):
            with ph("checkpoint"):
                best = state.get("best_eval") or {}
                st = dict(state, total_steps=total_steps, seed=cfg["seed"],
                          trained_seconds=state["trained_seconds"] + time.perf_counter() - t_run)
                path = CK.save(run_dir, done, model, named, opt, st, cfg["ckpt"]["keep_last"],
                               keep_steps=(best.get("step"),) if best.get("step") else ())
            log.info("checkpoint written: %s", path.relative_to(run_dir))
        ph_objs, _ = comm.reduce({"phases": dict(phases, grad_exchange=phases.get("grad_exchange", 0.0)),
                                  "mem": {"generate": m_gen, "asleep": round(m_asleep, 2), "train": m_train}})
        if rank == 0:
            names = sorted({k for o in ph_objs for k in o["phases"]})
            ph_max = {k: round(max(o["phases"].get(k, 0.0) for o in ph_objs), 2) for k in names}
            # in the exchange the faster GPU waits for the slower one: transfer = the shortest, the rest is waiting
            xs = [o["phases"].get("grad_exchange", 0.0) for o in ph_objs]
            ph_max["grad_exchange"] = round(min(xs), 2)
            ph_max["wait_other_gpu"] = round(max(xs) - min(xs), 2)
            exs = [o["ex"] for o in objs]
            lat = [e["latency_p50_s"] for e in exs if e.get("latency_p50_s") is not None]
            nq = max(1, sum(c["nq"] for c in good))
            groups = len(all_caps) // G
            row = {
                "step": done, "of": total_steps, "epoch": round(done * B / len(train_clips), 3), "lr": lr,
                "reward": round(statistics.fmean(c["r"] for c in good), 4) if good else None,
                "reward_min": round(min(c["r"] for c in good), 4) if good else None,
                "reward_max": round(max(c["r"] for c in good), 4) if good else None,
                "esr": round(statistics.fmean(c["esr"] for c in good), 4) if good else None,
                "ectr": round(statistics.fmean(c["ectr"] for c in good), 4) if good else None,
                "length_r": round(statistics.fmean(c["len"] for c in good), 4) if good else None,
                "words": round(statistics.fmean(c["w"] for c in good), 1) if good else None,
                "esr_correct_share": round(sum(c["ok"] for c in good) / nq, 4),
                "esr_abstain_share": round(sum(c["E"] for c in good) / nq, 4),
                "esr_wrong_share": round(sum(c["x"] for c in good) / nq, 4),
                "anchors_found": sum(c["found"] for c in good), "anchors": sum(c["na"] for c in good),
                "reward_std_in_group": round(statistics.fmean(
                    statistics.pstdev([c["r"] for c in all_caps[g * G:(g + 1) * G]]) for g in range(groups)
                    if not any(c["failed"] for c in all_caps[g * G:(g + 1) * G])), 4) if good else None,
                "groups": groups, "zero_spread_groups": sum(o["zero"] for o in objs),
                "dropped_groups": sum(o["dropped"] for o in objs), "failed_captions": len(all_caps) - len(good),
                "kl": round(sum(o["kl_sum"] for o in objs) / max(1, tot_tok), 6),
                "policy_loss": round(sum(o["pl_sum"] for o in objs) / max(1, tot_tok), 6),
                "grad_norm": round(gnorm, 5),
                "completion_tokens": sum(c["tok"] for c in all_caps), "trained_tokens": tot_tok,
                "max_completion": max(c["tok"] for c in all_caps), "truncated": sum(c["trunc"] for c in all_caps),
                "sync_lp_abs_vs_policy": round(sync_mean, 5),
                "sync_lp_abs_vs_reference": round(sum(o["sync_ref_abs"] for o in objs) / max(1, sync_n_all), 5),
                "weights_checksum_spread": max(sums) - min(sums),
                "tokens_per_gpu": [o["n_tok"] for o in objs],
                "phases": ph_max, "phases_per_gpu": [{k: round(x, 2) for k, x in o["phases"].items()} for o in ph_objs],
                "mem_gib": [o["mem"] for o in ph_objs],
                "examiner": {
                    **{k: sum(e[k] for e in exs) for k in COUNTERS if k != "cost_usd"},
                    "cost_usd_step": round(sum(e["cost_usd"] for e in exs), 6),
                    "cost_usd_total": round(state["examiner_cost_usd"], 5),
                    "cached_share": round(sum(e["cached_tokens"] for e in exs)
                                          / max(1, sum(e["prompt_tokens"] for e in exs)), 3),
                    "latency_p50_s": round(statistics.fmean(lat), 2) if lat else None,
                    "latency_p95_s": max((e["latency_p95_s"] for e in exs if e.get("latency_p95_s")), default=None),
                    "concurrency_now": sum(e.get("concurrency_now") or 0 for e in exs),
                    "score_seconds": round(max(o["score_seconds"] for o in objs), 2)},
                "seconds": round(time.perf_counter() - t_step, 2)}
            rl.step(row)
            el = time.perf_counter() - t_run
            eta_s = el / (done - start_step) * (total_steps - done)
            e = row["examiner"]
            log.info(
                "step %d/%d  R %s (ESR %s ECTR %s len %s, %s words)  std %s  zero %d drop %d  kl %.5f  |g| %.3f  "
                "lr %.2g | %.0f s: gen %.0f ref %.0f fwd/bwd %.0f score-wait %.0f xchg %.1f gpu-wait %.1f | mem %s GiB | examiner "
                "%d calls %d retries %d 429 %d failed, cache %.0f%%, $%.4f (total $%.3f) | sync %.4f | ETA %dh%02dm",
                done, total_steps, row["reward"], row["esr"], row["ectr"], row["length_r"], row["words"],
                row["reward_std_in_group"], row["zero_spread_groups"], row["dropped_groups"], row["kl"], gnorm, lr,
                row["seconds"], ph_max.get("generate", 0), ph_max.get("ref_forward", 0),
                ph_max.get("policy_fwd_bwd", 0), ph_max.get("score_wait", 0), ph_max.get("grad_exchange", 0),
                ph_max.get("wait_other_gpu", 0),
                "/".join(f"{m['generate']:.0f}>{m['train']:.0f}" for m in row["mem_gib"]),
                e["calls"], e["retries"], e["rate_limited"], e["failures"], 100 * e["cached_share"],
                e["cost_usd_step"], e["cost_usd_total"], row["sync_lp_abs_vs_policy"], int(eta_s // 3600),
                int(eta_s % 3600 // 60))
            smp = [s for o in objs for s in (o["samples"] or [])]
            if smp:
                rl.samples(done, smp)
            if last or (cfg["log"]["plots_every"] and done % cfg["log"]["plots_every"] == 0):
                rl.plot()
        # decisions every process takes identically
        if sync_n_all and sync_mean > t["sync_check_max_abs"]:
            msg = (f"step {done}: vLLM's log-probs differ from the trainer's by {sync_mean:.4f} per token "
                   f"(limit {t['sync_check_max_abs']}): the weight sync looks broken")
            if t["sync_check_action"] == "stop":
                raise RuntimeError(msg)
            log.warning(msg)
        if fail_rate > cfg["examiner"]["max_fail_rate"]:
            errs = sorted({o["error"] for o in objs if o["error"]})
            raise RuntimeError(f"step {done}: the examiner could not score {100 * fail_rate:.1f}% of the captions "
                               f"(limit {100 * cfg['examiner']['max_fail_rate']:.0f}%); last error: {errs}. A "
                               f"checkpoint {'was' if last else 'was not'} written for this step; resume with "
                               f"./train --resume {run_dir.name}")
        if stop_now:
            log.info("stopped after step %d on request; continue with ./train --resume %s", done, run_dir.name)
            break
    done = step + 1
    if done == total_steps and eval_clips and ev["every"]:
        with ph("eval"):
            sync(first=False)
            run_eval(done)
    if rank == 0:
        if done == total_steps:
            model.save_pretrained(run_dir / "adapter_final")
            json.dump({"steps": done, "state": state, "seconds": round(time.perf_counter() - t_run, 1)},
                      open(run_dir / "finished.json", "w"), indent=1)
        rl.plot()
        rl.close()
        log.info("done: %d of %d steps, %.2f h in this session, examiner cost $%.3f -> %s", done, total_steps,
                 (time.perf_counter() - t_run) / 3600, state["examiner_cost_usd"], run_dir.relative_to(ROOT))
    mem.stop()
    runner.submit(ex.close()).result(timeout=30)


if __name__ == "__main__":
    main()
