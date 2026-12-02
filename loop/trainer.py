"""One trainer process of the alternating captioner <-> generator RL loop (one per GPU; started by loop/launch.py).

Data parallel, no model swapping: every GPU holds the whole system and works on its share of each step.
  captioner   in-process vLLM engine (rollouts, judge and held-out captions; sleep level 2 when idle) + the PyTorch
              policy (models/moss_r1_grpo200 with a fresh LoRA; adapter switched off = C0 = the KL reference)
  generator   map-v2 + GROW-RL LoRA + frozen anchor (loop/generator.py); on the CPU while vLLM is awake
  CPU pool    DSP stage, measurement, IndicConformer CER (loop/audio_worker.py)     GPU: ECAPA (loop/speaker.py)
  API         claims converter (loop/converter_client.py)

Steps follow run.pattern (default P1, P2, P1, P2, ...):
  P1 captioner trains, generator frozen: G captions per clip -> claim score + audio round trip + length -> GRPO
  P2 generator trains, captioner frozen: G rollouts per GT description -> DSP stage, measurement, CER, voices ->
     the captioner judges every rollout -> converter -> rewards -> GROW-RL update

As in rime_grpo: atomic checkpoints + resume, graceful stop on Ctrl-C, held-out evaluation with best exports,
guards (conversion failures, API budget, weight-sync check, identical weights on all GPUs, disk space), JSONL /
TensorBoard / dashboard / samples. Everything that decides control flow is computed from exchanged data, so all
processes take the same decisions. Data order, learning rates and seeds are functions of the step counters.

    python loop/trainer.py --run-dir loop/runs/<run> --rank R --world N [--resume-from DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
import traceback
from collections import deque
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOOP = ROOT / "loop"
for _p in (str(ROOT / "rime_grpo"), str(LOOP)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def share_of_rank(ids: list[str], recs: dict, rank: int, world: int) -> list[str]:
    """Longest first, dealt in snake order (0 1 1 0 0 1 ...): equal counts and nearly equal total audio per GPU."""
    order = sorted(ids, key=lambda c: (-recs[c]["duration_s"], c))
    return [c for i, c in enumerate(order)
            if (i % world if (i // world) % 2 == 0 else world - 1 - i % world) == rank]


def schedule_scale(done_in_phase: int, warmup: int, progress: float, schedule: str, min_ratio: float) -> float:
    warm = min(1.0, (done_in_phase + 1) / max(1, warmup))
    if schedule == "constant":
        return warm
    return warm * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, progress)))))


def stream_captions(llm, reqs: list, params):
    """The loop LLM.generate() runs, yielding (request index, text) as soon as each caption finishes. vLLM's outputs
    carry the offline API's running request counter as their id, in the order the requests were added."""
    first = next(llm.request_counter) + 1
    llm.enqueue(reqs, params, use_tqdm=False)
    seen: set[int] = set()
    while llm.llm_engine.has_unfinished_requests():
        for out in llm.llm_engine.step():
            if out.finished:
                j = int(out.request_id) - first
                if not 0 <= j < len(reqs) or j in seen:
                    raise RuntimeError(f"unexpected vLLM request id {out.request_id} (first {first}, {len(reqs)} requests)")
                seen.add(j)
                yield j, out.outputs[0].text.strip()
    if len(seen) != len(reqs):
        raise RuntimeError(f"vLLM returned {len(seen)} of {len(reqs)} captions")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--resume-from", default="")
    a = ap.parse_args()
    run_dir, rank, world = Path(a.run_dir), a.rank, a.world
    cpus = os.environ.get("LOOP_CPUS", "")
    if cpus:
        os.sched_setaffinity(0, {c for part in cpus.split(",") for c in
                                 range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})
    os.environ.update({"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": str(int(os.environ.get("LOOP_PORT_BASE", "29700")) + rank),
                       "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.append(str(LOOP / ".deps"))
    import config as C
    from logging_utils import setup_logging
    from rime_grpo.train.comm import Comm
    cfg = C.load_resolved(run_dir / "config.resolved.yaml")
    log = setup_logging(run_dir, rank, cfg["log"]["verbose"])
    import logging
    for noisy in ("vllm", "httpx", "openai", "transformers", "speechbrain", "numba", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    stop = {"flag": False}

    def on_signal(signum, _f):
        if not stop["flag"]:
            log.warning("signal %s: finishing the current step, then checkpoint and stop", signum)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    comm, code = None, 0
    try:
        comm = Comm(rank, world, os.environ["LOOP_SOCK"], bytes.fromhex(os.environ["LOOP_COMM_KEY"]))
        train(cfg, run_dir, rank, world, a.resume_from, comm, log, stop)
    except BaseException:  # noqa: BLE001
        log.error("trainer process failed:\n%s", traceback.format_exc())
        code = 1
    finally:
        if comm is not None:
            comm.close()
        for h in log.handlers:
            h.flush()
    os._exit(code)          # vLLM's sleep-mode allocator complains when torn down at interpreter exit


def train(cfg, run_dir, rank, world, resume_from, comm, log, stop) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from vllm import LLM, SamplingParams

    import audio_worker as AW
    import ckpt as CK
    import scoreboard as SB
    import gt_measure as GT
    import rewards as RW
    from batching import Batches
    from converter_client import Converter
    from dataset import load_records
    from generator import Generator
    from logging_utils import MemSampler, RunLogger, read_jsonl
    from rime_grpo.data import prompts as PR
    from rime_grpo.train.moss_policy import (TARGETS, checksum, flat_grad, load_policy, named_trainable,
                                             packed_logprobs, set_flat_grad, sync_vllm_weights)
    from rubric_scorer import RubricScorer
    from speaker import Speaker

    dev = torch.device("cuda:0")
    C, Gn, V, R = cfg["captioner"], cfg["generator"], cfg["vllm"], cfg["run"]
    mem = MemSampler(int(os.environ.get("LOOP_GPU", "0")))
    mem.start()
    stop_after = int(os.environ.get("LOOP_STOP_AFTER_STEP", "0") or 0)

    # ---- data
    recs = {r["clip_id"]: r for r in load_records(cfg["data"]["subset"])}
    ids = sorted(recs, key=lambda c: seed_of(cfg["seed"], "order", c))
    if cfg["data"]["limit"]:
        ids = ids[: cfg["data"]["limit"]]
    held = sorted(load_records(cfg["data"]["eval_subset"]), key=lambda r: seed_of(cfg["seed"], "eval", r["clip_id"]))
    held = {r["clip_id"]: r for r in held[: cfg["eval"]["clips"]]}
    clash = set(ids) & set(held)
    if clash:
        raise RuntimeError(f"{len(clash)} held-out clips are also training clips (data.subset vs data.eval_subset)")
    by_id = {**held, **{c: recs[c] for c in ids}}
    batches = Batches(ids, C["clips_per_step"], cfg["seed"], cfg["data"]["swap_each_pass"])   # A, B, A, B, ...
    gt_meas = GT.load(by_id)
    missing = [c for c in by_id if c not in gt_meas]
    if missing:
        raise RuntimeError(f"{len(missing)} clips have no cached measurement: run loop/gt_measure.py")
    rl = RunLogger(run_dir, world, cfg["log"]["tensorboard"]) if rank == 0 else None

    # ---- models: vLLM first (it sizes its KV cache from the free memory), asleep before anything else loads
    t0 = time.perf_counter()
    llm = LLM(model=str(ROOT / C["model"]), gpu_memory_utilization=V["gpu_memory_utilization"],
              max_model_len=V["max_model_len"], max_num_seqs=V["max_num_seqs"],
              max_num_batched_tokens=V["max_num_batched_tokens"], enable_sleep_mode=True, enable_prefix_caching=True,
              distributed_executor_backend="external_launcher", enable_extensible_kv_cache=False,
              limit_mm_per_prompt={"audio": 1}, seed=cfg["seed"] + rank, trust_remote_code=True)
    vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm.sleep(level=2)
    torch.manual_seed(cfg["seed"])
    model, core, proc, params = load_policy(str(ROOT / C["model"]), dev, C["lora_r"], C["lora_alpha"], 0.0,
                                            TARGETS[C["lora_targets"]], C["grad_ckpt"])
    named = named_trainable(model)
    assert [id(p) for _, p in named] == [id(p) for p in params]
    opt = torch.optim.AdamW(params, lr=C["lr"], betas=(C["adam_beta1"], C["adam_beta2"]), weight_decay=C["weight_decay"])
    n_lora = sum(p.numel() for p in params)
    tok = proc._base_tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    gen = Generator(dev, ckpt=ROOT / Gn["ckpt"], nfe=Gn["nfe"], w=Gn["w"], uncond_map=Gn["uncond_map"],
                    rescale=Gn["rescale"], lora_r=Gn["lora_r"], lora_alpha=Gn["lora_alpha"], lr_lora=Gn["lr_lora"],
                    lr_new=Gn["lr_new"], compile_render=Gn["compile"], tf32=Gn["precision"] == "tf32")
    spk = Speaker(dev)

    # ---- state / resume
    state = {"step": 0, "p1_done": 0, "p2_done": 0, "converter_usd": 0.0, "trained_seconds": 0.0, "best": {},
             "kl_beta": C["beta"], "beta_floor": C["beta"], "lr_mult": 1.0, "rollbacks": 0, "rollback_at": None,
             "cap_frozen": False}
    scorer = RubricScorer(list(by_id))
    cap_reward = RW.CaptionerReward(scorer, C["w_claim"], C["w_audio"], C["w_length"])
    gen_reward = RW.GeneratorReward(cap_reward.reliability, div_gate=Gn["div_gate"], dead_db=Gn["dead_db"],
                                    dead_pen=Gn["dead_penalty"], cer_margin=Gn["cer_margin"], w_dsp=Gn["w_dsp"],
                                    w_cap=Gn["w_cap"], w_div=Gn["w_div"])
    gen_reward.weighting, gen_reward.tau = Gn["weighting"], Gn["tau"]
    gen_reward.div_relative, gen_reward.z_floor = Gn["div_relative"], Gn["z_floor"]
    if resume_from:
        state.update(CK.load(resume_from, named, opt, gen, dev))
        cap_reward.reliability.load_state(state.pop("reliability", {}))
        want = state.pop("checksums", None)
        have = [checksum(params), gen.checksum()]
        if want and any(abs(a - b) > 1e-6 * max(1.0, abs(a)) for a, b in zip(want, have)):
            raise RuntimeError(f"resume did not restore the saved weights: checksums {have} vs saved {want}")
        log.info("restored weights of both models verified against the checkpoint")
        state["best"] = SB.best_from_disk(run_dir, state["best"])      # best/ may be newer than the checkpoint
        log.info("resumed from %s: step %d (%d captioner, %d generator), %.2f h trained, $%.2f spent",
                 Path(resume_from).name, state["step"], state["p1_done"], state["p2_done"],
                 state["trained_seconds"] / 3600, state["converter_usd"])
    # healthy captioner snapshots (identical on every GPU): the starting or restored weights, then every healthy step
    def snapshot() -> dict:
        return {n: p.detach().cpu().clone() for n, p in named}
    safe: deque = deque(maxlen=max(1, C["rollback_keep"]))
    saved_safe = Path(resume_from) / "captioner_safe.pt" if resume_from else None
    safe.append(torch.load(saved_safe, map_location="cpu") if saved_safe and saved_safe.is_file() else snapshot())

    def roll_back() -> dict:
        """Restore the oldest healthy snapshot, forget the optimizer's momentum, make later updates gentler."""
        with torch.no_grad():
            for n, p in named:
                p.copy_(safe[0][n].to(device=p.device, dtype=p.dtype))
        keep_one = safe[0]
        safe.clear()
        safe.append(keep_one)
        opt.state.clear()
        state["rollbacks"] += 1
        state["rollback_at"] = state["p1_done"]
        state["lr_mult"] *= C["rollback_lr_mult"]
        state["beta_floor"] = min(C["kl_beta_max"], state["beta_floor"] * C["rollback_beta_mult"])
        state["kl_beta"] = max(state["kl_beta"], state["beta_floor"])
        state["cap_frozen"] = state["rollbacks"] > C["rollback_max"]
        return {"number": state["rollbacks"], "frozen": state["cap_frozen"], "lr_mult": state["lr_mult"],
                "beta": round(state["kl_beta"], 4), "checksum": checksum(params)}

    conv = Converter(profile=ROOT / cfg["converter"]["profile"],
                     max_concurrent=cfg["converter"]["max_concurrent_per_gpu"])
    pool = AW.make_pool(cfg["hw"]["cpu_workers_per_gpu"])
    system = PR.system_prompt()
    torch.cuda.synchronize()
    objs, _ = comm.reduce({"cap": checksum(params), "gen": gen.checksum()})
    if len({(round(o["cap"], 6), round(o["gen"], 6)) for o in objs}) != 1:
        raise RuntimeError(f"the GPUs do not start from the same weights: {objs}")
    log.info("models loaded in %.0f s; captioner LoRA %.1fM, generator trainable %.1fM; GPU %.1f GiB",
             time.perf_counter() - t0, n_lora / 1e6, sum(p.numel() for p in gen.params) / 1e6, mem.now)
    log.info("converter %s; %d training clips, %d held out; pattern %s; max %s steps / %s h",
             conv.version, len(ids), len(held), " ".join(R["pattern"]), R["max_steps"] or "-", R["max_hours"] or "-")
    log.info("batches: %d of %d clips (%d clips used), A and B alternate; one pass = %d steps of A+B%s",
             batches.count, batches.size, batches.used, batches.count // 2,
             "; roles swap on every second pass" if batches.swap else "")

    # ---- helpers
    phases: dict[str, float] = {}
    memp: dict[str, float] = {}

    @contextmanager
    def ph(name: str):
        mem.take()
        t = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            phases[name] = phases.get(name, 0.0) + time.perf_counter() - t
            memp[name] = max(memp.get(name, 0.0), mem.take())

    def wake() -> None:
        gen.to("cpu")
        torch.cuda.empty_cache()
        sync_vllm_weights(llm, vmodel, core)

    def sleep_vllm() -> None:
        llm.sleep(level=2)           # level 2 discards its weights: every wake pushes the current policy
        torch.cuda.empty_cache()
        gen.to(dev)

    def audio16(cid: str):
        y, sr = sf.read(str(ROOT / by_id[cid]["wav"]), dtype="float32", always_2d=True)
        return y.mean(axis=1), sr

    def request(cid: str, audio, user: str | None = None) -> dict:
        return {"prompt": PR.chatml(system, user or by_id[cid]["prompt_user"]), "multi_modal_data": {"audio": audio}}

    def greedy_params():
        return SamplingParams(temperature=0.0, max_tokens=C["max_new_tokens"], skip_special_tokens=True)

    def hours_used(extra: float = 0.0) -> float:
        return (state["trained_seconds"] + extra) / 3600

    def progress() -> float:
        p = []
        if R["max_steps"]:
            p.append(state["step"] / R["max_steps"])
        if R["max_hours"]:
            p.append(hours_used() / max(0.1, R["max_hours"] - R["stop_margin_min"] / 60))
        return min(1.0, max(p)) if p else 0.0

    # ======================= PHASE 1: the captioner trains, the generator is frozen ===================================
    def step_captioner(step: int) -> tuple[dict, list]:
        G, k = C["G"], state["p1_done"]
        batch_ids, pass_no, batch_no = batches.get(step - 1)
        mine = share_of_rank(batch_ids, by_id, rank, world)
        audios = [audio16(c) for c in mine]
        with ph("vllm_wake_sync"):
            wake()
        with ph("generate"):
            sp = SamplingParams(n=G, temperature=C["temperature"], top_p=C["top_p"], top_k=C["top_k"],
                                max_tokens=C["max_new_tokens"], skip_special_tokens=True, logprobs=0,
                                seed=seed_of(cfg["seed"], step, rank) % (2**31))
            outs = llm.generate([request(c, a) for c, a in zip(mine, audios)], sp, use_tqdm=False)
        with ph("vllm_sleep"):
            sleep_vllm()
        comps, texts, vlps, trunc = [], [], [], []
        for o in outs:
            cs, ts, ls, tr = [], [], [], []
            for c_ in o.outputs:
                tk = list(c_.token_ids)
                ls.append([d[t].logprob for d, t in zip(c_.logprobs, c_.token_ids)] if c_.logprobs else [])
                cut = c_.finish_reason == "length"
                if not cut and (not tk or tk[-1] != im_end):
                    tk.append(im_end)
                cs.append(tk)
                ts.append(c_.text.strip())
                tr.append(cut)
            comps.append(cs)
            texts.append(ts)
            vlps.append(ls)
            trunc.append(tr)
        # converter (API) in the background | generator renders every caption | DSP + measurement on the CPU meanwhile
        conv_fut = conv.submit([(f"{c}|{g}", texts[i][g]) for i, c in enumerate(mine) for g in range(G)])
        jobs = [{"text": by_id[c]["transcript"], "description": " ".join(texts[i][g].split()[:300]),
                 "lang": by_id[c]["language"], "seed": seed_of(cfg["seed"], "rt", c, state["p1_done"])}
                for i, c in enumerate(mine) for g in range(G)]
        cids = [c for c in mine for _ in range(G)]
        aud_futs: list = [None] * len(jobs)

        def to_cpu(j: int, wav) -> None:
            aud_futs[j] = pool.submit(AW.rendered, wav, 24000, jobs[j]["description"], jobs[j]["text"],
                                      by_id[cids[j]]["language"], jobs[j]["seed"], Gn["dsp_stage"])
        if C["w_audio"] > 0:
            with ph("render_roundtrip"):
                gen.render(jobs, max_batch=Gn["max_batch"], on_ready=to_cpu, nfe=Gn["roundtrip_nfe"])
        encoded = []
        for c, (y, _sr) in zip(mine, audios):
            inp = proc(text=PR.chatml(system, by_id[c]["prompt_user"]), audios=[y], return_tensors="pt")
            encoded.append((inp["input_ids"][0], inp["audio_data"].to(dev, torch.bfloat16),
                            inp["audio_data_seqlens"].to(dev)))
        ref_lps = [None] * len(mine)
        if C["beta"] > 0:
            with ph("ref_forward"):
                for i, (pids, ad, sl) in enumerate(encoded):
                    with torch.no_grad(), model.disable_adapter():
                        ref_lps[i] = packed_logprobs(core, proc, pids, comps[i], ad, sl, dev,
                                                     head_chunk=C["head_chunk"])[0]
        with ph("wait_converter_cpu"):
            conv_res = conv_fut.result()
            aud = [f.result() if f is not None else None for f in aud_futs]
        caps, adv, keep = [], [], []
        # advantage scale: a floor from the running mean of the within-group std (0 = off), so that low-signal groups
        # are not stretched to unit variance (derivation: PLAN M1/M2)
        adv_floor = max(C["adv_std_floor"], state.get("sigma_ref") or 0.0) if C["adv_sigma_ref"] else C["adv_std_floor"]
        # KL strength in reward units: beta = beta_raw / sigma_ref (>= the adaptive controller's value)
        beta_eff = state["kl_beta"]
        if C["beta_raw"] > 0:
            beta_eff = max(beta_eff, C["beta_raw"] / max(adv_floor, 1e-3))
        for i, c in enumerate(mine):
            rs = []
            for g in range(G):
                cr, a_ = conv_res[f"{c}|{g}"], aud[i * G + g]
                r = cap_reward(c, cr["claims"] if cr["ok"] else None, len(texts[i][g].split()),
                               a_["measure"] if a_ else None, gt_meas[c], by_id[c]["language"])
                r.update({"clip": c, "k": g, "trunc": trunc[i][g], "tok": len(comps[i][g])})
                rs.append(r)
            caps += rs
            if any(r.get("failed") for r in rs):
                adv.append(None)
                continue
            A, spread = RW.group_advantages([r["reward"] for r in rs], std_floor=adv_floor, clip=C["adv_clip"])
            adv.append(A)
            if spread or not C["skip_zero_spread"]:
                keep.append(i)
        n_tok = sum(len(cc) for i in keep for cc in comps[i])
        kl_sum, sync_abs, sync_n = 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        with ph("policy_fwd_bwd"):
            for i in keep:
                pids, ad, sl = encoded[i]
                lp, m, handles = packed_logprobs(core, proc, pids, comps[i], ad, sl, dev, keep_hooks=True,
                                                 head_chunk=C["head_chunk"], head_ckpt=True)
                A = torch.tensor(adv[i], device=dev).unsqueeze(1)
                per_tok = -(torch.exp(lp - lp.detach()) * A)
                if C["beta"] > 0:
                    d = ref_lps[i] - lp
                    kl = torch.exp(d) - d - 1
                    per_tok = per_tok + beta_eff * kl
                    kl_sum += float((kl.detach() * m).sum())
                (per_tok * m).sum().backward()
                for h in handles:
                    h.remove()
                lpd = lp.detach()                        # vLLM sampled these tokens with the same weights
                for g, vl in enumerate(vlps[i]):
                    if vl:
                        sync_abs += float((lpd[g, :len(vl)] - torch.tensor(vl, device=dev)).abs().sum())
                        sync_n += len(vl)
                del lp, per_tok
                ref_lps[i] = None
        with ph("grad_exchange"):
            g_local = flat_grad(params).cpu().numpy() if keep else np.zeros(n_lora, np.float32)
            smp = _p1_samples(mine, texts, caps) if rank == 0 else []
            objs, g_sum = comm.reduce({"n_tok": n_tok, "caps": [{x: v for x, v in r.items() if x != "audio_per_type"}
                                                                 for r in caps],
                                       "kl": kl_sum, "sync_abs": sync_abs, "sync_n": sync_n, "kept": len(keep),
                                       "conv": conv.take_stats(), "samples": smp}, g_local)
        tot_tok = sum(o["n_tok"] for o in objs)
        lr = C["lr"] * state["lr_mult"] * schedule_scale(k, C["warmup_steps"], progress(), C["lr_schedule"],
                                                         C["min_lr_ratio"])
        if state["rollback_at"] is not None:                         # warm up again after a rollback (fresh AdamW)
            lr *= min(1.0, (k - state["rollback_at"]) / max(1, C["warmup_steps"]))
        # drift: judged on the captions of the weights as they are now, identically on every GPU
        kl_now = sum(o["kl"] for o in objs) / max(1, tot_tok)
        seen = [c for o in objs for c in o["caps"]]
        cut_share = sum(c["trunc"] for c in seen) / max(1, len(seen))
        why = []
        if C["max_kl_per_tok"] and kl_now > C["max_kl_per_tok"]:
            why.append(f"KL to the starting model {kl_now:.4f} > {C['max_kl_per_tok']}")
        if C["max_truncated_share"] and cut_share > C["max_truncated_share"]:
            why.append(f"{100 * cut_share:.0f}% of the captions hit the length limit (> {100 * C['max_truncated_share']:.0f}%)")
        beta_used, rolled = beta_eff, None
        upd_rms, upd_scale = 0.0, 1.0
        with ph("optimizer"):
            gn = 0.0
            for gr in opt.param_groups:
                gr["lr"] = lr
            if why and C["rollback_max"]:
                rolled = dict(roll_back(), why="; ".join(why))       # the update from this drifted batch is dropped
            elif not why:
                if kl_now <= C["rollback_healthy_kl"]:
                    safe.append(snapshot())                          # the weights that wrote these captions
                if C["kl_target"] > 0:
                    if kl_now > C["kl_target"]:
                        state["kl_beta"] = min(C["kl_beta_max"], state["kl_beta"] * C["kl_beta_step"])
                    elif kl_now < C["kl_target"] / 2:
                        state["kl_beta"] = max(state["beta_floor"], state["kl_beta"] / C["kl_beta_step"])
            if tot_tok > 0 and not why:
                set_flat_grad(params, torch.from_numpy(g_sum).to(dev) / tot_tok)
                gn = float(torch.nn.utils.clip_grad_norm_(params, C["grad_clip"]))
                before = [p.detach().clone() for p in params] if C["update_rms_max"] > 0 else None
                opt.step()
                if before is not None:                   # trust region on the Adam step: RMS(update) <= update_rms_max * lr
                    with torch.no_grad():
                        sq = sum(float(((p - b) ** 2).sum()) for p, b in zip(params, before))
                        rms = (sq / max(1, sum(p.numel() for p in params))) ** 0.5
                        lim = C["update_rms_max"] * lr
                        upd_rms, upd_scale = rms, (lim / rms if rms > lim else 1.0)
                        if upd_scale < 1.0:
                            for p, b in zip(params, before):
                                p.copy_(b + (p - b) * upd_scale)
                    del before
            opt.zero_grad(set_to_none=True)
        cs = [o["checksum"] for o in comm.reduce({"checksum": checksum(params)})[0]]
        if max(cs) - min(cs) > 1e-6 * max(1.0, abs(cs[0])):
            raise RuntimeError(f"step {step}: captioner LoRA weights differ between the GPUs: {cs}")
        state["p1_done"] += 1
        allc = [c for o in objs for c in o["caps"]]
        _sd = [float(np.std([x["reward"] for x in allc[j:j + G]])) for j in range(0, len(allc) - G + 1, G)
               if not any(x.get("failed") for x in allc[j:j + G])]
        if _sd:                                                # identical on every GPU (same allc)
            m_ = float(np.mean(_sd))
            state["sigma_ref"] = m_ if not state.get("sigma_ref") else 0.9 * state["sigma_ref"] + 0.1 * m_
        for c in allc:                                   # every GPU's results: the same reliability table everywhere
            cap_reward.reliability.add(c.get("per_type"))
        ok = [c for c in allc if not c.get("failed")]

        def mean(x):
            v = [c[x] for c in ok if c.get(x) is not None]
            return round(float(np.mean(v)), 4) if v else None
        sync = max((o["sync_abs"] / o["sync_n"] for o in objs if o["sync_n"]), default=0.0)
        row = {"pass": pass_no, "batch": batch_no, "clip_ids": sorted(batch_ids),
               "clips": len(allc) // G, "captions": len(allc), "failed_conversions": len(allc) - len(ok),
               "fail_rate": (len(allc) - len(ok)) / max(1, len(allc)), "groups_kept": sum(o["kept"] for o in objs),
               "reward": mean("reward"), "claim": mean("claim"),
               "claim_score_x10": round(10 * mean("claim_score"), 3) if ok else None, "audio": mean("audio"),
               "length": mean("length"), "words": mean("words"), "n_claims": mean("n_claims"),
               "truncated": sum(c["trunc"] for c in allc), "tokens": tot_tok, "lr": lr, "grad_norm": gn,
               "kl_per_tok": round(sum(o["kl"] for o in objs) / max(1, tot_tok), 6), "sync_lp_abs": round(sync, 5),
               "kl_beta": round(beta_used, 4), "sigma_ref": round(state.get("sigma_ref") or 0.0, 4),
               "adv_floor": round(adv_floor, 4), "update_rms": round(upd_rms, 8), "update_scale": round(upd_scale, 4),
               "rollbacks": state["rollbacks"], "rollback": rolled, "drift": why,
               "converter": _merge_conv([o["conv"] for o in objs]), "reliability": cap_reward.reliability.table()}
        return row, objs[0]["samples"]

    # ======================= PHASE 2: the generator trains, the captioner is frozen ===================================
    def step_generator(step: int) -> tuple[dict, list]:
        G, k = Gn["G"], state["p2_done"]
        batch_ids, pass_no, batch_no = batches.get(step - 1)
        mine = share_of_rank(batch_ids, by_id, rank, world)
        cids = [c for c in mine for _ in range(G)]
        jobs = [{"text": by_id[c]["transcript"], "description": by_id[c]["gt_description"], "lang": by_id[c]["language"],
                 "seed": seed_of(cfg["seed"], "p2", k, c, g)} for c in mine for g in range(G)]
        gfut: list = [None] * len(jobs)

        def to_cpu(j: int, wav) -> None:
            gfut[j] = pool.submit(AW.generated, wav, 24000, jobs[j]["description"], jobs[j]["text"],
                                  by_id[cids[j]]["language"], jobs[j]["seed"], Gn["dsp_stage"])
        with ph("rollouts"):
            roll = gen.render(jobs, max_batch=Gn["max_batch"], keep_mels=True, on_ready=to_cpu)
        with ph("wait_cpu_stage"):
            gres = [f.result() for f in gfut]
        with ph("speaker_embed"):
            for r in gres:
                r["emb"] = spk.embed(r["y16"])
        with ph("vllm_wake_sync"):
            wake()
        jtexts: list = [""] * len(jobs)
        conv_futs = []
        with ph("judge_captions"):
            reqs = [request(cids[j], (gres[j]["y16"], 16000),
                            PR.user_prompt(cids[j], by_id[cids[j]]["language"], gres[j]["measure"]))
                    for j in range(len(jobs))]
            # the loop LLM.generate() runs, with each finished caption sent to the converter at once
            for j, text in stream_captions(llm, reqs, greedy_params()):
                jtexts[j] = text
                conv_futs.append(conv.submit([(str(j), text)], groups=Gn["judge_groups"]))
        with ph("vllm_sleep"):
            sleep_vllm()
        with ph("wait_converter"):
            conv_res: dict = {}
            for f in conv_futs:
                conv_res.update(f.result())
        ss_all, groups, infos, failed = [], [], [], 0
        for gi, c in enumerate(mine):
            ss = []
            for g in range(G):
                i = gi * G + g
                cr = conv_res[str(i)]
                failed += int(not cr["ok"])
                ss.append(gen_reward.sample(c, by_id[c]["gt_claims"], by_id[c]["language"], gres[i],
                                            cr["claims"] if cr["ok"] else None))
            w, kept, info = gen_reward.group(ss)
            infos.append(info)
            ss_all += [{x: v for x, v in s.items() if x not in ("emb", "dsp_per_type", "cap_per_type")} for s in ss]
            if kept:
                groups.append({"plan": roll[gi * G]["plan"], "mels": [roll[gi * G + g]["mel"] for g in range(G)], "w": w})
        smp = []
        if rank == 0:
            smp = [{"clip_id": c, "description": by_id[c]["gt_description"], "judge_caption": jtexts[gi * G],
                    "rewards": [{x: (None if v is None else round(float(v), 4)) for x, v in s.items()
                                 if x in ("dsp", "cap", "cer")} for s in ss_all[gi * G:(gi + 1) * G]]}
                   for gi, c in enumerate(mine[:2])]
        scale = schedule_scale(k, Gn["warmup_steps"], progress(), C["lr_schedule"], C["min_lr_ratio"])
        # the rollouts and their rewards are the expensive part; the flow-matching regression on them is cheap and exact
        # to repeat with fresh noise, so each batch gives `epochs` optimizer steps (PLAN phase 2)
        E, gn, parts = Gn["epochs"], 0.0, {}
        for e in range(E):
            with ph("grow_fwd_bwd"):
                gen.opt.zero_grad(set_to_none=True)
                torch.manual_seed(seed_of(cfg["seed"], "grow", k, rank, e))        # flow noise and times of this epoch
                parts = gen.grow_backward(groups, beta=Gn["beta"], anchor_uncond=True, crn=Gn["crn"]) if groups else {}
            with ph("grad_exchange"):
                g_local = gen.flat_grad() if groups else np.zeros(sum(p.numel() for p in gen.params), np.float32)
                payload = {"kept": len(groups), "parts": parts}
                if e == E - 1:
                    payload.update({"ss": ss_all, "info": infos, "failed": failed, "conv": conv.take_stats(), "samples": smp})
                objs, g_sum = comm.reduce(payload, g_local)
            kept_tot = sum(o["kept"] for o in objs)
            with ph("optimizer"):
                gn = gen.step(g_sum / max(1, sum(1 for o in objs if o["kept"])) if kept_tot else None, lr_scale=scale,
                              max_grad_norm=Gn["max_grad_norm"])
        cs = [o["checksum"] for o in comm.reduce({"checksum": gen.checksum()})[0]]
        if max(cs) - min(cs) > 1e-6 * max(1.0, abs(cs[0])):
            raise RuntimeError(f"step {step}: generator weights differ between the GPUs: {cs}")
        state["p2_done"] += 1
        alls = [s for o in objs for s in o["ss"]]
        infos = [i for o in objs for i in o["info"]]

        def mean(x):
            v = [s[x] for s in alls if s.get(x) is not None]
            return round(float(np.mean(v)), 4) if v else None
        row = {"pass": pass_no, "batch": batch_no, "clip_ids": sorted(batch_ids),
               "descriptions": len(alls) // G, "rollouts": len(alls), "groups_kept": kept_tot,
               "fail_rate": sum(o["failed"] for o in objs) / max(1, len(alls)), "rel_dsp": mean("dsp"),
               "rel_cap": mean("cap"), "cer": mean("cer"), "broken": int(sum(bool(s["broken"]) for s in alls)),
               "div": round(float(np.mean([i["div"] for i in infos])), 4),
               "voice_cos": round(float(np.mean([i["cos"] for i in infos])), 4), "grad_norm": gn, "lr_scale": round(scale, 4),
               "loss": {x: round(float(np.mean([o["parts"].get(x, 0.0) for o in objs])), 5)
                        for x in ("flow_w", "anchor_c", "anchor_u")},
               "converter": _merge_conv([o["conv"] for o in objs])}
        return row, objs[0]["samples"]

    # ======================= held-out evaluation =====================================================================
    def evaluate(step: int, repeat: bool = False) -> dict | None:
        t = time.perf_counter()
        conv.take_stats()
        mine = share_of_rank(list(held), by_id, rank, world)
        wake()
        outs = llm.generate([request(c, audio16(c)) for c in mine], greedy_params(), use_tqdm=False)
        sleep_vllm()
        texts = [o.outputs[0].text.strip() for o in outs]
        res = conv.convert(list(zip(mine, texts)))
        cap = []
        for c, x in zip(mine, texts):
            if res[c]["ok"]:
                r = scorer.score(c, res[c]["claims"])
                cap.append({"clip": c, "score": r["score"], "per_type": r["per_type"], "words": len(x.split()),
                            "claims": len(res[c]["claims"]), "caption": x})
        # generator: one rendering of every held-out GT description (fixed seeds) + 4 voices for the first 4 clips
        jobs = [{"text": by_id[c]["transcript"], "description": by_id[c]["gt_description"], "lang": by_id[c]["language"],
                 "seed": seed_of("heldout", c, s)} for i, c in enumerate(mine) for s in range(4 if i < 4 else 1)]
        cids = [c for i, c in enumerate(mine) for _ in range(4 if i < 4 else 1)]
        futs: list = [None] * len(jobs)

        def to_cpu(j: int, wav) -> None:
            futs[j] = pool.submit(AW.generated, wav, 24000, jobs[j]["description"], jobs[j]["text"],
                                  by_id[cids[j]]["language"], jobs[j]["seed"], Gn["dsp_stage"])
        gen.render(jobs, max_batch=Gn["max_batch"], on_ready=to_cpu)
        gens, voices = [], {}
        for j, f in enumerate(futs):
            r = f.result()
            r["emb"] = spk.embed(r["y16"])
            voices.setdefault(cids[j], []).append(r["emb"] / max(1e-8, float(np.linalg.norm(r["emb"]))))
            s = gen_reward.sample(cids[j], by_id[cids[j]]["gt_claims"], by_id[cids[j]]["language"], r, None)
            gens.append({"clip": cids[j], "seed": jobs[j]["seed"], "dsp": s["dsp"], "per_type": s["dsp_per_type"],
                         "cer": r["cer"], "broken": r["broken"]})
        cos = []
        for v in voices.values():
            if len(v) > 1:
                m = np.stack(v) @ np.stack(v).T
                cos.append(float(m[~np.eye(len(v), dtype=bool)].mean()))
        objs, _ = comm.reduce({"cap": cap, "gen": gens, "cos": cos, "usd": conv.take_stats()["cost_usd"]})
        state["converter_usd"] += sum(o["usd"] for o in objs)
        cap = [x for o in objs for x in o["cap"]]
        gens = [x for o in objs for x in o["gen"]]
        cos = [x for o in objs for x in o["cos"]]
        if not cap or not gens:
            return None

        def mean(xs):
            v = [x for x in xs if x is not None]
            return round(float(np.mean(v)), 4) if v else None

        def per_clip(rows, key):
            acc: dict = {}
            for x in rows:
                if x[key] is not None:
                    acc.setdefault(x["clip"], []).append(x[key])
            return {c: float(np.mean(v)) for c, v in acc.items()}
        row = {"step": step, "clips": len(cap), "cap_score_x10": round(10 * mean([x["score"] for x in cap]), 4),
               "cap_words": mean([x["words"] for x in cap]), "cap_claims": mean([x["claims"] for x in cap]),
               "gen_rel_dsp": mean([x["dsp"] for x in gens]), "gen_cer": mean([x["cer"] for x in gens]),
               "gen_broken": int(sum(x["broken"] for x in gens)), "gen_voice_cos": mean(cos) if cos else None,
               "cap_types_x10": SB.mean_by_type([x["per_type"] for x in cap], 10.0),
               "gen_types": SB.mean_by_type([x["per_type"] for x in gens])}
        # change since the first evaluation (before training) and since the previous one, clip by clip
        now = {"step": step, "cap": per_clip(cap, "score"), "gen": per_clip(gens, "dsp"), "cer": per_clip(gens, "cer")}
        if repeat:                      # same weights as the first evaluation: measures the noise, changes nothing else
            base = state["eval_base"]
            noise = {"captioner": SB.noise_floor(now["cap"], base["cap"], 10.0),
                     "generator": SB.noise_floor(now["gen"], base["gen"]),
                     "cer": SB.noise_floor(now["cer"], base["cer"]), "cap_score_x10": row["cap_score_x10"],
                     "gen_rel_dsp": row["gen_rel_dsp"], "seconds": round(time.perf_counter() - t, 1)}
            state["noise"] = noise
            if rank == 0:
                (run_dir / "noise_floor.json").write_text(json.dumps(noise, indent=1))
                log.info("NOISE FLOOR (second evaluation, no training): captioner %.3f/10, differs %+.3f from the first, "
                         "band +-%.3f | generator %.3f, differs %+.4f, band +-%.4f | %.0f s", row["cap_score_x10"],
                         noise["captioner"]["diff"], noise["captioner"]["band"], row["gen_rel_dsp"],
                         noise["generator"]["diff"], noise["generator"]["band"], noise["seconds"])
            return row
        row["noise"] = state.get("noise")
        base = state.setdefault("eval_base", now)
        prev = state.get("eval_prev") or base
        for name, key, scale in (("cap", "cap", 10.0), ("gen", "gen", 1.0), ("gen_cer", "cer", 1.0)):
            row[f"{name}_change_start"] = SB.paired_change(now[key], base[key], scale)
            row[f"{name}_change_prev"] = SB.paired_change(now[key], prev[key], scale)
        row["baseline_step"] = base["step"]
        state["eval_prev"] = now
        # best versions, decided identically on every GPU; rank 0 exports them
        best = state["best"]
        start_cer = best.setdefault("first_gen_cer", row["gen_cer"])
        row["best_captioner"] = SB.is_new_best(best, "captioner", row["cap_score_x10"])
        row["best_generator"] = SB.is_new_best(best, "generator", row["gen_rel_dsp"], row["gen_cer"], start_cer)
        if row["best_captioner"]:
            best["captioner"] = {"step": step, "score": row["cap_score_x10"]}
            if rank == 0:
                model.save_pretrained(str(run_dir / "best" / "captioner_lora"))
                SB.write_info(run_dir, "captioner", {
                    "step": step, "step_AB": step / 2, "score": row["cap_score_x10"], "metric": "rubric score /10",
                    "change_from_start": row["cap_change_start"], "types_x10": row["cap_types_x10"],
                    "held_out_clips": row["clips"], "base_model": C["model"], "weights": "best/captioner_lora"})
        if row["best_generator"]:
            best["generator"] = {"step": step, "score": row["gen_rel_dsp"]}
            if rank == 0:
                gen.save(run_dir / "best" / "generator", {"step": step, "eval": {k: v for k, v in row.items()}})
                SB.write_info(run_dir, "generator", {
                    "step": step, "step_AB": step / 2, "score": row["gen_rel_dsp"], "metric": "DSP relevance",
                    "change_from_start": row["gen_change_start"], "cer": row["gen_cer"], "start_cer": start_cer,
                    "types": row["gen_types"], "weights": "best/generator"})
        row["seconds"] = round(time.perf_counter() - t, 1)
        state["eval_seconds"] = row["seconds"]
        if rank == 0:
            (run_dir / "eval").mkdir(exist_ok=True)
            with open(run_dir / "eval" / f"step_{step:06d}.jsonl", "w", encoding="utf-8") as fh:
                byclip = {x["clip"]: x for x in cap}
                for c in sorted(now["gen"]):
                    x = byclip.get(c, {})
                    fh.write(json.dumps({"clip_id": c, "caption": x.get("caption"), "captioner_score": x.get("score"),
                                         "generator_dsp": now["gen"][c], "generator_cer": now["cer"].get(c)},
                                        ensure_ascii=False) + "\n")
            rl.eval(row)
            SB.write_csv(run_dir, read_jsonl(run_dir / "eval_log.jsonl"))
            ch = lambda d: (f"{d['delta']:+.3f} since start [{d['lo']:+.3f}, {d['hi']:+.3f}]")  # noqa: E731
            log.info("EVAL after %d steps: captioner %.3f/10, %s%s | generator DSP relevance %.3f, %s, CER %.3f%s | "
                     "%d broken, voice cos %s | %.0f s", step, row["cap_score_x10"], ch(row["cap_change_start"]),
                     " (new best)" if row["best_captioner"] else "", row["gen_rel_dsp"], ch(row["gen_change_start"]),
                     row["gen_cer"], " (new best)" if row["best_generator"] else "", row["gen_broken"],
                     row["gen_voice_cos"], row["seconds"])
        return row

    def checkpoint() -> None:
        if rank != 0:
            return
        st = dict(state, reliability=cap_reward.reliability.state(), checksums=[checksum(params), gen.checksum()])
        path = CK.save(run_dir, state["step"], model, named, opt, gen, st, cfg["ckpt"]["keep_last"], cap_safe=safe[0])
        log.info("checkpoint written: %s", path.relative_to(run_dir))

    def out_of_budget(step_s: dict) -> str:
        """Why the run is complete, or "". Runs end only after a full pattern (captioner AND generator step)."""
        if state["step"] % len(R["pattern"]):
            return ""
        if R["max_steps"] and state["step"] >= R["max_steps"]:
            return "max_steps"
        longest = max(step_s.values(), default=0.0)
        full = sum(step_s.get(p, longest) for p in R["pattern"])          # the time the next full pattern needs
        if R["max_hours"] and state["trained_seconds"] + full + R["stop_margin_min"] * 60 > R["max_hours"] * 3600:
            return "max_hours"
        if cfg["converter"]["max_usd"] and state["converter_usd"] >= cfg["converter"]["max_usd"]:
            return "max_usd"
        return ""

    # ======================= the loop ===============================================================================
    t_session = time.perf_counter()
    base_seconds = state["trained_seconds"]
    step_s: dict[str, float] = {}

    def clock() -> None:
        """Wall-clock trained so far, identical on all GPUs (rank 0's), counting every session of the run."""
        objs_, _ = comm.reduce({"t": time.perf_counter() - t_session})
        state["trained_seconds"] = base_seconds + objs_[0]["t"]

    def progress_file(status: str) -> None:
        """progress.json (rank 0): where the run is, how long it still needs, the latest scores."""
        if rank != 0:
            return
        every, total = cfg["eval"]["every"], R["max_steps"]
        longest = max(step_s.values(), default=210.0)
        left_h = None
        if total:
            rest = sum(step_s.get(R["pattern"][i % len(R["pattern"])], longest) for i in range(state["step"], total))
            evals = (total - 1) // every - state["step"] // every + 1 if every and state["step"] < total else 0
            left_h = (rest + evals * state.get("eval_seconds", 128.0)) / 3600 if step_s else None
        if left_h is not None and R["max_hours"]:
            left_h = min(left_h, max(0.0, R["max_hours"] - hours_used()))
        ev = read_jsonl(run_dir / "eval_log.jsonl")
        info = {"status": status, "step": state["step"], "of": total or None, "step_AB": state["step"] // 2,
                "of_AB": total // 2 if total else None, "hours": round(hours_used(), 3),
                "hours_left": None if left_h is None else round(left_h, 2),
                "finish_at": None if left_h is None else time.strftime("%a %H:%M", time.localtime(time.time() + left_h * 3600)),
                "converter_usd": round(state["converter_usd"], 3), "rollbacks": state["rollbacks"],
                "captioner_frozen": state["cap_frozen"], "updated": time.strftime("%a %H:%M:%S"),
                "captioner": ev[-1]["cap_score_x10"] if ev else None, "generator": ev[-1]["gen_rel_dsp"] if ev else None,
                "best": {k: v for k, v in state["best"].items() if k != "first_gen_cer"}}
        tmp = run_dir / "progress.tmp"
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(run_dir / "progress.json")

    if cfg["eval"]["at_start"] and cfg["eval"]["every"] and state["step"] == 0:
        progress_file("evaluating the starting models")
        evaluate(0)
        clock()
        if state.get("eval_base"):
            evaluate(0, repeat=True)
            clock()
    progress_file("training")
    reason = out_of_budget(step_s)
    while not reason:
        step = state["step"] + 1
        phase = R["pattern"][state["step"] % len(R["pattern"])]
        if phase == "P1" and state["cap_frozen"]:
            state["step"] = step
            step_s["P1"] = 0.0
            continue
        phases.clear()
        memp.clear()
        conv.take_stats()
        t_step = time.perf_counter()
        row, samples = (step_captioner if phase == "P1" else step_generator)(step)
        state["step"] = step
        state["converter_usd"] += row["converter"]["cost_usd"]
        dur = time.perf_counter() - t_step
        ph_objs, _ = comm.reduce({"phases": phases, "mem": memp, "dur": dur, "stop": stop["flag"]})
        clock()
        step_s[phase] = max(o["dur"] for o in ph_objs)
        names = sorted({n for o in ph_objs for n in o["phases"]})
        row = {"step": step, "phase": phase, **row,
               "seconds": {**{n: round(max(o["phases"].get(n, 0.0) for o in ph_objs), 1) for n in names},
                           "step_total": round(step_s[phase], 1)},
               "gpu_gib": {n: max(o["mem"].get(n, 0.0) for o in ph_objs) for n in sorted({n for o in ph_objs for n in o["mem"]})},
               "seconds_per_gpu": [{n: round(v, 1) for n, v in o["phases"].items()} for o in ph_objs],
               "converter_usd_total": round(state["converter_usd"], 4), "hours": round(hours_used(), 3)}
        fail_rate = row.pop("fail_rate")
        interrupted = any(o["stop"] for o in ph_objs)                            # Ctrl-C / SIGTERM
        stop_now = interrupted or bool(stop_after and step >= stop_after)
        reason = out_of_budget(step_s)
        count = state["p1_done"] if phase == "P1" else state["p2_done"]
        if rank == 0:
            rl.step(row)
            _log_step(log, row, cfg, step_s)
            if samples and cfg["log"]["samples_every"] and count % cfg["log"]["samples_every"] == 0:
                rl.samples(step, samples)
        rolled = row.get("rollback")
        if rolled:
            log.warning("step %d: the captioner was drifting (%s). ROLLBACK %d: restored a healthy captioner "
                        "(checksum %.4f), dropped this update; %s", step, rolled["why"], rolled["number"],
                        rolled["checksum"], "the captioner is now FROZEN and only the generator trains" if rolled["frozen"]
                        else f"going on with lr x{rolled['lr_mult']:g}, KL strength {rolled['beta']:g}")
        elif phase == "P1":
            if row["drift"]:                                         # rollbacks switched off (rollback_max 0)
                raise RuntimeError(f"step {step}: the captioner is drifting ({'; '.join(row['drift'])}). Stopped without "
                                   "writing a checkpoint: earlier checkpoints and best/ are intact")
            if row["sync_lp_abs"] > C["sync_check_max_abs"]:
                msg = (f"step {step}: vLLM's log-probs differ from the trainer's by {row['sync_lp_abs']:.4f} per token "
                       f"(limit {C['sync_check_max_abs']}): the weight sync looks broken")
                if C["sync_check_action"] == "stop":
                    raise RuntimeError(msg)
                log.warning(msg)
        if fail_rate > cfg["converter"]["max_fail_rate"]:
            checkpoint()
            raise RuntimeError(f"step {step}: {100 * fail_rate:.1f}% of the conversions failed (limit "
                               f"{100 * cfg['converter']['max_fail_rate']:.0f}%): check the API key / credit, then resume")
        ev = cfg["eval"]["every"]
        if ev and (step % ev == 0 or reason) and not interrupted:
            evaluate(step)
            clock()
        if stop_now or reason or (cfg["ckpt"]["every"] and step % cfg["ckpt"]["every"] == 0):
            checkpoint()
        progress_file("training")
        if rank == 0 and (stop_now or reason or (cfg["log"]["plots_every"] and step % cfg["log"]["plots_every"] == 0)):
            rl.plot()
        if stop_now and not reason:
            if rank == 0:
                log.info("stopped after step %d on request; continue with loop/train --resume %s", step, run_dir.name)
            break
    comm.reduce({"done": True})
    if rank == 0:
        if reason:
            model.save_pretrained(str(run_dir / "final" / "captioner_lora"))
            gen.save(run_dir / "final" / "generator", {"step": state["step"], "reason": reason, "best": state["best"]})
            json.dump({"reason": reason, "state": state}, open(run_dir / "finished.json", "w"), indent=1)
            log.info("finished (%s): %d steps (%d captioner, %d generator), %.2f h, converter $%.2f; best %s -> %s",
                     reason, state["step"], state["p1_done"], state["p2_done"], hours_used(), state["converter_usd"],
                     {k: v for k, v in state["best"].items() if k != "first_gen_cer"}, run_dir / "final")
        rl.plot()
        rl.close()
    progress_file("finished" if reason else "stopped")
    pool.shutdown(cancel_futures=True)
    mem.stop()


def _log_step(log, row: dict, cfg: dict, step_s: dict) -> None:
    sec = row["seconds"]
    pattern = cfg["run"]["pattern"]
    per_step = sum(step_s.get(p, max(step_s.values())) for p in pattern) / len(pattern)
    left = []
    if cfg["run"]["max_hours"]:
        left.append(cfg["run"]["max_hours"] - row["hours"])
    if cfg["run"]["max_steps"]:
        left.append((cfg["run"]["max_steps"] - row["step"]) * per_step / 3600)
    eta = max(0.0, min(left)) if left else 0.0
    mem = max((v for v in row["gpu_gib"].values()), default=0.0)
    cv = row["converter"]
    if row["phase"] == "P1":
        head = (f"R {row['reward']} (claim {row['claim_score_x10']}/10, audio {row['audio']}, len {row['length']}, "
                f"{row['words']:.0f} words, {row['n_claims']:.0f} claims) kept {row['groups_kept']}/{row['clips']} "
                f"kl {row['kl_per_tok']:.5f} beta {row['kl_beta']:g} rollbacks {row['rollbacks']} |g| {row['grad_norm']:.3f} lr {row['lr']:.2g} sync {row['sync_lp_abs']:.4f}")
        parts = ("generate", "render_roundtrip", "ref_forward", "wait_converter_cpu", "policy_fwd_bwd", "grad_exchange")
    else:
        head = (f"dsp {row['rel_dsp']} cap {row['rel_cap']} div {row['div']} cer {row['cer']} broken {row['broken']} "
                f"kept {row['groups_kept']}/{row['descriptions']} |g| {row['grad_norm']:.3f} lr x{row['lr_scale']}")
        parts = ("rollouts", "wait_cpu_stage", "judge_captions", "wait_converter", "grow_fwd_bwd", "grad_exchange")
    log.info("step %d/%s %s  pass %d batch %d  %s | %.0f s: %s | mem %.1f GiB | converter %d calls %d retries %d 429 %d failed, cache %.0f%%, "
             "$%.4f (total $%.2f) | %.2f h, ~%.1f h left", row["step"], cfg["run"]["max_steps"] or "-", row["phase"],
             row["pass"], row["batch"], head,
             sec["step_total"],
             " ".join(f"{p.split('_')[0]} {sec.get(p, 0):.0f}" for p in parts), mem, cv["calls"], cv["retries"],
             cv["rate_limited"], cv["failed_items"], 100 * (cv["cache_share"] or 0), cv["cost_usd"],
             row["converter_usd_total"], row["hours"], eta)


def _merge_conv(stats: list[dict]) -> dict:
    out = {k: round(sum(s.get(k, 0) or 0 for s in stats), 6) for k in ("calls", "retries", "rate_limited",
                                                                       "failed_items", "cost_usd", "prompt_tokens",
                                                                       "cached_tokens", "completion_tokens")}
    p50 = [s["latency_p50"] for s in stats if s.get("latency_p50") is not None]
    p95 = [s["latency_p95"] for s in stats if s.get("latency_p95") is not None]
    out["latency_p50"] = round(max(p50), 2) if p50 else None
    out["latency_p95"] = round(max(p95), 2) if p95 else None
    out["cache_share"] = round(out["cached_tokens"] / out["prompt_tokens"], 3) if out["prompt_tokens"] else None
    return out


def _p1_samples(mine: list, texts: list, caps: list) -> list:
    rows = []
    for i, c in enumerate(mine[:2]):
        rs = [r for r in caps if r["clip"] == c and r.get("reward") is not None]
        if not rs:
            continue
        best, worst = max(rs, key=lambda r: r["reward"]), min(rs, key=lambda r: r["reward"])
        keys = ("reward", "claim", "audio", "length", "words")
        rows.append({"clip_id": c, "rewards": [round(r["reward"], 4) for r in rs],
                     "best": {**{k: best.get(k) for k in keys}, "text": texts[i][best["k"]]},
                     "worst": {**{k: worst.get(k) for k in keys}, "text": texts[i][worst["k"]]}})
    return rows


if __name__ == "__main__":
    main()
