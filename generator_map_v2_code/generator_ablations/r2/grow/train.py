"""Test A1: GROW-RL on the map model (F5 env, one GPU). GROW = arXiv 2608.03215 (Yang et al.): group-relative,
advantage-weighted flow matching; no SDE, no log-probabilities.

One update:
  1. P training descriptions (train split of generator_f5's cache, up to max_s long; rising / wide-range clips
     oversampled by r2.audit_maps), G rollouts each with the shipped sampler (the checkpoint's guidance settings,
     nfe steps), one batch per description (same length).
  2. The reward worker (MAIN venv, r2.grow.reward_worker) measures every rollout with the scorer's own code.
  3. Per group, each stream standardised (z) and summed with its weight:
        dsp    share of the measured pitch / timing / morphology / loudness checks met
        pitch  soft pitch closeness (band scoring; a range below 60 % of the target scores 0)
        div    voice spread: gate_i x (1 - max_j gate_j x cos(e_i, e_j)), gate = soft step at dsp >= div_gate
     CER gate: a broken rollout, or one whose CER exceeds the real-speech CER of its language + margin, takes the
     group minimum on every stream (never rewarded, CER itself never maximised). Dead pauses (median pause level
     below dead_db) cost a fixed penalty. Groups with no spread at all are dropped (counted).
  4. Loss (GROW Eq. 11, mean over samples): w_k x |v_theta(x_t, t | text, description, map) - (x1 - x0)|^2
     + beta x |v_theta - v_ref|^2 on the conditional velocity, and (anchor_uncond) beta x the same anchor on the
     unconditional branch the sampler uses (the guidance must not drift either). x1 = the rollout's own mel.
Trainable: LoRA (r) on the DiT's attention + feed-forward linears, the cross-attention + null token, the map layers.
The core weights stay frozen (the naturalness fence). Stop rules (online, from the rollouts themselves): CER, broken
share, dead-pause share and within-group voice similarity against the first `warm` updates.
Checkpoints: LoRA merged -> checkpoints/<name>/s<u>/{ema.pt, raw.pt, meta.json}, loadable by f5ctrl.model.load_trained
and the f5-ctrl adapter unchanged. Resumable (restarts from the last checkpoint; the anchor stays the initial model).
    generator_benchmark/envs/f5/bin/python -m r2.grow.train --config configs/grow_a1.json [--smoke]"""
import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np          # noqa: E402
import soundfile as sf      # noqa: E402
import torch                # noqa: E402

from .. import paths        # noqa: E402

paths.setup_f5()
from f5desc import f5base                        # noqa: E402
from f5desc import sampler as S                  # noqa: E402
from f5desc.desc_encoder import DescEncoder      # noqa: E402
from f5ctrl import maps                          # noqa: E402
from f5ctrl import sampler as CS                 # noqa: E402
from f5ctrl.model import load_trained            # noqa: E402

from . import lora                               # noqa: E402


def seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def z(v):
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-6 else np.zeros_like(v)


def group_weights(ss: list[dict], W: dict, div_gate: float, dead_db: float, dead_pen: float):
    """-> (weights (G,), kept, info) for one group of reward-worker samples."""
    G = len(ss)
    dsp = np.array([s["dsp"] if s["dsp"] is not None else np.nan for s in ss])
    dsp = np.where(np.isnan(dsp), np.nanmean(dsp) if np.isfinite(dsp).any() else 0.0, dsp)
    pit = np.array([s["pitch"] if s["pitch"] is not None else np.nan for s in ss])
    pit = np.where(np.isnan(pit), np.nanmean(pit) if np.isfinite(pit).any() else 0.0, pit)
    e = np.array([s["emb"] for s in ss], dtype=np.float64)
    e /= np.linalg.norm(e, axis=1, keepdims=True).clip(1e-8)
    cos = e @ e.T
    gate = 1 / (1 + np.exp(-(dsp - div_gate) / 0.03))
    div = np.zeros(G)
    for i in range(G):
        others = [gate[j] * cos[i, j] for j in range(G) if j != i]
        div[i] = gate[i] * (1 - max(others)) if others else 0.0
    bad = np.array([bool(s["broken"]) or (s["cer"] is not None and s["cer"] > s["cer_cap"]) for s in ss])
    streams = {"dsp": dsp, "pitch": pit, "div": div}
    if bad.any() and not bad.all():
        for k, v in streams.items():
            streams[k] = np.where(bad, v[~bad].min(), v)
    w = sum(float(W.get(k, 0.0)) * z(v) for k, v in streams.items())
    dead = np.array([s["pause_db"] is not None and s["pause_db"] < dead_db for s in ss])
    w = w - dead_pen * dead
    kept = bool(np.abs(w).max() > 1e-6)
    off = ~np.eye(G, dtype=bool)
    return w, kept, {"dsp": float(dsp.mean()), "pitch": float(pit.mean()), "div": float(div.mean()),
                     "cos": float(cos[off].mean()), "bad": int(bad.sum()), "dead": int(dead.sum())}


def save_ckpt(model, d: Path, meta: dict):
    d.mkdir(parents=True, exist_ok=True)
    st = {"ctrl": {"inp": {k: v.detach().cpu() for k, v in model.inp.state_dict().items()},
                   "film": {k: v.detach().cpu() for k, v in model.film.state_dict().items()}},
          "desc_model": lora.merged_state(model.m)}
    for kind in ("ema", "raw"):
        torch.save(st, d / f"{kind}.pt")
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")


def start_worker(jobs: Path, workers: int, log: Path):
    import sys
    sys.path.insert(0, str(paths.BENCH))
    from bench.evaluate import eval_env
    env = eval_env()
    env["PYTHONPATH"] = str(paths.ROOT)
    fh = open(log, "a")
    return subprocess.Popen([str(paths.MAIN_PY), "-m", "r2.grow.reward_worker", "--jobs", str(jobs), "--workers",
                             str(workers)], cwd=str(paths.ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)


def wait_result(jobs: Path, u: int, proc, timeout: float = 1800):
    f = jobs / f"res_{u}.json"
    t0 = time.time()
    while not f.exists():
        if proc.poll() is not None:
            raise SystemExit(f"the reward worker exited ({proc.returncode}); see its log")
        if time.time() - t0 > timeout:
            raise SystemExit(f"no reward result for update {u} after {timeout} s")
        time.sleep(0.2)
    return json.loads(f.read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="3 updates x 2 descriptions x 4 rollouts, every check")
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    Gc, Sm, St = cfg["grow"], cfg["sample"], cfg["stop"]
    name = cfg["name"] + ("_smoke" if a.smoke else "")
    if a.smoke:
        Gc = {**Gc, "updates": 3, "prompts_per_update": 2, "G": 4, "save_every": 2}
    dev = "cuda"
    run = paths.RUNS / name
    ck = paths.CKPT / name
    jobs = run / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    (jobs / "STOP").unlink(missing_ok=True)
    log_f = run / "grow.jsonl"
    init = paths.REPO / cfg["init_ckpt"]

    # ---- models: the policy (resumed from its last checkpoint if any) and the frozen anchor (always the initial model)
    done = sorted((int(p.name[1:]), p) for p in ck.glob("s*") if (p / "meta.json").exists()) if ck.exists() else []
    start_u = done[-1][0] if done else 0
    model, meta = load_trained(done[-1][1] if done else init, dev)
    ref, _ = load_trained(init, dev)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    src_meta = json.loads((init / "meta.json").read_text())
    for p in model.parameters():
        p.requires_grad_(False)
    lp = lora.apply(model.m.dit, int(Gc["lora_r"]), float(Gc["lora_alpha"]))
    new = []
    if Gc.get("train_xattn", True):
        new += list(model.m.xattn.parameters()) + [model.m.null]
    if Gc.get("train_map", True):
        new += list(model.inp.parameters()) + list(model.film.parameters())
    for p in lp + new:
        p.requires_grad_(True)
    model.m.checkpointing = True
    opt = torch.optim.AdamW([{"params": lp, "lr": float(Gc["lr_lora"])}, {"params": new, "lr": float(Gc["lr_new"])}],
                            betas=(0.9, 0.99), weight_decay=0.0)
    n_tr = sum(p.numel() for p in lp + new)
    print(f"[grow] {name}: from {'s%d' % start_u if done else init}; trainable {n_tr / 1e6:.1f}M (LoRA "
          f"{sum(p.numel() for p in lp) / 1e6:.1f}M); anchor = {init}", flush=True)

    enc = DescEncoder(dev)
    vmap, _ = f5base.vocab()
    voc = f5base.load_vocos(dev)
    ver = int(src_meta.get("map_version", 1))
    mopts = src_meta.get("map_opts")
    rows = [json.loads(l) for l in open(paths.F5 / "data" / cfg["f5_run"] / "rows.jsonl", encoding="utf-8")]
    tr_all = [r for r in rows if r["split"] == "train"]
    tr = [r for r in tr_all if float(r["seconds"]) <= float(Gc["max_s"])]
    ov = json.loads((paths.REPO / Gc["oversample"]).read_text()) if Gc.get("oversample") and (paths.REPO / Gc["oversample"]).exists() else {}
    wts = [float(ov.get(r["id"], 1)) for r in tr]
    print(f"[grow] prompt pool {len(tr)} of {len(tr_all)} train clips (<= {Gc['max_s']} s; {len(tr_all) - len(tr)} longer "
          f"left out); {sum(1 for x in wts if x > 1)} oversampled x{max(wts) if wts else 1}", flush=True)

    worker = start_worker(jobs, int(Gc.get("cpu_workers", 96)), run / "reward_worker.log")
    G, P = int(Gc["G"]), int(Gc["prompts_per_update"])
    beta = float(Gc["beta"])
    W = Gc["weights"]
    hist = []
    stop_reason = None
    try:
        for u in range(start_u, int(Gc["updates"])):
            t0 = time.time()
            rng = random.Random(seed_of(Gc.get("seed", 0), u))
            pick = rng.choices(range(len(tr)), weights=wts, k=P)
            # ---- 1. rollouts
            model.eval()
            batch, samples = [], []
            ud = jobs / f"u{u}"
            ud.mkdir(exist_ok=True)
            for gi, ri in enumerate(pick):
                r = tr[ri]
                ch = f5base.prep_text(r["text"], r["lang"])
                d = max(int(r["frames"]), len(ch) + 1)
                m = maps.from_description(r["description"], d, ver, mopts)
                states, mask = enc.encode([r["description"]])
                ctrl = torch.from_numpy(m)[None].expand(G, -1, -1)
                seeds = [seed_of(u, gi, g) for g in range(G)]
                mels, x0 = CS.sample(model, [ch] * G, vmap, [d] * G, states.expand(G, -1, -1).float(), mask.expand(G, -1),
                                     ctrl, seeds, nfe=int(Sm["nfe"]), w=float(Sm["w"]), uncond_map=bool(Sm["uncond_map"]),
                                     rescale=float(Sm["rescale"]), return_x0=True)
                wavs = S.finish(voc, mels, {})
                for g, wv in enumerate(wavs):
                    p = ud / f"{gi}_{g}.wav"
                    sf.write(str(p), wv, f5base.SR)
                    samples.append({"key": f"{gi}_{g}", "wav": str(p), "clip_id": r["id"], "group": gi,
                                    "language": {"hi": "hindi", "ta": "tamil"}.get(r["lang"], r["lang"])})
                batch.append({"ch": ch, "d": d, "states": states, "mask": mask, "ctrl": torch.from_numpy(m),
                              "x1": torch.stack([mm.float() for mm in mels])})
            t_roll = time.time() - t0
            tmp = jobs / f"job_{u}.json.tmp"
            tmp.write_text(json.dumps({"samples": samples}))
            tmp.replace(jobs / f"job_{u}.json")
            res = wait_result(jobs, u, worker)
            t_rew = time.time() - t0 - t_roll
            # ---- 2. weights
            by = {}
            for s in res["samples"]:
                by.setdefault(s["group"], []).append(s)
            info, ws = [], {}
            for gi in range(P):
                ss = sorted(by[gi], key=lambda s: int(s["key"].split("_")[1]))
                w, kept, inf = group_weights(ss, W, float(Gc["div_gate"]), float(Gc["dead_db"]), float(Gc["dead_penalty"]))
                info.append(inf)
                if kept:
                    ws[gi] = w
            # ---- 3. update
            wf = min(1.0, (u + 1) / float(Gc.get("warmup", 1)))          # linear warm-up of the learning rates
            for g, lr in zip(opt.param_groups, (float(Gc["lr_lora"]), float(Gc["lr_new"]))):
                g["lr"] = lr * wf
            model.train()                                   # activation checkpointing needs train mode,
            for mod in model.modules():                     # but no dropout: policy and anchor compare cleanly
                if isinstance(mod, torch.nn.Dropout):
                    mod.eval()
            opt.zero_grad(set_to_none=True)
            parts = {"flow_w": 0.0, "anchor_c": 0.0, "anchor_u": 0.0}
            for gi, w in ws.items():
                b = batch[gi]
                x1 = b["x1"].to(dev)
                text = S.text_ids([b["ch"]] * G, vmap, dev)
                ds, dm = b["states"].expand(G, -1, -1).float(), b["mask"].expand(G, -1)
                C = b["ctrl"][None].expand(G, -1, -1).to(dev).float()
                f = torch.zeros(G, dtype=torch.bool, device=dev)
                tr_ = torch.ones(G, dtype=torch.bool, device=dev)
                x0 = torch.randn_like(x1)
                t = torch.rand(G, device=dev)
                phi = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
                wt = torch.tensor(w, device=dev, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pc = model(phi, text, t, None, ds, dm, f, f, ctrl=C, drop_ctrl=f).float()
                    with torch.no_grad():
                        rc = ref(phi, text, t, None, ds, dm, f, f, ctrl=C, drop_ctrl=f).float()
                fl = (wt * ((pc - (x1 - x0)) ** 2).mean((1, 2))).mean()
                an = ((pc - rc) ** 2).mean()
                ((fl + beta * an) / len(ws)).backward()
                parts["flow_w"] += float(fl.detach()) / len(ws)
                parts["anchor_c"] += float(an.detach()) / len(ws)
                if Gc.get("anchor_uncond", True):
                    du = f if bool(Sm["uncond_map"]) else tr_
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pu = model(phi, text, t, None, ds, dm, tr_, tr_, ctrl=C, drop_ctrl=du).float()
                        with torch.no_grad():
                            ru = ref(phi, text, t, None, ds, dm, tr_, tr_, ctrl=C, drop_ctrl=du).float()
                    au = ((pu - ru) ** 2).mean()
                    (beta * au / len(ws)).backward()
                    parts["anchor_u"] += float(au.detach()) / len(ws)
            gn = float(torch.nn.utils.clip_grad_norm_(lp + new, float(Gc.get("max_grad_norm", 1.0)))) if ws else 0.0
            if ws:
                opt.step()
            # ---- 4. monitors, log, stop rules, checkpoints
            ok = [s for s in res["samples"]]
            mon = {"cer_hi": float(np.mean([s["cer"] for s in ok if s["language"] == "hindi" and s["cer"] is not None] or [np.nan])),
                   "cer_ta": float(np.mean([s["cer"] for s in ok if s["language"] == "tamil" and s["cer"] is not None] or [np.nan])),
                   "broken": float(np.mean([s["broken"] for s in ok])),
                   "dead": float(np.mean([i["dead"] for i in info])) / G,
                   "cos": float(np.mean([i["cos"] for i in info])),
                   "dsp": float(np.mean([i["dsp"] for i in info])), "pitch": float(np.mean([i["pitch"] for i in info])),
                   "div": float(np.mean([i["div"] for i in info]))}
            rec = {"u": u + 1, **mon, **parts, "groups_kept": len(ws), "groups": P, "grad_norm": gn,
                   "s_rollout": round(t_roll, 1), "s_reward": round(t_rew, 1), "s_total": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
            with open(log_f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[grow] u {u + 1}/{Gc['updates']} dsp {mon['dsp']:.3f} pitch {mon['pitch']:.3f} div {mon['div']:.3f} "
                  f"cos {mon['cos']:.3f} cer {mon['cer_hi']:.3f}/{mon['cer_ta']:.3f} broken {mon['broken']:.3f} dead "
                  f"{mon['dead']:.3f} | flow_w {parts['flow_w']:+.4f} anchor {parts['anchor_c']:.4f}/{parts['anchor_u']:.4f} "
                  f"gn {gn:.3f} kept {len(ws)}/{P} | {rec['s_rollout']}+{rec['s_reward']}s -> {rec['s_total']}s, "
                  f"{rec['peak_gb']} GB", flush=True)
            hist.append(mon)
            for p in ud.glob("*.wav"):
                if not a.smoke:
                    p.unlink()
            warm, win = int(St["warm"]), int(St["window"])
            if len(hist) >= warm + win:
                base = {k: np.nanmean([h[k] for h in hist[:warm]]) for k in hist[0]}
                now = {k: np.nanmean([h[k] for h in hist[-win:]]) for k in hist[0]}
                for k, thr in (("cer_hi", St["cer_up"]), ("cer_ta", St["cer_up"]), ("broken", St["broken_up"]),
                               ("dead", St["dead_up"]), ("cos", St["cos_up"])):
                    if now[k] > base[k] + float(thr):
                        stop_reason = f"{k}: last {win} updates {now[k]:.3f} vs first {warm} {base[k]:.3f} (+{thr} allowed)"
                        break
            if (u + 1) % int(Gc["save_every"]) == 0 or u + 1 == int(Gc["updates"]) or stop_reason:
                d = ck / f"s{u + 1}"
                save_ckpt(model, d, {**src_meta, "grow": {"config": cfg, "update": u + 1, "init": str(init),
                                                          "stop_reason": stop_reason}})
                print(f"[grow] saved {d}", flush=True)
            if stop_reason:
                print(f"[grow] STOP RULE: {stop_reason}", flush=True)
                break
    finally:
        (jobs / "STOP").write_text("done")
        try:
            worker.wait(timeout=60)
        except subprocess.TimeoutExpired:
            worker.kill()
    (run / "summary.json").write_text(json.dumps({"updates_done": len(hist) + start_u, "stop_reason": stop_reason,
                                                  "first": hist[:1], "last": hist[-1:]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
