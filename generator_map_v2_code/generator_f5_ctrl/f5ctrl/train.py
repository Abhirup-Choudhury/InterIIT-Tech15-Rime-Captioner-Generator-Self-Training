"""Stages train_a / train_b (F5 env, GPU): teach generator_f5's trained description model to follow the control map.

    generator_benchmark/envs/f5/bin/python -m f5ctrl.train --config configs/ctrl_v1.json --stage a
    generator_benchmark/envs/f5/bin/python -m f5ctrl.train --config configs/ctrl_v1.json --stage b

Starts from generator_f5's checkpoint (config f5_ckpt: its description model + DiT) wrapped by model.CtrlF5.
Objective = generator_f5's flow loss (same data: its mel cache and character ids, same text / description dropout)
  + consistency weight x consistency.loss (ControlNet++: the predicted clean mel measured against the map's known
    channels, samples with t >= t_min), per stage (train.<stage>.consistency, 0 = off).
Map dropout: the whole map with p_drop_map, and when text + description are dropped (the unconditional branch of
guidance) also the map, except with probability p_keep_map_uncond (version 2: 0.5), so the sampler's "map kept in the
unconditional branch" setting is a state the model has seen; each channel group (maps.groups) with p_drop_group.
Map version (maps.version) sets the channels; train.init_ctrl starts stage b from an earlier map model instead of stage
a (model.warm_start: new channels zero-initialised), and a config without train.a has no stage a.
  a   only the map layers train (zero-initialised; the description model frozen): it can only learn to read the map
  b   everything trains, from stage a's final EMA map layers: the description model at lr_base, the map layers at lr_new
Held-out every eval_every steps on fixed validation clips with fixed noise and times: flow loss WITH and WITHOUT the
map (their gap = how much the map helps predict the audio) and the consistency error with / without the map.
-> checkpoints/<name>/<stage>/s<step>/{ema.pt, raw.pt, meta.json}; runs/<name>/train_<stage>.jsonl."""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np      # noqa: E402
import torch            # noqa: E402

from . import paths     # noqa: E402

paths.setup()
from f5desc import paths as FP                    # noqa: E402
from f5desc.desc_encoder import DescEncoder       # noqa: E402
from f5desc.train import load_batch, make_batches  # noqa: E402

from . import consistency as CONS                 # noqa: E402
from . import maps                                # noqa: E402
from .model import CtrlF5, build, save            # noqa: E402


def load_maps(rows, idx, md, n, device, n_ch=maps.C):
    out = torch.zeros(len(idx), n, n_ch)
    for j, i in enumerate(idx):
        m = torch.from_numpy(np.load(md / f"{rows[i]['id']}.npy").astype(np.float32))
        k = min(n, m.shape[0])
        out[j, :k] = m[:k]
    return out.to(device)


def group_dropout(ctrl, p, gen=None, version=1):
    b = ctrl.shape[0]
    keep = torch.ones_like(ctrl)
    for ix in maps.groups(version).values():
        d = torch.rand(b, device=ctrl.device, generator=gen) < p
        keep[d.nonzero().flatten()[:, None], :, torch.tensor(ix, device=ctrl.device)[None, :]] = 0
    return ctrl * keep


def step_loss(model, pitchnet, x1, mask, text, desc, dmask, ctrl, drop_text, drop_desc, drop_ctrl, cons, gen=None,
              cons_against=None, cond=None, drop_cond=None, loss_mask=None):
    """flow loss (+ consistency) -> (total, flow, cons, parts). The consistency compares the prediction with the map
    the model saw (dropped maps = nothing to compare), or with cons_against when given (held-out: the true map)."""
    b = x1.shape[0]
    x0 = torch.randn(x1.shape, device=x1.device, generator=gen)
    t = torch.rand(b, device=x1.device, generator=gen)
    phi = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        kw = {} if cond is None else {"cond": cond, "drop_cond": drop_cond}      # generator_ablations test B: audio prompt
        pred = model(phi, text, t, mask, desc, dmask, drop_text, drop_desc, ctrl=ctrl, drop_ctrl=drop_ctrl, **kw)
    pred = pred.float()
    lm = mask if loss_mask is None else loss_mask                                # test B: the prompt is not a target
    err = (pred - (x1 - x0)) ** 2 * lm[..., None]
    flow = err.sum() / (lm.sum() * x1.shape[-1])
    if not cons or not cons.get("weight"):
        return flow, flow, flow.new_zeros(()), {}
    x1_hat = phi + (1 - t)[:, None, None] * pred
    c_ref = cons_against if cons_against is not None else ctrl * (~drop_ctrl).float()[:, None, None]
    cl, parts = CONS.loss(x1_hat, x1, c_ref, mask, t, pitchnet, cons)
    return flow + float(cons["weight"]) * cl, flow, cl, parts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["a", "b"], required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    T, S = cfg["train"], cfg["train"][a.stage]
    cons = dict(cfg["consistency"], weight=float(S.get("consistency", 0.0)))
    dev = "cuda"
    torch.manual_seed(int(T.get("seed", 0)))
    od = FP.CACHE / cfg["f5_run"]
    md = paths.data_dir(cfg) / "map"
    f5rows = {r["id"]: r for r in map(json.loads, open(od / "rows.jsonl", encoding="utf-8"))}
    crow = [json.loads(l) for l in open(paths.data_dir(cfg) / "rows.jsonl", encoding="utf-8")]
    rows = [f5rows[r["id"]] for r in crow if r["id"] in f5rows]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"][: int(T["n_val"])]
    if T.get("oversample"):                         # generator_ablations: {clip id: copies} (rising / wide-range clips)
        ov = json.loads(open(paths.REPO / T["oversample"], encoding="utf-8").read())
        extra = [r for r in tr for _ in range(int(ov.get(r["id"], 1)) - 1)]
        print(f"[train] oversampling: {len(extra)} extra copies of {sum(1 for r in tr if ov.get(r['id'], 1) > 1)} clips", flush=True)
        tr = tr + extra
    RB = None
    if cfg.get("refs_train"):                       # generator_ablations test B: a same-speaker clip as F5's audio prompt
        import sys as _sys
        _sys.path.insert(0, str(paths.REPO / "generator_ablations"))
        from r2 import refbatch as RB
        RB.setup(cfg["refs_train"], od, paths.REPO)
    f5_ckpt = paths.REPO / cfg["f5_ckpt"]
    version = int(cfg["maps"].get("version", 1))
    chans = maps.channels(version)
    n_ch = len(chans)
    mj = json.loads((paths.RUNS / cfg["name"] / "maps.json").read_text())
    map_opts = {**(mj.get("inference_opts") or {}), **cfg["maps"].get("inference_opts", {})}
    full_init = False                               # stage b from a FULL map checkpoint: its desc_model replaces every
    if a.stage == "b" and T.get("init_ctrl"):       # description weight, so the f5 checkpoint's weight file is not read
        full_init = "desc_model" in torch.load(paths.REPO / T["init_ctrl"] / "ema.pt", map_location="cpu", weights_only=True)
    model = build(f5_ckpt, dev, "ema", n_ch, load_weights=not full_init)
    if full_init:
        print(f"[train b] architecture from {f5_ckpt}/meta.json; all weights from {T['init_ctrl']}", flush=True)
    model.m.checkpointing = bool(S.get("checkpointing", True))
    ck_root = paths.CKPT / cfg["name"]
    if a.stage == "b" and T.get("init_ctrl"):
        from .model import warm_start
        ws = warm_start(model, paths.REPO / T["init_ctrl"])
        print(f"[train b] warm start: {ws}", flush=True)
    elif a.stage == "b":
        init = ck_root / "a" / "final"
        st = torch.load(init / "ema.pt", map_location="cpu", weights_only=True)
        model.load_ctrl_state(st["ctrl"])
        print(f"[train b] map layers from {init} (EMA)", flush=True)
    from .pitchnet import load as load_pitchnet
    pitchnet = load_pitchnet(ck_root / "pitchnet.pt", dev) if (ck_root / "pitchnet.pt").exists() else None
    if pitchnet is None and cons["weight"]:
        raise SystemExit("consistency needs the pitchnet stage")
    for p in model.m.parameters():
        p.requires_grad_(a.stage == "b")
    new = list(model.inp.parameters()) + list(model.film.parameters())
    groups = [{"params": new, "lr": float(S["lr_new"])}]
    if a.stage == "b":
        base_train = list(model.m.parameters())
        if (getattr(model, "f5_meta", None) or {}).get("grow_ffn"):            # generator_ablations test C: G-Freeze
            from f5desc.growffn import freeze_for
            base_train = freeze_for(model.m, list(model.m.xattn.parameters()) + [model.m.null])
            print(f"[train b] G-Freeze: {sum(p.numel() for p in base_train) / 1e6:.1f}M of the description model train", flush=True)
        groups.append({"params": base_train, "lr": float(S["lr_base"])})
    trainable = [p for g in groups for p in g["params"]]
    print(f"[train {a.stage}] trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M; {len(tr)} train / {len(va)} val clips; "
          f"consistency weight {cons['weight']}", flush=True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=float(T.get("weight_decay", 0.01)))
    steps, warm = int(S["steps"]), int(S["warmup"])
    base_lrs = [g["lr"] for g in groups]

    def set_lr(step):
        f = (step + 1) / warm if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * f
    names = {id(p): n for n, p in model.named_parameters()}
    ema = {names[id(p)]: p.detach().clone().float() for p in trainable}
    enc = DescEncoder(dev)
    pb, pd, pm, pg = float(T["p_drop_both"]), float(T["p_drop_desc"]), float(T["p_drop_map"]), float(T["p_drop_group"])
    log_f = paths.RUNS / cfg["name"] / f"train_{a.stage}.jsonl"
    log_f.parent.mkdir(parents=True, exist_ok=True)
    log_f.write_text("")
    save_steps = set(int(x) for x in S.get("save_steps", [])) | {steps}
    eval_cons = dict(cons, weight=1.0)

    def evaluate(step):
        model.eval()
        acc = {"map": [0.0, 0.0], "nomap": [0.0, 0.0]}
        n_tot = 0
        vb = make_batches(va, int(S["frames_per_batch"]), int(S["max_samples"]), 0)
        with torch.no_grad():
            for bi, idx in enumerate(sorted(vb)):
                x1, mask, text, descs = load_batch(va, idx, od, dev)
                ctrl = load_maps(va, idx, md, x1.shape[1], dev, n_ch)
                ds, dm = enc.encode(descs)
                f = torch.zeros(len(idx), dtype=torch.bool, device=dev)
                for key, dc in (("map", f), ("nomap", ~f)):
                    g = torch.Generator(device=dev).manual_seed(1000 + bi)
                    if pitchnet is not None:
                        tot, fl, cl, _ = step_loss(model, pitchnet, x1, mask, text, ds, dm, ctrl, f, f, dc,
                                                   eval_cons, g, cons_against=ctrl)   # vs the true map, seen or not
                        acc[key][1] += float(cl) * len(idx)
                    else:
                        fl, *_ = step_loss(model, None, x1, mask, text, ds, dm, ctrl, f, f, dc, None, g)
                    acc[key][0] += float(fl) * len(idx)
                n_tot += len(idx)
        model.train()
        r = {"step": step, "val_flow_map": acc["map"][0] / max(n_tot, 1), "val_flow_nomap": acc["nomap"][0] / max(n_tot, 1)}
        r["map_gain"] = r["val_flow_nomap"] - r["val_flow_map"]
        if pitchnet is not None:
            r.update(val_cons_map=acc["map"][1] / max(n_tot, 1), val_cons_nomap=acc["nomap"][1] / max(n_tot, 1))
        return r

    def do_save(step, tag=None):
        d = ck_root / a.stage / (tag or f"s{step}")
        save(model, d, ema, a.stage == "b", {"stage": a.stage, "step": step, "f5_ckpt": str(f5_ckpt), "config": cfg["name"],
                                             "train": S, "consistency": cons, "channels": chans, "map_version": version,
                                             "map_opts": map_opts, "init_ctrl": T.get("init_ctrl")})
        return d

    model.train()
    ev0 = evaluate(0)
    with open(log_f, "a") as fh:
        fh.write(json.dumps({"eval": ev0}) + "\n")
    print(f"[train {a.stage}] step 0 held-out: {ev0}", flush=True)
    step, epoch, t0 = 0, 0, time.time()
    agg, n_agg, frames_done = {}, 0, 0
    while step < steps:
        for idx in make_batches(tr, int(S["frames_per_batch"]), int(S["max_samples"]), int(T.get("seed", 0)) + epoch):
            if step >= steps:
                break
            set_lr(step)
            x1, mask, text, descs = load_batch(tr, idx, od, dev)
            ctrl = group_dropout(load_maps(tr, idx, md, x1.shape[1], dev, n_ch), pg, version=version)
            ds, dm = enc.encode(descs)
            b = len(idx)
            both = torch.rand(b, device=dev) < pb
            drop_desc = both | (torch.rand(b, device=dev) < pd)
            keep_unc = torch.rand(b, device=dev) < float(T.get("p_keep_map_uncond", 0.0))
            drop_ctrl = (both & ~keep_unc) | (torch.rand(b, device=dev) < pm)
            pk = {}
            if RB is not None:
                x1, mask, text, ctrl, pk = RB.add_prompts([tr[i] for i in idx], x1, mask, text, ctrl, step)
                pk["drop_cond"] = pk["drop_cond"] | both          # F5's null branch drops text AND the prompt
            loss, fl, cl, parts = step_loss(model, pitchnet, x1, mask, text, ds, dm, ctrl, both, drop_desc, drop_ctrl, cons,
                                            **pk)
            if not torch.isfinite(loss):
                raise SystemExit(f"[train {a.stage}] non-finite loss at step {step} (flow {float(fl)}, consistency {float(cl)})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, float(T.get("max_grad_norm", 1.0))))
            opt.step()
            dcy = min(float(T["ema"]), (1 + step) / (10 + step))
            with torch.no_grad():
                for p in trainable:
                    ema[names[id(p)]].mul_(dcy).add_(p.detach().float(), alpha=1 - dcy)
            step += 1
            for k, v in {"loss": float(loss), "flow": float(fl), "cons": float(cl), **{f"c_{k}": v for k, v in parts.items()
                                                                                    if not k.startswith("n_")}}.items():
                agg[k] = agg.get(k, 0.0) + v
            n_agg += 1
            frames_done += int(mask.sum())
            if step % int(T.get("log_every", 25)) == 0 or step == steps:
                el = time.time() - t0
                rec = {"step": step, "epoch": epoch, **{k: v / n_agg for k, v in agg.items()}, "lr_new": opt.param_groups[0]["lr"],
                       "grad_norm": gn, "s_per_step": el / step, "frames_per_s": frames_done / el,
                       "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
                with open(log_f, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"[train {a.stage}] step {step}/{steps} loss {rec['loss']:.4f} (flow {rec['flow']:.4f}, consistency "
                      f"{rec['cons']:.4f}) gn {gn:.3f} {rec['s_per_step']:.2f} s/step peak {rec['peak_gb']:.1f} GB", flush=True)
                agg, n_agg = {}, 0
            if step % int(T["eval_every"]) == 0 or step == steps:
                ev = evaluate(step)
                with open(log_f, "a") as fh:
                    fh.write(json.dumps({"eval": ev}) + "\n")
                print(f"[train {a.stage}] held-out: {ev}", flush=True)
            if step in save_steps:
                d = do_save(step, "final" if step == steps else None)
                print(f"[train {a.stage}] saved {d}", flush=True)
        epoch += 1
    summary = {"stage": a.stage, "steps": steps, "epochs_started": epoch, "wall_s": round(time.time() - t0),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "eval_0": ev0, "eval_final": evaluate(steps)}
    (paths.RUNS / cfg["name"] / f"train_{a.stage}_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[train {a.stage}] done: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
