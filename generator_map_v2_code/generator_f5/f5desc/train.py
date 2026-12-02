"""Stages train_xattn / train_full (F5 env, GPU): flow-matching fine-tune of the description model (model.DescF5).

    generator_benchmark/envs/f5/bin/python -m f5desc.train --config configs/f5_v1.json --stage xattn
    generator_benchmark/envs/f5/bin/python -m f5desc.train --config configs/f5_v1.json --stage full

Objective = SPRING_F5's own (conditional flow matching, rectified-flow path): x_t = (1 - t) x0 + t x1, target
x1 - x0, t ~ U(0, 1), MSE over the valid frames. x1 = the real clip's mel (train_25k), with NO audio prompt: the
whole clip is predicted, from its text and its description. Guidance dropout per sample: text AND description
dropped with p_both (F5's own unconditional branch), the description alone with p_desc.

  xattn   only the new cross-attention layers (+ the null token) train; SPRING_F5 is frozen. The safe stage: the
          model cannot forget how to speak, it can only learn to listen to the description
  full    everything trains, from the xattn stage's final EMA weights: the DiT at train.full.lr_base, the new layers
          at lr_new

Speed: batches are bucketed by length (frames_per_batch padded frames, at most max_samples clips), bf16 autocast,
activation checkpointing per stage (train.<stage>.checkpointing; measured at 24k frames per batch on the RTX 5000
Ada: xattn 1.27 s/step without it (21 GB peak) vs 1.68 with it (6 GB); full 2.0 s/step with it (15 GB), out of
memory without), Flan-T5 on the fly (frozen, no grad). EMA of the trained weights
(the checkpoints keep both). Held-out loss every eval_every steps on a fixed set of validation clips with fixed noise
and times, WITH and WITHOUT the description: their gap is how much the description helps predict the audio.
-> checkpoints/<name>/<stage>/s<step>/{ema.pt, raw.pt, meta.json}; runs/<name>/train_<stage>.jsonl (log)."""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # varied batch shapes: no fragmentation OOM
import numpy as np      # noqa: E402
import torch            # noqa: E402

from . import f5base, paths
from .data import out_dir
from .desc_encoder import DescEncoder
from .model import build


def make_batches(rows, frames_per_batch: int, max_samples: int, seed: int):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["frames"])
    out, cur, cur_max = [], [], 0
    for i in order:
        f = rows[i]["frames"]
        if cur and (max(cur_max, f) * (len(cur) + 1) > frames_per_batch or len(cur) >= max_samples):
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, f)
    if cur:
        out.append(cur)
    random.Random(seed).shuffle(out)
    return out


def load_batch(rows, idx, od, device):
    rs = [rows[i] for i in idx]
    mels = [torch.from_numpy(np.load(od / "mel" / f"{r['id']}.npy").astype(np.float32)) for r in rs]
    n = max(m.shape[0] for m in mels)
    x1 = torch.zeros(len(rs), n, f5base.N_MELS)
    for j, m in enumerate(mels):
        x1[j, :m.shape[0]] = m
    lens = torch.tensor([m.shape[0] for m in mels])
    mask = torch.arange(n)[None, :] < lens[:, None]
    nt = max(len(r["ids"]) for r in rs)
    text = torch.full((len(rs), nt), -1, dtype=torch.long)
    for j, r in enumerate(rs):
        text[j, :len(r["ids"])] = torch.tensor(r["ids"])
    return x1.to(device), mask.to(device), text.to(device), [r["description"] for r in rs]


def flow_loss(model, x1, mask, text, desc, dmask, drop_text, drop_desc, gen=None):
    b = x1.shape[0]
    x0 = torch.randn(x1.shape, device=x1.device, generator=gen)
    t = torch.rand(b, device=x1.device, generator=gen)
    phi = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(phi, text, t, mask, desc, dmask, drop_text, drop_desc)
    err = (pred.float() - (x1 - x0)) ** 2 * mask[..., None]
    return err.sum() / (mask.sum() * x1.shape[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["xattn", "full"], required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    T, S = cfg["train"], cfg["train"][a.stage]
    dev = "cuda"
    torch.manual_seed(int(T.get("seed", 0)))
    od = out_dir(cfg)
    rows = [json.loads(l) for l in open(od / "rows.jsonl", encoding="utf-8")]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"][: int(T["n_val"])]
    cfm = f5base.load_cfm(dev, cfg["base_weights"])
    model = build(cfm, dict(cfg["model"], checkpointing=S.get("checkpointing", cfg["model"].get("checkpointing", True))), dev)
    ck_root = paths.CKPT / cfg["name"]
    if a.stage == "full":
        init = ck_root / "xattn" / "final"
        st = torch.load(init / "ema.pt", map_location="cpu", weights_only=True)
        model.load_new_state(st)
        print(f"[train full] init from {init} (EMA)", flush=True)
    grow = cfg.get("grow_ffn")                        # generator_ablations test C (growffn.py): G-Freeze in the full stage
    if grow:
        from .growffn import apply, grown_params
        print(f"[train {a.stage}] Grow-FFN blocks {apply(model.dit, grow)}", flush=True)
        model.to(dev)
    for p in model.dit.parameters():
        p.requires_grad_(a.stage == "full" and not grow)
    new = list(model.xattn.parameters()) + [model.null]
    groups = [{"params": new, "lr": float(S["lr_new"])}]
    if a.stage == "full":
        dit_train = list(model.dit.parameters())
        if grow:
            dit_train = grown_params(model.dit)
            for p in dit_train:
                p.requires_grad_(True)
        groups.append({"params": dit_train, "lr": float(S["lr_base"])})
    trainable = [p for g in groups for p in g["params"]]
    print(f"[train {a.stage}] trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters; {len(tr)} train / {len(va)} val clips", flush=True)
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
    pb, pd = float(T["p_drop_both"]), float(T["p_drop_desc"])
    log_f = paths.RUNS / cfg["name"] / f"train_{a.stage}.jsonl"
    log_f.parent.mkdir(parents=True, exist_ok=True)
    log_f.write_text("")
    save_steps = set(int(x) for x in S.get("save_steps", [])) | {steps}

    def evaluate(step):
        model.eval()
        out = {"desc": 0.0, "nodesc": 0.0, "n": 0}
        vb = make_batches(va, int(S["frames_per_batch"]), int(S["max_samples"]), 0)
        with torch.no_grad():
            for bi, idx in enumerate(sorted(vb)):
                x1, mask, text, descs = load_batch(va, idx, od, dev)
                ds, dm = enc.encode(descs)
                f = torch.zeros(len(idx), dtype=torch.bool, device=dev)
                for key, dd in (("desc", f), ("nodesc", ~f)):
                    g = torch.Generator(device=dev).manual_seed(1000 + bi)
                    out[key] += float(flow_loss(model, x1, mask, text, ds, dm, f, dd, g)) * len(idx)
                out["n"] += len(idx)
        model.train()
        r = {"step": step, "val_loss_desc": out["desc"] / max(out["n"], 1), "val_loss_nodesc": out["nodesc"] / max(out["n"], 1)}
        r["desc_gain"] = r["val_loss_nodesc"] - r["val_loss_desc"]
        return r

    def save(step, tag=None):
        """ema.pt / raw.pt: the new layers (+ null token) always; the DiT's whole state_dict when it trained."""
        d = ck_root / a.stage / (tag or f"s{step}")
        d.mkdir(parents=True, exist_ok=True)
        for kind in ("ema", "raw"):
            src = {n: (ema[n] if kind == "ema" and n in ema else p.detach()) for n, p in model.named_parameters()}
            st = {"xattn": {k[len("xattn."):]: v.cpu() for k, v in src.items() if k.startswith("xattn.")},
                  "null": src["null"].cpu()}
            if a.stage == "full":
                dsd = model.dit.state_dict()
                st["dit"] = {k: (src["dit." + k] if ("dit." + k) in src else v).detach().cpu() for k, v in dsd.items()}
            torch.save(st, d / f"{kind}.pt")
        meta = {"stage": a.stage, "step": step, "base_weights": cfg["base_weights"], "model": cfg["model"],
                "config": cfg["name"], "train": S, "data": str(od), "grow_ffn": cfg.get("grow_ffn")}
        (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return d

    model.train()
    ev0 = evaluate(0)
    with open(log_f, "a") as fh:
        fh.write(json.dumps({"eval": ev0}) + "\n")
    print(f"[train {a.stage}] step 0 held-out: {ev0}", flush=True)
    step, epoch, t0, run_loss, n_loss = 0, 0, time.time(), 0.0, 0
    frames_done = 0
    while step < steps:
        for idx in make_batches(tr, int(S["frames_per_batch"]), int(S["max_samples"]), int(T.get("seed", 0)) + epoch):
            if step >= steps:
                break
            set_lr(step)
            x1, mask, text, descs = load_batch(tr, idx, od, dev)
            ds, dm = enc.encode(descs)
            b = len(idx)
            both = torch.rand(b, device=dev) < pb
            drop_desc = both | (torch.rand(b, device=dev) < pd)
            loss = flow_loss(model, x1, mask, text, ds, dm, both, drop_desc)
            if not torch.isfinite(loss):
                raise SystemExit(f"[train {a.stage}] non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, float(T.get("max_grad_norm", 1.0))))
            opt.step()
            d = min(float(T["ema"]), (1 + step) / (10 + step))
            with torch.no_grad():
                for p in trainable:
                    ema[names[id(p)]].mul_(d).add_(p.detach().float(), alpha=1 - d)
            step += 1
            run_loss += float(loss)
            n_loss += 1
            frames_done += int(mask.sum())
            if step % int(T.get("log_every", 25)) == 0 or step == steps:
                el = time.time() - t0
                rec = {"step": step, "epoch": epoch, "loss": run_loss / n_loss, "lr_new": opt.param_groups[0]["lr"],
                       "grad_norm": gn, "s_per_step": el / step, "frames_per_s": frames_done / el,
                       "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
                with open(log_f, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"[train {a.stage}] step {step}/{steps} loss {rec['loss']:.4f} gn {gn:.3f} "
                      f"{rec['s_per_step']:.2f} s/step peak {rec['peak_gb']:.1f} GB", flush=True)
                run_loss, n_loss = 0.0, 0
            if step % int(T["eval_every"]) == 0 or step == steps:
                ev = evaluate(step)
                with open(log_f, "a") as fh:
                    fh.write(json.dumps({"eval": ev}) + "\n")
                print(f"[train {a.stage}] held-out: {ev}", flush=True)
            if step in save_steps:
                d = save(step, "final" if step == steps else None)
                print(f"[train {a.stage}] saved {d}", flush=True)
        epoch += 1
    summary = {"stage": a.stage, "steps": steps, "epochs_started": epoch, "wall_s": round(time.time() - t0),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "eval_0": ev0, "eval_final": evaluate(steps)}
    (paths.RUNS / cfg["name"] / f"train_{a.stage}_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[train {a.stage}] done: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
