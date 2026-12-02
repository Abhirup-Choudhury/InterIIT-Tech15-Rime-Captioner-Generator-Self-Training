"""Stage check (F5 env, GPU, ~2-3 min): every piece does what it claims, and the real training step fits in memory,
before any GPU hour is spent (the smoke run runs this with the REAL batch size too).

  sdedit_t0_zero   SDEdit from t0 = 0 is the normal sampling: same noise, max abs difference of the mel (must be 0)
  sdedit_t0_high   SDEdit from t0 = 0.98 stays close to its template: mean abs difference (information) and the share of
                   the template's energy envelope kept (correlation, must be > 0.9)
  ctrl_identity    the map model with its zero-initialised map layers, fed a non-zero map, equals the description model
                   it starts from (max abs difference of the velocity, must be <= check.identity_tol)
  maps             maps of eval descriptions: shape, which channel groups are present (information)
  consistency      the consistency loss on a real clip's own mel and map: finite, its gradient finite, and lower for the
                   real mel than for a mel with the pauses filled in (it measures what it should)
  vram_stage_b     one stage-b training step (whole model, consistency on, checkpointing as configured) at
                   check.vram.frames_per_batch with clips of check.vram.frames frames: peak GPU memory (must be below
                   check.vram.max_gb)
-> runs/<name>/check.json; exit 1 if a check fails."""
import argparse
import json

import numpy as np
import torch

from . import paths

paths.setup()
from f5desc import f5base, sampler as S        # noqa: E402
from f5desc import paths as FP                 # noqa: E402

from . import consistency as CONS              # noqa: E402
from . import maps                             # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--descriptions", required=True, help="jsonl of {description} (a few eval items)")
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    C = cfg["check"]
    dev = "cuda"
    out = {}
    from f5desc.desc_encoder import DescEncoder
    from .model import build
    version = int(cfg["maps"].get("version", 1))
    n_ch = len(maps.channels(version))
    mfd = lambda d_, n_: maps.from_description(d_, n_, version)
    model = build(paths.REPO / cfg["f5_ckpt"], dev, "ema", n_ch)
    model.eval()
    dm = model.m
    vmap, _ = f5base.vocab()
    enc = DescEncoder(dev)
    od = FP.CACHE / cfg["f5_run"]
    rows = [json.loads(l) for l in open(od / "rows.jsonl", encoding="utf-8")]
    va = [r for r in rows if r["split"] == "val"]
    with_pause = [r for r in va[:200] if np.any(mfd(r["description"], int(r["frames"]))[:, maps.IX["pause"]] > 0)]
    va = (with_pause[:1] + [r for r in va if r not in with_pause[:1]])[:2]   # the consistency check needs stated pauses
    r0 = va[0]
    mel0 = torch.from_numpy(np.load(od / "mel" / f"{r0['id']}.npy").astype(np.float32)).to(dev)
    chars0 = f5base.prep_text("नमस्ते आप कैसे हैं", "hi")
    vocab_ids = r0["ids"]
    inv = {v: k for k, v in vmap.items()}
    chars0 = [inv.get(i, " ") for i in vocab_ids]
    ds, dmk = enc.encode([r0["description"]])
    d = mel0.shape[0]

    # ---- SDEdit
    torch.manual_seed(5)
    x0 = torch.randn(1, d, f5base.N_MELS, device=dev)
    ref = S.desc(dm, [chars0], vmap, [d], ds.float(), dmk, [0], nfe=16, w=2.0, x0=x0)[0]
    got = S.desc(dm, [chars0], vmap, [d], ds.float(), dmk, [0], nfe=16, w=2.0, x0=x0, start=([mel0], 0.0))[0]
    out["sdedit_t0_zero"] = {"max_abs_diff": float((ref - got).abs().max()), "ok": float((ref - got).abs().max()) == 0.0}
    hi = S.desc(dm, [chars0], vmap, [d], ds.float(), dmk, [0], nfe=16, w=2.0, x0=x0, start=([mel0], 0.98))[0]
    e1, e2 = CONS.energy(hi).cpu().numpy(), CONS.energy(mel0).cpu().numpy()
    r = float(np.corrcoef(e1, e2)[0, 1])
    out["sdedit_t0_high"] = {"mean_abs_diff": float((hi - mel0).abs().mean()), "energy_envelope_corr": r, "ok": r > 0.9}

    # ---- the map model at zero init == the description model
    b, n = 2, 400
    x = torch.randn(b, n, f5base.N_MELS, device=dev)
    text = S.text_ids([chars0[:200], chars0[:150]], vmap, dev)
    tt = torch.rand(b, device=dev)
    mask = torch.ones(b, n, dtype=torch.bool, device=dev)
    ds2, dm2 = enc.encode([r0["description"], va[1]["description"]])
    ctrl = torch.randn(b, n, n_ch, device=dev)
    f = torch.zeros(b, dtype=torch.bool, device=dev)
    with torch.no_grad():
        v_ref = dm(x, text, tt, mask, ds2.float(), dm2, f, f)
        v_got = model(x, text, tt, mask, ds2.float(), dm2, f, f, ctrl=ctrl, drop_ctrl=f)
    dd = float((v_ref - v_got).abs().max())
    out["ctrl_identity"] = {"max_abs_diff": dd, "ok": dd <= float(C["identity_tol"])}

    # ---- maps of eval descriptions
    descs = [json.loads(l)["description"] for l in open(a.descriptions, encoding="utf-8")]
    cov = {g: 0 for g in maps.groups(version)}
    for dsc in descs:
        mm = mfd(dsc, 900)
        assert mm.shape == (900, n_ch)
        for g, ix in maps.groups(version).items():
            cov[g] += bool(np.any(mm[:, ix] != 0))
    out["maps"] = {"descriptions": len(descs), "with_group": cov, "ok": True}

    # ---- consistency: finite, differentiable, and it notices filled-in pauses
    from .pitchnet import PitchNet, load as load_pn
    pn_path = paths.CKPT / cfg["name"] / "pitchnet.pt"
    pn = load_pn(pn_path, dev) if pn_path.exists() else PitchNet().to(dev).eval()
    for p in pn.parameters():
        p.requires_grad_(False)
    m_np = mfd(r0["description"], d)
    cm = torch.from_numpy(m_np)[None].to(dev)
    x1 = mel0[None]
    mk = torch.ones(1, d, dtype=torch.bool, device=dev)
    t1 = torch.ones(1, device=dev)
    xh = x1.clone().requires_grad_(True)
    l_real, parts = CONS.loss(xh, x1, cm, mk, t1, pn, cfg["consistency"])
    l_real.backward()
    filled = x1.clone()
    pz = cm[0, :, maps.IX["pause"]] > 0
    if bool(pz.any()):
        filled[0, pz] = x1[0, ~pz].mean(0)                # pauses replaced by an average speech frame
    l_fill, _ = CONS.loss(filled, x1, cm, mk, t1, pn, cfg["consistency"])
    gfin = bool(torch.isfinite(xh.grad).all())
    out["consistency"] = {"real": float(l_real), "pauses_filled_with_speech": float(l_fill), "parts_real": parts,
                          "grad_finite": gfin, "pitchnet": "trained" if pn_path.exists() else "untrained (shapes only)",
                          "ok": bool(torch.isfinite(l_real)) and gfin and (not bool(pz.any()) or float(l_fill) > float(l_real))}

    # ---- VRAM of one real stage-b step
    V = C["vram"]
    del v_ref, v_got
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    model.m.checkpointing = bool(cfg["train"]["b"].get("checkpointing", True))
    for p in model.parameters():
        p.requires_grad_(True)
    nb = max(1, int(V["frames_per_batch"]) // int(V["frames"]))
    nf = int(V["frames"])
    from .train import step_loss
    x1b = mel0[None].repeat(nb, (nf // d) + 1, 1)[:, :nf].contiguous()
    maskb = torch.ones(nb, nf, dtype=torch.bool, device=dev)
    textb = S.text_ids([chars0] * nb, vmap, dev)
    dsb, dmb = enc.encode([r0["description"]] * nb)
    cb = torch.from_numpy(mfd(r0["description"], nf))[None].repeat(nb, 1, 1).to(dev)
    fb = torch.zeros(nb, dtype=torch.bool, device=dev)
    cons = dict(cfg["consistency"], weight=float(cfg["train"]["b"].get("consistency", 0.1)), t_min=0.0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-9)
    loss, fl, cl, _ = step_loss(model, pn, x1b, maskb, textb, dsb.float(), dmb, cb, fb, fb, fb, cons)
    loss.backward()
    opt.step()
    peak = torch.cuda.max_memory_allocated() / 1e9
    out["vram_stage_b"] = {"clips": nb, "frames": nf, "peak_gb": round(peak, 2), "max_gb": V["max_gb"],
                           "loss": float(loss), "ok": peak <= float(V["max_gb"]) and bool(torch.isfinite(loss))}
    out["ok"] = all(v.get("ok", True) for v in out.values() if isinstance(v, dict))
    rd = paths.RUNS / cfg["name"]
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "check.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"[check] {json.dumps(out, default=str)[:2000]}", flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
