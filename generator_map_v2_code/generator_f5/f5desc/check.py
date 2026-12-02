"""Stage check (F5 env, GPU, ~1 min): the pieces are what they claim to be, before any GPU hour is spent.

  t5_load        Parler's text_encoder.* weights load into Flan-T5's encoder with nothing missing or unexpected
  identity       the description model with its cross-attention at zero (as initialised) gives SPRING_F5's own
                 transformer output (no audio prompt), with and without the text dropped: max abs difference
  sampler        our Euler loop (sampler.desc, w_desc = 0) vs SPRING_F5's own CFM.sample without a reference, same
                 noise, same steps / CFG / sway: max abs difference of the mels
  vocab          characters of the eval texts (eval_500, first eval.n items) missing from SPRING_F5's vocabulary
  mel_cache      if prepared: 3 cached mels recomputed from the audio, max abs difference (fp16 storage)
Thresholds in the config (check.*); a failure stops the method. -> runs/<name>/check.json"""
import argparse
import json

import numpy as np
import torch

from . import f5base, paths, sampler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-texts", required=True, help="jsonl of {text, language} (the eval items)")
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    C = cfg["check"]
    dev = "cuda"
    out = {}
    from .desc_encoder import DescEncoder
    from .model import build
    enc = DescEncoder(dev)
    out["t5_load"] = {**enc.load_report, "ok": not enc.load_report["missing"] and not enc.load_report["unexpected"]}
    cfm = f5base.load_cfm(dev, cfg["base_weights"])
    vmap, _ = f5base.vocab()
    model = build(cfm, dict(cfg["model"], checkpointing=False), dev).eval()
    torch.manual_seed(0)
    b, n = 2, 300
    chars = [f5base.prep_text("नमस्ते आप कैसे हैं", "hi"), f5base.prep_text("வணக்கம் எப்படி இருக்கிறீர்கள்", "ta")]
    text = sampler.text_ids(chars, vmap, dev)
    x = torch.randn(b, n, f5base.N_MELS, device=dev)
    tt = torch.rand(b, device=dev)
    mask = torch.ones(b, n, dtype=torch.bool, device=dev)
    ds, dm = enc.encode(["A woman speaking slowly.", "A man, fast, in a small room with a hum."])
    diffs = {}
    with torch.no_grad():
        for dt in (False, True):
            ref = cfm.transformer(x=x, cond=torch.zeros_like(x), text=text, time=tt, mask=mask, drop_audio_cond=True, drop_text=dt)
            got = model(x, text, tt, mask, ds.float(), dm, torch.full((b,), dt, device=dev), torch.zeros(b, dtype=torch.bool, device=dev))
            diffs[f"drop_text={dt}"] = float((ref - got).abs().max())
    out["identity"] = {"max_abs_diff": diffs, "ok": max(diffs.values()) <= float(C["identity_tol"])}
    d = 2 * len(chars[0]) + 40
    torch.manual_seed(123)
    with torch.inference_mode():
        ref_mel, _ = cfm.sample(cond=torch.zeros(1, 1, f5base.N_MELS, device=dev), text=[chars[0]], duration=d,
                                lens=torch.zeros(1, dtype=torch.long, device=dev), steps=32, cfg_strength=2.0,
                                sway_sampling_coef=-1.0, no_ref_audio=True)
    torch.manual_seed(123)
    x0 = torch.randn(d, f5base.N_MELS, device=dev).unsqueeze(0)
    got_mel = sampler.desc(model, [chars[0]], vmap, [d], ds[:1].float(), dm[:1], [0], nfe=32, w=2.0, w_desc=0.0, sway=-1.0, x0=x0)[0]
    sd = float((ref_mel[0, :d].float() - got_mel.float()).abs().max())
    out["sampler"] = {"max_abs_diff": sd, "ok": sd <= float(C["sampler_tol"]), "frames": d}
    rows = [json.loads(l) for l in open(a.eval_texts, encoding="utf-8")]
    miss, total = {}, 0
    for r in rows:
        ch = f5base.prep_text(r["text"], r["language"])
        total += len(ch)
        for c in f5base.oov(ch, vmap):
            miss[c] = miss.get(c, 0) + 1
    out["vocab"] = {"texts": len(rows), "chars": total, "oov": sum(miss.values()), "oov_chars": miss,
                    "ok": sum(miss.values()) <= float(C["oov_share_max"]) * max(total, 1)}
    from .data import out_dir
    od = out_dir(cfg)
    if (od / "rows.jsonl").exists():
        import soundfile as sf
        rr = [json.loads(l) for l in open(od / "rows.jsonl", encoding="utf-8")][:3]
        md = 0.0
        for r in rr:
            y, _ = sf.read(paths.TRAIN / "audio" / f"{r['id']}.flac", dtype="float32")
            m = f5base.mel_of(cfm, torch.from_numpy(y)).cpu().numpy()
            md = max(md, float(np.abs(m - np.load(od / "mel" / f"{r['id']}.npy").astype(np.float32)).max()))
        out["mel_cache"] = {"clips": len(rr), "max_abs_diff": md, "ok": md <= 0.05}
    out["ok"] = all(v.get("ok", True) for v in out.values() if isinstance(v, dict))
    rd = paths.RUNS / cfg["name"]
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[check] {json.dumps(out, ensure_ascii=False)[:1500]}", flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
