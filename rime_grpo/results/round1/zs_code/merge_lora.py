"""Round 1: merge the trained LoRA adapter (notebook 08's moss_lora/best) into MOSS-Audio-8B-Instruct, once, into a full
checkpoint folder. Every pipeline step then loads it exactly like the base model (zs_common.Moss ->
MossAudioModel.from_pretrained(folder)), so no pipeline code changes.

    python merge_lora.py --moss-weights <base folder> --moss-code <MOSS-Audio-code> --adapter <moss_lora/best>
                         --out /tmp/moss_round1 --code <zs_code> --check-wavs a.wav b.wav
                         [--device cuda:0] [--ref-device cuda:1]

Steps and checks:
  1. the adapter is plain LoRA (no DoRA / rsLoRA / modules_to_save / rank or alpha patterns, bias none)
  2. base (bf16) + PeftModel (LoRA weights in fp32) -> merge_and_unload: W <- bf16(W + alpha/r * B @ A), one rounding.
     Merged modules == the lora_A tensors of the adapter. On sampled modules, merged == bf16(W + alpha/r * B @ A)
     computed here from the adapter file.
  3. save_pretrained + every non-weight file of the base folder (config, tokenizer, processor, chat template, *.py);
     the tensor names equal the base's
  4. the SAVED folder against base + adapter (not merged), on each check WAV x {open_sounds, gender} (probe.QUESTIONS,
     zs_common.moss_chatml, the input Moss.generate builds): next-token logits cosine >= 0.995 and the same top-1; and
     the adapter is really on: the merged model differs from the base (adapter disabled) at least 5x more than from
     base + adapter. The greedy answers of all three are printed.
Writes <out>/merge_info.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

WEIGHTS = re.compile(r"(\.safetensors|\.bin|\.pt|\.pth|\.safetensors\.index\.json|\.bin\.index\.json)$")
PREFIX = "base_model.model."
CHECK_Q = ["open_sounds", "gender"]


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def adapter_config(adir: Path) -> dict:
    cfg = json.load(open(adir / "adapter_config.json", encoding="utf-8"))
    assert cfg.get("peft_type") == "LORA", f"not a LoRA adapter: {cfg.get('peft_type')}"
    assert not cfg.get("use_dora") and not cfg.get("use_rslora"), "DoRA / rsLoRA adapters are not expected here"
    assert not cfg.get("modules_to_save"), f"modules_to_save {cfg.get('modules_to_save')} would need copying"
    assert not cfg.get("rank_pattern") and not cfg.get("alpha_pattern"), "per-module rank / alpha patterns not expected"
    assert cfg.get("bias", "none") == "none", f"bias {cfg.get('bias')}"
    assert (adir / "adapter_model.safetensors").is_file(), f"{adir}/adapter_model.safetensors missing"
    return cfg


def lora_modules(adir: Path) -> list[str]:
    """Module names (as in the base model) of every LoRA pair in the adapter file."""
    from safetensors import safe_open
    with safe_open(str(adir / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
    a = sorted(k[len(PREFIX):k.index(".lora_A.")] for k in keys if ".lora_A." in k)
    b = sorted(k[len(PREFIX):k.index(".lora_B.")] for k in keys if ".lora_B." in k)
    assert a and a == b and len(keys) == 2 * len(a), f"unexpected adapter tensors ({len(keys)} keys, {len(a)} lora_A)"
    return a


def tensor_names(folder: Path) -> set[str]:
    idx = folder / "model.safetensors.index.json"
    if idx.is_file():
        return set(json.load(open(idx, encoding="utf-8"))["weight_map"])
    from safetensors import safe_open
    names = set()
    for p in folder.glob("*.safetensors"):
        with safe_open(str(p), "pt") as f:
            names |= set(f.keys())
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--moss-weights", required=True)
    ap.add_argument("--moss-code", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code", required=True, help="the pipeline's zs_code folder (zs_common, probe)")
    ap.add_argument("--check-wavs", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ref-device", default="cuda:1")
    a = ap.parse_args()
    t_all = time.time()
    base_dir, adir, out = Path(a.moss_weights), Path(a.adapter), Path(a.out)
    sys.path.insert(0, a.code)
    sys.path.insert(0, a.moss_code)
    import torch
    import zs_common as Z
    import probe as P
    from peft import PeftModel
    from safetensors import safe_open
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor
    torch.backends.cuda.matmul.allow_tf32 = False
    Z.time_script("merge_lora", "merge", out, gpus=len({d for d in (a.device, a.ref_device) if d.startswith("cuda")}))
    info = {"base": str(base_dir), "adapter": str(adir), "out": str(out)}

    # 1) the adapter
    cfg = adapter_config(adir)
    mods = lora_modules(adir)
    scale = cfg["lora_alpha"] / cfg["r"]
    info["adapter_config"] = {k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "task_type")}
    info["adapter_sha256"] = {p.name: sha256(p) for p in sorted(adir.iterdir()) if p.is_file()}
    groups = {}
    for m in mods:
        g = m.split(".")[0]
        groups[g] = groups.get(g, 0) + 1
    print(f"adapter: LoRA r={cfg['r']} alpha={cfg['lora_alpha']} (scale {scale:g}), {len(mods)} modules {groups}", flush=True)

    # 2) merge
    need = sum(p.stat().st_size for p in base_dir.iterdir() if p.is_file()) * 1.05
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    free = shutil.disk_usage(out).free
    assert free > need, f"{out}: {free / 1e9:.1f} GB free, the merged checkpoint needs {need / 1e9:.1f} GB"
    t = time.time()
    base = MossAudioModel.from_pretrained(str(base_dir), trust_remote_code=True, dtype="auto", device_map=a.device).eval()
    dtype = base.dtype
    pick = sorted({mods[i] for i in (0, len(mods) // 4, len(mods) // 2, 3 * len(mods) // 4, len(mods) - 1)}
                  | {next((m for m in mods if m.startswith(g)), mods[0]) for g in groups})
    w0 = {m: base.get_submodule(m).weight.detach().float().cpu().clone() for m in pick}
    pm = PeftModel.from_pretrained(base, str(adir))
    n_lora = sum(1 for _, mod in pm.named_modules() if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}))
    assert n_lora == len(mods), f"PEFT attached LoRA to {n_lora} modules, the adapter has {len(mods)}"
    merged = pm.merge_and_unload()
    assert not any("lora" in n for n, _ in merged.named_parameters()), "LoRA parameters left after the merge"
    wcheck = {}
    with safe_open(str(adir / "adapter_model.safetensors"), "pt") as f:
        for m in pick:
            A = f.get_tensor(f"{PREFIX}{m}.lora_A.weight").float()
            B = f.get_tensor(f"{PREFIX}{m}.lora_B.weight").float()
            delta = (B @ A) * scale
            want = (w0[m] + delta).to(dtype)
            got = merged.get_submodule(m).weight.detach().cpu()
            same = float((got == want).float().mean())
            err = float((got.float() - want.float()).abs().max())
            tol = 2 * 2 ** -7 * float(want.float().abs().max())          # two bf16 steps at the largest weight
            d = (got.float() - w0[m]).flatten()
            cos = float(torch.nn.functional.cosine_similarity(d, delta.flatten(), 0)) if float(delta.norm()) > 0 else float("nan")
            wcheck[m] = {"identical": round(same, 5), "max_abs_err": err, "cos_change_vs_delta": round(cos, 4),
                         "delta_rms": float(delta.pow(2).mean().sqrt()), "weight_rms": float(w0[m].pow(2).mean().sqrt())}
            print(f"  weight check {m}: {100 * same:.2f}% identical to bf16(W + scale*B@A), max err {err:.2e}; "
                  f"change vs delta cos {cos:.4f}; |delta| {wcheck[m]['delta_rms']:.2e} vs |W| {wcheck[m]['weight_rms']:.2e}",
                  flush=True)
            assert same >= 0.98 and err <= tol, f"{m}: the merged weight is not bf16(W + scale*B@A)"
    info["weight_check"] = wcheck
    info["merged_modules"] = len(mods)
    print(f"merged {len(mods)} modules in {time.time() - t:.0f} s", flush=True)

    # 3) save
    t = time.time()
    merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    copied = []
    for p in sorted(base_dir.iterdir()):
        if p.is_file() and not WEIGHTS.search(p.name):
            shutil.copy2(p, out / p.name)
            copied.append(p.name)
    names_base, names_out = tensor_names(base_dir), tensor_names(out)
    assert names_out == names_base, (f"tensor names differ from the base: {len(names_out - names_base)} new, "
                                     f"{len(names_base - names_out)} missing, e.g. {sorted(names_out ^ names_base)[:5]}")
    missing = sorted(p.name for p in base_dir.iterdir() if p.is_file() and not (out / p.name).exists())
    assert not [m for m in missing if not WEIGHTS.search(m)], f"base files not in the merged folder: {missing}"
    size = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    info["saved"] = {"seconds": round(time.time() - t, 1), "gb": round(size / 1e9, 2), "tensors": len(names_out),
                     "copied_from_base": copied}
    print(f"saved {size / 1e9:.1f} GB ({len(names_out)} tensors, names = base) + {len(copied)} base files in "
          f"{time.time() - t:.0f} s -> {out}", flush=True)
    del merged, pm, base, w0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4) the saved folder vs base + adapter, and vs the base
    t = time.time()
    m1 = MossAudioModel.from_pretrained(str(out), trust_remote_code=True, dtype="auto", device_map=a.device).eval()
    rb0 = MossAudioModel.from_pretrained(str(base_dir), trust_remote_code=True, dtype="auto", device_map=a.ref_device).eval()
    ref = PeftModel.from_pretrained(rb0, str(adir)).eval()
    rb = ref.get_base_model()                      # the base with the LoRA layers active
    proc = MossAudioProcessor.from_pretrained(str(out), trust_remote_code=True, enable_time_marker=True)
    pad = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    sr = int(proc.config.mel_sr)

    def inputs(model, wav, text):
        raw = Z.load_wav_mono(wav, sr)
        inp = proc(text=Z.moss_chatml("You are a helpful assistant.", text), audios=[raw], return_tensors="pt").to(model.device)
        inp["audio_data"] = inp["audio_data"].to(model.dtype)
        inp["audio_input_mask"] = inp["input_ids"] == proc.audio_token_id
        return inp

    def run(model, wav, text, tokens):
        inp = inputs(model, wav, text)
        with torch.no_grad():
            logits = model(**inp).logits[0, -1].float().cpu()
            g = model.generate(**inp, max_new_tokens=tokens, num_beams=1, use_cache=True, do_sample=False, pad_token_id=pad)
        return logits, proc.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    cos = lambda x, y: float(torch.nn.functional.cosine_similarity(x, y, 0))
    rows = []
    for wav in a.check_wavs:
        for q in CHECK_Q:
            text, tokens = P.QUESTIONS[q]
            lm, am = run(m1, wav, text, tokens)
            lr, ar = run(rb, wav, text, tokens)
            with ref.disable_adapter():
                lb, abase = run(rb, wav, text, tokens)
            r = {"wav": Path(wav).name, "question": q, "cos_merged_vs_adapter": cos(lm, lr),
                 "top1_same": int(lm.argmax()) == int(lr.argmax()), "cos_merged_vs_base": cos(lm, lb),
                 "answer_merged": am, "answer_base_plus_adapter": ar, "answer_base": abase}
            rows.append(r)
            print(f"  {r['wav']} {q}: cos(merged, base+adapter) {r['cos_merged_vs_adapter']:.6f}, top-1 same "
                  f"{r['top1_same']}; cos(merged, base) {r['cos_merged_vs_base']:.6f}\n"
                  f"      merged {am!r} | base+adapter {ar!r} | base {abase!r}", flush=True)
    d_ref = max(1 - r["cos_merged_vs_adapter"] for r in rows)
    d_base = max(1 - r["cos_merged_vs_base"] for r in rows)
    info["functional_check"] = {"rows": rows, "max_1_minus_cos_vs_adapter": d_ref, "max_1_minus_cos_vs_base": d_base,
                                "seconds": round(time.time() - t, 1)}
    assert all(r["cos_merged_vs_adapter"] >= 0.995 and r["top1_same"] for r in rows), \
        "the merged checkpoint does not reproduce base + adapter"
    assert d_base > 1e-4 and d_base > 5 * d_ref, \
        f"the adapter has no visible effect (merged vs base 1-cos {d_base:.2e}, vs base+adapter {d_ref:.2e})"
    info["seconds"] = round(time.time() - t_all, 1)
    json.dump(info, open(out / "merge_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"MERGE OK in {info['seconds']:.0f} s: merged = base + adapter (max 1-cos {d_ref:.1e}); differs from the base "
          f"(max 1-cos {d_base:.1e}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
