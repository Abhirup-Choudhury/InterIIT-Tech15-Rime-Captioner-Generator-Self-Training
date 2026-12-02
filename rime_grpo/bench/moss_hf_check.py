#!/usr/bin/env python
"""The plain-PyTorch side of the MOSS check: run models/moss_round1 with the reference MOSS-Audio code
(third_party/MOSS-Audio/src, the classes round 1 used) on the round-1 probe questions, greedy, and compare with
  - the answers round 1 recorded (same code path, their weights)      -> are our rebuilt weights the same model?
  - the answers vLLM gave for our weights (bench/moss_round1_check.py) -> does vLLM agree with plain PyTorch?

It also saves, per request, the prompt token ids and the log-probabilities of the generated tokens, for the
log-prob parity check against vLLM.

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/moss_hf_check.py --every 5
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "MOSS-Audio"))

from rime_grpo.train import moss_compat  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

R1 = ROOT / "results" / "round1"
MAX_TOKENS = {"open_sounds": 80, "music": 3, "voices": 3, "gender": 3, "event_time": 24}
SYSTEM = "You are a helpful assistant."


def chatml(system: str, user: str) -> str:
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def strip_numbers(s: str) -> str:
    return re.sub(r"\d+(?:\.\d+)?", "#", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "moss_round1"))
    ap.add_argument("--label", default="merged")
    ap.add_argument("--every", type=int, default=5, help="use every N-th dev clip")
    ap.add_argument("--vllm-answers", default=str(ROOT / "runs" / "bench" / "moss_round1_check_merged" / "answers.jsonl"))
    a = ap.parse_args()

    import soundfile as sf
    import torch
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor

    out_dir = ROOT / "runs" / "bench" / f"moss_hf_check_{a.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="moss_hf_check", gpus=1)

    rows = [json.loads(line) for line in open(R1 / "ask" / "answers.jsonl", encoding="utf-8")]
    keep = set(sorted({r["clip_id"] for r in rows})[::a.every])
    rows = [r for r in rows if r["clip_id"] in keep]
    vllm = {}
    if Path(a.vllm_answers).is_file():
        for line in open(a.vllm_answers, encoding="utf-8"):
            r = json.loads(line)
            vllm[(r["clip_id"], r["qid"], r["category"])] = r["now"]

    with timer.stage("load_model", model=Path(a.model).name):
        model = MossAudioModel.from_pretrained(a.model, dtype="auto", device_map="cuda:0").eval()
        moss_compat.apply(model)                  # transformers-5 fix, see rime_grpo/train/moss_compat.py
        proc = MossAudioProcessor.from_pretrained(a.model, enable_time_marker=True)
        sr = int(proc.config.mel_sr)
    print(f"loaded {Path(a.model).name}: dtype {model.dtype}, {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B "
          f"parameters, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    per = defaultdict(lambda: {"n": 0, "same_as_round1": 0, "same_as_vllm": 0, "vllm_same_as_round1": 0})
    diffs = []
    t0 = time.perf_counter()
    with timer.stage("generate", requests=len(rows)), open(out_dir / "answers.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            y, s = sf.read(str(R1 / "zs_data" / "wavs" / f"{r['clip_id']}.wav"), dtype="float32", always_2d=True)
            assert s == sr, f"{r['clip_id']}: {s} Hz"
            inp = proc(text=chatml(SYSTEM, r["question"]), audios=[y.mean(axis=1)], return_tensors="pt").to(model.device)
            inp["audio_data"] = inp["audio_data"].to(model.dtype)
            inp["audio_input_mask"] = inp["input_ids"] == proc.audio_token_id
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=MAX_TOKENS[r["qid"]], num_beams=1, use_cache=True,
                                   do_sample=False, output_scores=True, return_dict_in_generate=True)
            n_in = inp["input_ids"].shape[1]
            new = g.sequences[0, n_in:]
            lp = [float(torch.log_softmax(sc[0].float(), -1)[t]) for sc, t in zip(g.scores, new)]
            got = proc.decode(new, skip_special_tokens=True).strip()
            key = (r["clip_id"], r["qid"], r["category"])
            p = per[r["qid"]]
            p["n"] += 1
            p["same_as_round1"] += got == r["answer"]
            p["same_as_vllm"] += got == vllm.get(key)
            p["vllm_same_as_round1"] += vllm.get(key) == r["answer"]
            if got != r["answer"] or got != vllm.get(key):
                diffs.append({"clip_id": r["clip_id"], "qid": r["qid"], "round1": r["answer"], "hf_now": got,
                              "vllm_now": vllm.get(key)})
            f.write(json.dumps({"clip_id": r["clip_id"], "qid": r["qid"], "category": r["category"],
                                "round1": r["answer"], "hf_now": got, "vllm_now": vllm.get(key),
                                "prompt_token_ids": inp["input_ids"][0].tolist(), "token_ids": new.tolist(),
                                "logprobs": [round(x, 5) for x in lp]}, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rows)}  {time.perf_counter() - t0:.0f} s", flush=True)
    wall = time.perf_counter() - t0

    tot = {k: sum(v[k] for v in per.values()) for k in ("n", "same_as_round1", "same_as_vllm", "vllm_same_as_round1")}
    words_only = sum(strip_numbers(d["round1"]) == strip_numbers(d["hf_now"]) and d["round1"] != d["hf_now"] for d in diffs)
    summary = {"model": a.model, "clips": len(keep), **tot, "per_question": dict(per),
               "hf_differs_from_round1_only_in_numbers": words_only,
               "seconds_per_answer": round(wall / len(rows), 3), "torch": torch.__version__}
    json.dump({"summary": summary, "differences": diffs}, open(out_dir / "summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    n = tot["n"]
    print(f"\n{n} answers on {len(keep)} clips, plain PyTorch, {wall / n:.2f} s per answer")
    print(f"  PyTorch now  = round 1 : {tot['same_as_round1']:4d} ({100 * tot['same_as_round1'] / n:.1f}%)")
    print(f"  PyTorch now  = vLLM now: {tot['same_as_vllm']:4d} ({100 * tot['same_as_vllm'] / n:.1f}%)")
    print(f"  vLLM now     = round 1 : {tot['vllm_same_as_round1']:4d} ({100 * tot['vllm_same_as_round1'] / n:.1f}%)")
    for k, v in per.items():
        print(f"  {k:12s} n {v['n']:4d}  hf=r1 {v['same_as_round1']:4d}  hf=vllm {v['same_as_vllm']:4d}  "
              f"vllm=r1 {v['vllm_same_as_round1']:4d}")
    for d in diffs[:10]:
        print("   ", d)
    print(f"written: {out_dir.relative_to(ROOT)}/summary.json")


if __name__ == "__main__":
    main()
