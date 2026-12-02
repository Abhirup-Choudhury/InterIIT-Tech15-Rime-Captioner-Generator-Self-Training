#!/usr/bin/env python
"""Is models/moss_round1 the round-1 captioner, and does vLLM run it the way plain PyTorch did?

Round 1 asked its merged model 2,180 short questions about the 500 dev clips with greedy decoding in plain
Hugging Face PyTorch (results/round1/ask/answers.jsonl: open_sounds, music, voices, gender, event_time). This script
asks the same questions through vLLM (greedy, same ChatML, same WAVs) and counts identical answers.

A high match rate shows both things at once: the rebuilt weights behave like the round-1 checkpoint, and vLLM's
MOSS-Audio implementation (its own audio front end, time markers, DeepStack injection) agrees with the reference
code. Run it on the base model as a control: the base answers differently ("man" instead of "Man.", "none" where
round 1 names the inserted sound).

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/moss_round1_check.py --label merged
      CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/moss_round1_check.py --label base \
          --model models/moss-audio-8b-instruct --clips 100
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

from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

R1 = ROOT / "results" / "round1"
MAX_TOKENS = {"open_sounds": 80, "music": 3, "voices": 3, "gender": 3, "event_time": 24}   # round-1 probe.QUESTIONS
SYSTEM = "You are a helpful assistant."


def chatml(system: str, user: str) -> str:      # same string as round-1 zs_common.moss_chatml
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def times(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "moss_round1"))
    ap.add_argument("--label", default="merged")
    ap.add_argument("--clips", type=int, default=0, help="only the first N clips (0 = all 500)")
    ap.add_argument("--util", type=float, default=0.60)
    a = ap.parse_args()

    import soundfile as sf
    from vllm import LLM, SamplingParams

    out_dir = ROOT / "runs" / "bench" / f"moss_round1_check_{a.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="moss_round1_check", gpus=1)

    rows = [json.loads(line) for line in open(R1 / "ask" / "answers.jsonl", encoding="utf-8")]
    if a.clips:
        keep = set(sorted({r["clip_id"] for r in rows})[:a.clips])
        rows = [r for r in rows if r["clip_id"] in keep]

    with timer.stage("load_model", model=Path(a.model).name):
        llm = LLM(model=a.model, gpu_memory_utilization=a.util, max_model_len=4096, max_num_seqs=64,
                  limit_mm_per_prompt={"audio": 1}, seed=0,
                  trust_remote_code=True)   # the checkpoint's own configuration_moss_audio.py (config class only)

    with timer.stage("load_audio", clips=len({r["clip_id"] for r in rows})):
        audio = {}
        for cid in {r["clip_id"] for r in rows}:
            y, sr = sf.read(str(R1 / "zs_data" / "wavs" / f"{cid}.wav"), dtype="float32", always_2d=True)
            audio[cid] = (y.mean(axis=1), sr)

    prompts = [{"prompt": chatml(SYSTEM, r["question"]), "multi_modal_data": {"audio": audio[r["clip_id"]]}}
               for r in rows]
    params = [SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[r["qid"]], skip_special_tokens=True)
              for r in rows]
    with timer.stage("generate", requests=len(rows)) as st:
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params)
        wall = time.perf_counter() - t0
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        n_in = sum(len(o.prompt_token_ids or []) for o in outs)
        st.update({"prompt_tokens": n_in, "output_tokens": n_out, "requests_per_s": round(len(rows) / wall, 1)})

    per = defaultdict(lambda: {"n": 0, "same": 0})
    diffs, time_err = [], []
    with open(out_dir / "answers.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            got = o.outputs[0].text.strip()
            same = got == r["answer"]
            per[r["qid"]]["n"] += 1
            per[r["qid"]]["same"] += same
            if not same:
                diffs.append({"clip_id": r["clip_id"], "qid": r["qid"], "round1": r["answer"], "now": got})
                if r["qid"] in ("open_sounds", "event_time"):
                    t1, t2 = times(r["answer"]), times(got)
                    if t1 and len(t1) == len(t2):
                        time_err.append(max(abs(x - y) for x, y in zip(t1, t2)))
            f.write(json.dumps({"clip_id": r["clip_id"], "qid": r["qid"], "category": r["category"],
                                "round1": r["answer"], "now": got, "same": same}, ensure_ascii=False) + "\n")

    total = sum(v["n"] for v in per.values())
    same = sum(v["same"] for v in per.values())
    summary = {"model": a.model, "label": a.label, "requests": total, "identical": same,
               "identical_share": round(same / total, 4),
               "per_question": {k: {**v, "share": round(v["same"] / v["n"], 4)} for k, v in per.items()},
               "differing_answers_with_same_number_of_times": len(time_err),
               "max_time_difference_s_in_those": round(max(time_err), 2) if time_err else None,
               "generate_seconds": round(wall, 1), "prompt_tokens": n_in, "output_tokens": n_out}
    json.dump({"summary": summary, "differences": diffs}, open(out_dir / "summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n{a.label}: {same} of {total} answers identical to round 1 ({100 * same / total:.1f}%)")
    for k, v in per.items():
        print(f"  {k:12s} {v['same']:4d} / {v['n']:4d}  ({100 * v['same'] / v['n']:.1f}%)")
    for d in diffs[:12]:
        print("   differs:", d)
    print(f"generate: {wall:.1f} s for {total} requests; written: {out_dir.relative_to(ROOT)}/summary.json")


if __name__ == "__main__":
    main()
