#!/usr/bin/env python
"""G = 4 vs G = 8, part 1: generate rollouts with the round-1 captioner through vLLM and time it.

For the 16 dummy clips (the only clips with a question bank so far) it builds the exact round-1 prompt (system +
user with the MEASURED block; the user turn is checked against results/round1/zs_data/prompts.jsonl) and samples
captions with the round-1 settings (temperature 0.8, top-p 0.95, top-k 50). Each "step" is one generate call for
`--prompts` clips x G
rollouts, the unit a GRPO step would run:

    step configs timed:  G = 4 and G = 8, `--repeats` times each, different seeds

All captions are saved (runs/bench/rollouts/rollouts.jsonl) for part 2, bench/rollout_score.py, which scores them
with the examiner and compares G = 4 with G = 8. Generation and scoring are separate scripts so they can run one
after the other on a single GPU.

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/rollout_generate.py [--repeats 2] [--max-tokens 1400]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.data import prompts as R1P  # noqa: E402
from rime_grpo.rewards.length import count_words  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

R1 = ROOT / "results" / "round1"


def chatml(system: str, user: str) -> str:      # same string as round-1 zs_common.moss_chatml
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "moss_round1"))
    ap.add_argument("--label", default="rollouts")
    ap.add_argument("--samples", default=str(ROOT / "data" / "dummy" / "samples.jsonl"),
                    help="clips to use (data/partial/samples.jsonl for the 256-clip set)")
    ap.add_argument("--groups", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=16, help="clips per step")
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--util", type=float, default=0.90)
    ap.add_argument("--max-seqs", type=int, default=128)
    a = ap.parse_args()

    import soundfile as sf
    from vllm import LLM, SamplingParams

    out_dir = ROOT / "runs" / "bench" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="rollout_generate", gpus=1)

    samples = [json.loads(line) for line in open(a.samples, encoding="utf-8")]
    used = {}
    for line in open(R1 / "zs_data" / "prompts.jsonl", encoding="utf-8"):
        r = json.loads(line)
        used[r["clip_id"]] = r
    system = R1P.system_prompt()                  # round-1 zs_common.round0_system()
    prompts = []
    for s in samples:
        if s["clip_id"] in used:                  # round-1 dev clip: the prompt must be the one round 1 used
            assert used[s["clip_id"]]["user"] == s["prompt_user"], s["clip_id"]
        y, sr = sf.read(str(ROOT / s["wav"]), dtype="float32", always_2d=True)
        prompts.append({"prompt": chatml(system, s["prompt_user"]), "multi_modal_data": {"audio": (y.mean(axis=1), sr)}})

    with timer.stage("load_model", model=Path(a.model).name):
        llm = LLM(model=a.model, gpu_memory_utilization=a.util, max_model_len=8192, max_num_seqs=a.max_seqs,
                  limit_mm_per_prompt={"audio": 1}, seed=0, enable_prefix_caching=True,
                  trust_remote_code=True)   # the checkpoint's own configuration_moss_audio.py (config class only)

    # warm-up: one short generation per prompt (also fills the prefix cache with the shared system prompt)
    with timer.stage("warmup"):
        llm.generate(prompts, SamplingParams(temperature=0.8, top_p=0.95, top_k=50, max_tokens=16, seed=1))

    rows, steps = [], []
    chunks = [(i, prompts[i:i + a.prompts], samples[i:i + a.prompts]) for i in range(0, len(prompts), a.prompts)]
    for rep in range(a.repeats):
      for ci, cprompts, csamples in chunks:
        for g in a.groups:
            sp = SamplingParams(n=g, temperature=0.8, top_p=0.95, top_k=50, max_tokens=a.max_tokens,
                                seed=1000 * (rep + 1) + g + 7 * ci, skip_special_tokens=True)
            with timer.stage(f"generate G={g}", rep=rep, prompts=len(cprompts), completions=len(cprompts) * g) as st:
                t0 = time.perf_counter()
                outs = llm.generate(cprompts, sp)
                wall = time.perf_counter() - t0
                n_out = [len(c.token_ids) for o in outs for c in o.outputs]
                n_in = [len(o.prompt_token_ids or []) for o in outs]
                words = [count_words(c.text) for o in outs for c in o.outputs]
                cut = sum(c.finish_reason == "length" for o in outs for c in o.outputs)
                step = {"G": g, "rep": rep, "chunk": ci, "prompts": len(cprompts), "completions": len(n_out),
                        "seconds": round(wall, 2), "seconds_per_prompt": round(wall / len(cprompts), 2),
                        "output_tokens": sum(n_out), "output_tok_per_s": round(sum(n_out) / wall),
                        "prompt_tokens_mean": round(statistics.fmean(n_in)), "output_tokens_mean": round(statistics.fmean(n_out)),
                        "output_tokens_max": max(n_out), "words_median": statistics.median(words),
                        "hit_max_tokens": cut}
                st.update(step)
            steps.append(step)
            print(json.dumps(step), flush=True)
            for s, o in zip(csamples, outs):
                for k, c in enumerate(o.outputs):
                    rows.append({"clip_id": s["clip_id"], "G": g, "rep": rep, "k": k, "text": c.text.strip(),
                                 "tokens": len(c.token_ids), "words": count_words(c.text),
                                 "finish_reason": c.finish_reason})

    with open(out_dir / "rollouts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"model": a.model, "max_tokens": a.max_tokens, "max_num_seqs": a.max_seqs, "steps": steps}
    for g in a.groups:
        xs = [s for s in steps if s["G"] == g]
        summary[f"G={g}"] = {"seconds_per_step_mean": round(statistics.fmean(s["seconds"] for s in xs), 2),
                             "seconds_per_prompt_mean": round(statistics.fmean(s["seconds_per_prompt"] for s in xs), 2),
                             "output_tok_per_s_mean": round(statistics.fmean(s["output_tok_per_s"] for s in xs))}
    json.dump(summary, open(out_dir / "generate_summary.json", "w"), indent=1)
    print(f"\n{'G':>2s} {'rep':>3s} {'compl.':>6s} {'seconds':>8s} {'s/prompt':>8s} {'out tok/s':>9s} {'tok mean':>8s} "
          f"{'tok max':>7s} {'words med':>9s} {'cut':>3s}")
    for s in steps:
        print(f"{s['G']:2d} {s['rep']:3d} {s['completions']:6d} {s['seconds']:8.1f} {s['seconds_per_prompt']:8.2f} "
              f"{s['output_tok_per_s']:9d} {s['output_tokens_mean']:8d} {s['output_tokens_max']:7d} "
              f"{s['words_median']:9.0f} {s['hit_max_tokens']:3d}")
    print(f"written: {out_dir.relative_to(ROOT)}/{{rollouts.jsonl,generate_summary.json,timing.jsonl}}")


if __name__ == "__main__":
    main()
