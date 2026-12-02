#!/usr/bin/env python
"""Iterate on the API examiner prompt (rime_grpo/examiner/api_prompts.py) on a few clips of the partial sample.

Per clip it scores, one call per caption (OpenRouter):
  golden   the golden description (the question bank was written from it -> should be marked correct)
  rollout  the 8 round-1 captioner rollouts already sampled (runs/bench/rollouts_partial256), i.e. one GRPO group
  swapped  a rollout of another clip of the same language (leniency check: should score low)
  minimal  "<Language> speech." (leniency check: should be all E)

Reports golden correct / E / wrong by question type, the same for rollouts, ECTR, the leniency checks, cost and time
per clip (per GRPO group of 8 rollouts), and writes every golden miss with the model's evidence to misses.jsonl.

Run:  .venv/bin/python bench/api_prompt_eval.py --version v1 --start 0 --clips 8
"""
import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from examiner_api import Api, score_row  # noqa: E402
from rime_grpo.examiner import api_prompts as AP  # noqa: E402
from rime_grpo.rewards.length import truncate_words  # noqa: E402
from rime_grpo.rewards.scorer import load_jsonl  # noqa: E402

PART = ROOT / "data" / "partial"


def pct(c: Counter):
    n = sum(c.values()) or 1
    return {k: round(100 * c[k] / n, 1) for k in ("correct", "E", "wrong")} | {"n": sum(c.values())}


async def main_async(a):
    out_dir = ROOT / "runs" / "bench" / "api_prompt" / f"{a.version}_{a.start}-{a.start + a.clips - 1}{a.suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_jsonl(PART / "samples.jsonl")
    rolls = defaultdict(list)
    for r in load_jsonl(ROOT / "runs" / "bench" / "rollouts_partial256" / "rollouts.jsonl"):
        rolls[r["clip_id"]].append(r)
    rng = random.Random(7)
    items = []
    for i, s in enumerate(samples):
        other = rng.choice([x for x in samples if x["language"] == s["language"] and x["clip_id"] != s["clip_id"]])
        if not a.start <= i < a.start + a.clips:
            continue
        c = s["clip_id"]
        items.append((c, "golden", 0, s["golden"]["description"] or ""))
        for r in rolls[c]:
            items.append((c, "rollout", r["k"], r["text"]))
        items.append((c, "swapped", 0, rolls[other["clip_id"]][0]["text"]))
        items.append((c, "minimal", 0, f"{s['language'].capitalize()} speech."))
    clips = sorted({x[0] for x in items})
    bank = {r["clip_id"]: r["questions"] for r in load_jsonl(PART / "question_bank.jsonl") if r["clip_id"] in clips}
    anchors = {r["clip_id"]: r for r in load_jsonl(PART / "anchors.jsonl") if r["clip_id"] in clips}
    api = Api(a.model, a.concurrency, reasoning_off=not a.reasoning)
    if a.reasoning:
        api.extra["reasoning"] = {"effort": a.reasoning}

    async def one(c, v, k, cap):
        qs, an = bank[c], anchors[c]["anchors"]
        c0, n0 = api.cost, api.calls
        out = await api.call(AP.messages(truncate_words(cap, 300), qs, an, a.version, cache=a.cache),
                             AP.schema(qs, an), a.max_tokens)
        out = out or {}
        row = score_row(c, v, k, cap, qs, anchors[c], out.get("answers"), out.get("times"))
        row["evidence"] = out.get("evidence") or {}
        return row

    t0 = time.perf_counter()
    if a.cache:            # write the cache once before the parallel burst, else every first-wave call writes it
        rows = [await one(*items[0])]
        rows += await asyncio.gather(*(one(*x) for x in items[1:]))
    else:
        rows = await asyncio.gather(*(one(*x) for x in items))
    wall = time.perf_counter() - t0
    await api.client.close()

    qmap = {c: {q["qid"]: q for q in bank[c]} for c in clips}
    dist = defaultdict(Counter)
    by_type = defaultdict(Counter)
    misses = []
    for r in rows:
        for qid, l in r["letters"].items():
            q = qmap[r["clip_id"]][qid]
            o = "correct" if l == q["answer"] else "E" if l == "E" else "wrong"
            dist[r["variant"]][o] += 1
            if r["variant"] == "golden":
                by_type[q["item_type"]][o] += 1
                if o != "correct":
                    misses.append({"clip_id": r["clip_id"], "qid": qid, "type": q["item_type"],
                                   "question": q["passage"], "options": q["options"], "key": q["answer"],
                                   "chosen": l, "evidence": r["evidence"].get(qid, "")})
    with open(out_dir / "scored.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "misses.jsonl", "w", encoding="utf-8") as f:
        for m in misses:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    roll = [r for r in rows if r["variant"] == "rollout"]
    gold = [r for r in rows if r["variant"] == "golden"]
    n_roll = len(roll)
    # cost: the share of calls that are rollouts (all calls are similar size), per clip = per group of 8 rollouts
    cost_per_caption = api.cost / max(api.calls, 1)
    summary = {
        "version": a.version, "model": a.model, "clips": len(clips), "calls": api.calls, "failures": api.fail,
        "bad_json": api.bad_json, "errors": api.errors[:3],
        "golden": pct(dist["golden"]), "rollout": pct(dist["rollout"]),
        "swapped_esr": round(statistics.fmean(r["esr"] for r in rows if r["variant"] == "swapped"), 3),
        "minimal_esr": round(statistics.fmean(r["esr"] for r in rows if r["variant"] == "minimal"), 3),
        "golden_esr": round(statistics.fmean(r["esr"] for r in gold), 3),
        "rollout_esr": round(statistics.fmean(r["esr"] for r in roll), 3),
        "rollout_ectr": round(statistics.fmean(r["ectr"] for r in roll), 3),
        "rollout_anchors_found": f"{sum(sum(r['found'].values()) for r in roll)}/{sum(len(r['found']) for r in roll)}",
        "within_group_reward_std": round(statistics.fmean(
            statistics.pstdev([r["reward"] for r in roll if r["clip_id"] == c]) for c in clips), 4),
        "golden_by_type": {k: pct(v) for k, v in sorted(by_type.items(), key=lambda kv: -sum(kv[1].values()))},
        "tokens_in_per_call": round(api.tok_in / max(api.calls, 1)),
        "tokens_out_per_call": round(api.tok_out / max(api.calls, 1)),
        "reasoning_tokens": api.tok_reason, "cached_tokens": api.tok_cached,
        "cache_write_tokens": api.tok_cache_write,
        "cached_share_of_input": round(api.tok_cached / max(api.tok_in, 1), 3),
        "cost_usd_total": round(api.cost, 5), "cost_usd_per_caption": round(cost_per_caption, 7),
        "cost_usd_per_clip_group_of_8": round(8 * cost_per_caption, 6),
        "wall_s": round(wall, 1), "captions": len(rows),
        "latency_p50_s": round(sorted(api.lat)[len(api.lat) // 2], 2),
        "latency_p95_s": round(sorted(api.lat)[int(0.95 * len(api.lat))], 2)}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "golden_by_type"}))
    print("golden by type:", {k: f"{v['correct']}% ok / {v['E']}% E / {v['wrong']}% wrong (n {v['n']})"
                              for k, v in summary["golden_by_type"].items()})
    print(f"misses: {len(misses)} -> {out_dir.relative_to(ROOT)}/misses.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--model", default="qwen/qwen3.7-flash")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--reasoning", default="", help="reasoning effort (low/medium/high); default off")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--cache", action="store_true", help="explicit caching of the static system prompt")
    asyncio.run(main_async(ap.parse_args()))
