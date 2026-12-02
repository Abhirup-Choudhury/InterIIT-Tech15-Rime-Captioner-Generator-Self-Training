#!/usr/bin/env python
"""Score the 256-clip partial sample (first N clips) with an API examiner through OpenRouter, and compare with the
local 30B FP8 reference (runs/bench/examiner_compare/qwen3_30b).

Modes (prompts in rime_grpo/examiner/prompts.py):
  merged   one call per caption: caption first, then all questions and all events     (2 calls -> 1)
  group    one call per clip: its 8 rollouts as C1..C8, questions and events once     (16 calls -> 1)
           (golden / minimal / swapped captions are scored with `merged`)

Timing: the 8 x N rollouts are sent first, all at once (bounded concurrency), and timed separately: for N = 16 that
is exactly one training step's scoring. Cost: OpenRouter's reported cost per call (usage.include).
Output in runs/bench/examiner_compare/<tag>/ in the format of bench/examiner_compare.py, so
  .venv/bin/python bench/examiner_compare.py compare --ref qwen3_30b <tag>
works on it.

Key: OPENROUTER_API_KEY from .env (never printed). No identifying headers are sent.
Run:  .venv/bin/python bench/examiner_api.py --mode merged --clips 16
"""
import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.examiner import prompts as P  # noqa: E402
from rime_grpo.rewards.combine import STAGES, combine  # noqa: E402
from rime_grpo.rewards.ectr import ectr_reward  # noqa: E402
from rime_grpo.rewards.esr import esr_reward  # noqa: E402
from rime_grpo.rewards.length import count_words, length_reward, truncate_words  # noqa: E402
from rime_grpo.rewards.scorer import load_jsonl  # noqa: E402

PART = ROOT / "data" / "partial"
OUT = ROOT / "runs" / "bench" / "examiner_compare"


def api_key() -> str:
    for line in open(ROOT / ".env", encoding="utf-8"):
        k, _, v = line.strip().partition("=")
        if k.strip() == "OPENROUTER_API_KEY":
            return v.strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not in .env")


def build_items(n_clips):
    """The same captions as bench/examiner_compare.py (same seeded swap), for the first n clips."""
    samples = load_jsonl(PART / "samples.jsonl")
    rolls = defaultdict(list)
    for r in load_jsonl(ROOT / "runs" / "bench" / "rollouts_partial256" / "rollouts.jsonl"):
        rolls[r["clip_id"]].append(r)
    rng = random.Random(7)
    items = []
    for i, s in enumerate(samples):
        c = s["clip_id"]
        other = rng.choice([x for x in samples if x["language"] == s["language"] and x["clip_id"] != c])
        if i >= n_clips:
            continue
        for r in rolls[c]:
            items.append((c, "rollout", r["k"], r["text"]))
        items.append((c, "golden", 0, s["golden"]["description"] or ""))
        items.append((c, "minimal", 0, f"{s['language'].capitalize()} speech."))
        items.append((c, "swapped", 0, rolls[other["clip_id"]][0]["text"]))
    return samples[:n_clips], items


class Api:
    def __init__(self, model, concurrency, reasoning_off=True):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key(), timeout=180,
                                  max_retries=0)
        self.model, self.sem = model, asyncio.Semaphore(concurrency)
        self.extra = {"usage": {"include": True}}
        if reasoning_off:
            self.extra["reasoning"] = {"enabled": False}
        self.calls = self.fail = self.bad_json = 0
        self.tok_in = self.tok_out = self.tok_reason = 0
        self.tok_cached = self.tok_cache_write = 0
        self.cost = 0.0
        self.lat = []
        self.errors = []

    async def call(self, messages, schema, max_tokens):
        for attempt in range(4):
            try:
                async with self.sem:
                    t0 = time.perf_counter()
                    r = await self.client.chat.completions.create(
                        model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens, seed=0,
                        response_format={"type": "json_schema",
                                         "json_schema": {"name": "result", "schema": schema, "strict": True}},
                        extra_body=self.extra)
                    self.lat.append(time.perf_counter() - t0)
                self.calls += 1
                u = r.usage
                if u is not None:
                    self.tok_in += u.prompt_tokens or 0
                    self.tok_out += u.completion_tokens or 0
                    pdet = getattr(u, "prompt_tokens_details", None)
                    if pdet is not None:
                        self.tok_cached += getattr(pdet, "cached_tokens", 0) or 0
                        self.tok_cache_write += (getattr(pdet, "cache_write_tokens", 0)
                                                 or (getattr(pdet, "model_extra", None) or {}).get("cache_write_tokens", 0) or 0)
                    det = getattr(u, "completion_tokens_details", None)
                    self.tok_reason += (getattr(det, "reasoning_tokens", 0) or 0) if det else 0
                    self.cost += float(getattr(u, "cost", 0) or (u.model_extra or {}).get("cost", 0) or 0)
                txt = (r.choices[0].message.content or "").strip()
                if txt.startswith("```"):
                    txt = txt.strip("`").removeprefix("json").strip()
                try:
                    out = json.loads(txt)
                except json.JSONDecodeError:
                    self.bad_json += 1
                    raise
                if isinstance(out, dict):
                    return out
            except Exception as e:  # noqa: BLE001
                self.errors.append(repr(e)[:200])
                await asyncio.sleep(min(2 ** attempt, 8))
        self.fail += 1
        return None


def score_row(clip, variant, k, caption, questions, anch, answers, times):
    letters = answers if isinstance(answers, dict) else {}
    spans = times if isinstance(times, dict) else {}
    e = esr_reward(questions, letters)
    t = ectr_reward(anch["anchors"], spans, anch.get("point_half_width_s", 0.25), anch.get("duration_s"))
    ln = length_reward(caption, 280, 360)
    return {"clip_id": clip, "variant": variant, "k": k,
            "reward": combine(e.reward, t.reward, ln, STAGES["full"]), "esr": e.reward, "ectr": t.reward,
            "length": ln, "words": count_words(caption), "esr_invalid": e.invalid,
            "letters": {q: d["pred"] for q, d in e.per_question.items()},
            "tiou": {x: d["tiou"] for x, d in t.per_anchor.items()},
            "found": {x: d["pred"] is not None for x, d in t.per_anchor.items()}}


async def main_async(a):
    tag = a.tag or f"or_{a.model.split('/')[-1]}_{a.mode}"
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, items = build_items(a.clips)
    ids = {s["clip_id"] for s in samples}
    bank = {r["clip_id"]: r["questions"] for r in load_jsonl(PART / "question_bank.jsonl") if r["clip_id"] in ids}
    anchors = {r["clip_id"]: r for r in load_jsonl(PART / "anchors.jsonl") if r["clip_id"] in ids}
    api = Api(a.model, a.concurrency, reasoning_off=not a.reasoning)

    async def merged_one(c, v, k, cap):
        seen = truncate_words(cap, 300)
        qs, an = bank[c], anchors[c]["anchors"]
        out = await api.call(P.merged_caption_first_messages(seen, qs, an, extra_rules=a.rules), P.merged_schema(qs, an),
                             64 + 16 * len(qs) + 40 * len(an))
        out = out or {}
        return score_row(c, v, k, cap, qs, anchors[c], out.get("answers"), out.get("times"))

    async def group_one(c, rolls):
        qs, an = bank[c], anchors[c]["anchors"]
        caps = [truncate_words(x[3], 300) for x in rolls]
        out = await api.call(P.group_messages(caps, qs, an), P.group_schema(len(caps), qs, an),
                             64 + len(caps) * (24 + 16 * len(qs) + 40 * len(an)))
        out = out or {}
        return [score_row(c, v, k, cap, qs, anchors[c], (out.get(f"C{j + 1}") or {}).get("answers"),
                          (out.get(f"C{j + 1}") or {}).get("times")) for j, (c, v, k, cap) in enumerate(rolls)]

    roll_items = [x for x in items if x[1] == "rollout"]
    extra_items = [x for x in items if x[1] != "rollout"]
    t0 = time.perf_counter()
    if a.mode == "merged":
        rows = await asyncio.gather(*(merged_one(*x) for x in roll_items))
    else:
        by = defaultdict(list)
        for x in roll_items:
            by[x[0]].append(x)
        rows = [r for grp in await asyncio.gather(*(group_one(c, g) for c, g in by.items())) for r in grp]
    t_roll = time.perf_counter() - t0
    calls_roll, cost_roll, in_roll, out_roll = api.calls, api.cost, api.tok_in, api.tok_out
    rows += await asyncio.gather(*(merged_one(*x) for x in extra_items))
    await api.client.close()

    with open(out_dir / "scored.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_roll = len(roll_items)
    lat = sorted(api.lat)
    summary = {
        "tag": tag, "model": a.model, "mode": a.mode, "clips": a.clips, "captions": len(rows),
        "rollouts": n_roll, "rollout_seconds": round(t_roll, 1), "captions_per_s": round(n_roll / t_roll, 2),
        "rollout_calls": calls_roll, "rollout_prompt_tokens": in_roll, "rollout_completion_tokens": out_roll,
        "rollout_cost_usd": round(cost_roll, 5), "cost_per_rollout_usd": round(cost_roll / n_roll, 7),
        "calls": api.calls, "failures": api.fail, "bad_json": api.bad_json, "errors": api.errors[:5],
        "reasoning_tokens": api.tok_reason, "total_cost_usd": round(api.cost, 5),
        "latency_p50_s": round(lat[len(lat) // 2], 2) if lat else None,
        "latency_p95_s": round(lat[int(0.95 * len(lat))], 2) if lat else None,
        "invalid_answers": sum(r["esr_invalid"] for r in rows)}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.7-flash")
    ap.add_argument("--mode", choices=["merged", "group"], default="merged")
    ap.add_argument("--clips", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--reasoning", action="store_true", help="leave the model's reasoning on")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rules", action="store_true", help="add prompts.API_ESR_RULES (nearest value, absence)")
    asyncio.run(main_async(ap.parse_args()))
