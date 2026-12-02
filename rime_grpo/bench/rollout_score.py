#!/usr/bin/env python
"""G = 4 vs G = 8, part 2: score the rollouts from bench/rollout_generate.py and compare the two group sizes.

GRPO learns from the differences between the rollouts of one clip: advantage = (reward - group mean) / group std.
A group whose rewards are all equal gives no gradient, and a small group estimates its mean and std badly. So for
each group size this reports

  examiner seconds per step     timed on the groups exactly as generated (16 clips x G captions)
  zero-spread groups            share of groups where every rollout got the same reward
  reward std within a group     how much signal there is
  best - mean                   how far the best rollout is above the group average
  noise of the group mean       std / sqrt(G): the error of the baseline each rollout is compared with
  top-half agreement            does a group of this size rank rollouts like the full pool does

The last four come from resampling: all rollouts of a clip (both group sizes, all repeats) form one pool, and groups
of 4 and of 8 are drawn from it many times. That removes the luck of one particular draw.

Needs the examiner server.   Run:  .venv/bin/python bench/rollout_score.py [--label rollouts]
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

from rime_grpo.examiner.client import Examiner  # noqa: E402
from rime_grpo.rewards.combine import STAGES, combine  # noqa: E402
from rime_grpo.rewards.scorer import RewardScorer, load_jsonl  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

DUMMY = ROOT / "data" / "dummy"
POOL = 21_886 - 472


def pstd(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def resample(pool: dict[str, list[float]], g: int, draws: int, rng: random.Random) -> dict:
    zero = stds = gaps = sems = agree = n = 0
    for clip, rewards in pool.items():
        full_mean = statistics.fmean(rewards)
        for _ in range(draws):
            xs = rng.sample(rewards, g)
            sd = pstd(xs)
            zero += sd < 1e-9
            stds += sd
            gaps += max(xs) - statistics.fmean(xs)
            sems += abs(statistics.fmean(xs) - full_mean)
            # does "above the group mean" agree with "above the clip's pool mean"?
            m = statistics.fmean(xs)
            agree += sum((x > m) == (x > full_mean) for x in xs) / g
            n += 1
    return {"zero_spread_share": round(zero / n, 4), "reward_std_mean": round(stds / n, 4),
            "best_minus_mean": round(gaps / n, 4), "group_mean_error": round(sems / n, 4),
            "sign_agreement_with_pool": round(agree / n, 4)}


async def main_async(args):
    out_dir = ROOT / "runs" / "bench" / args.label
    timer = PhaseTimer(out_dir, script="rollout_score", gpus=1)
    rolls = load_jsonl(out_dir / "rollouts.jsonl")
    ex = Examiner(base_url=args.base_url, model=args.model, max_concurrency=args.concurrency, use_cache=False)
    scorer = RewardScorer.from_files(DUMMY / "question_bank.jsonl", DUMMY / "anchors.jsonl", ex)

    # warm-up so the first timed step does not pay for it
    await scorer.score_async([r["clip_id"] for r in rolls[:16]], [r["text"] for r in rolls[:16]])

    steps = defaultdict(list)
    for r in rolls:
        steps[(r["rep"], r["G"])].append(r)
    timing = []
    for (rep, g), rs in sorted(steps.items()):
        with timer.stage(f"score G={g}", rep=rep, captions=len(rs)) as st:
            t0 = time.perf_counter()
            res = await scorer.score_async([r["clip_id"] for r in rs], [r["text"] for r in rs])
            wall = time.perf_counter() - t0
            st.update({"captions_per_s": round(len(rs) / wall, 2)})
        timing.append({"G": g, "rep": rep, "captions": len(rs), "seconds": round(wall, 2),
                       "captions_per_s": round(len(rs) / wall, 2)})
        for r, s in zip(rs, res):
            r.update(s.row())
            r["detail"] = s.detail
    await ex.close()

    with open(out_dir / "scored.jsonl", "w", encoding="utf-8") as f:
        for r in rolls:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def reward(r, stage):
        return combine(r["esr"], r["ectr"], r["length"], STAGES[stage])

    summary = {"examiner_steps": timing, "captions": len(rolls), "examiner_failures": ex.stats.failures,
               "means": {k: round(statistics.fmean(r[k] for r in rolls), 4) for k in ("reward", "esr", "ectr", "length", "words")}}
    rng = random.Random(1500)
    for stage in ("full", "esr_len"):
        pool = defaultdict(list)
        for r in rolls:
            pool[r["clip_id"]].append(reward(r, stage))
        as_run = {}
        for g in sorted({r["G"] for r in rolls}):
            groups = defaultdict(list)
            for r in rolls:
                if r["G"] == g:
                    groups[(r["rep"], r["clip_id"])].append(reward(r, stage))
            sds = [pstd(v) for v in groups.values()]
            as_run[f"G={g}"] = {"groups": len(sds), "zero_spread_groups": sum(s < 1e-9 for s in sds),
                                "reward_std_mean": round(statistics.fmean(sds), 4)}
        summary[stage] = {"weights": STAGES[stage].__dict__ if hasattr(STAGES[stage], "__dict__") else str(STAGES[stage]),
                          "as_generated": as_run,
                          "resampled": {f"G={g}": resample(pool, g, args.draws, rng) for g in (4, 8)},
                          "pool_size_per_clip": len(next(iter(pool.values())))}
    # which component carries the spread
    comp = {}
    for k in ("esr", "ectr", "length"):
        per_clip = defaultdict(list)
        for r in rolls:
            per_clip[r["clip_id"]].append(r[k])
        comp[k] = {"within_clip_std_mean": round(statistics.fmean(pstd(v) for v in per_clip.values()), 4),
                   "clips_with_no_spread": sum(pstd(v) < 1e-9 for v in per_clip.values()), "clips": len(per_clip)}
    summary["components"] = comp
    json.dump(summary, open(out_dir / "score_summary.json", "w"), indent=1, default=str)

    print(f"\n{len(rolls)} rollouts scored; means: {summary['means']}")
    print("\nexaminer time per step (16 clips x G captions):")
    for t in timing:
        print(f"  G={t['G']} rep {t['rep']}: {t['captions']:4d} captions in {t['seconds']:6.1f} s  ({t['captions_per_s']} captions/s)")
    for stage in ("full", "esr_len"):
        print(f"\nreward = {stage}  (pool of {summary[stage]['pool_size_per_clip']} rollouts per clip, {args.draws} draws per clip)")
        print(f"  {'':5s} {'zero-spread':>11s} {'std in group':>12s} {'best - mean':>11s} {'mean error':>10s} {'sign agree':>10s}")
        for g in (4, 8):
            x = summary[stage]["resampled"][f"G={g}"]
            print(f"  G={g:<3d} {100 * x['zero_spread_share']:10.1f}% {x['reward_std_mean']:12.3f} {x['best_minus_mean']:11.3f} "
                  f"{x['group_mean_error']:10.3f} {100 * x['sign_agreement_with_pool']:9.1f}%")
        print("  as generated:", summary[stage]["as_generated"])
    print("\nspread by component (std over all rollouts of a clip, mean over clips):", comp)
    print(f"written: {out_dir.relative_to(ROOT)}/{{scored.jsonl,score_summary.json}}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="examiner")
    ap.add_argument("--label", default="rollouts")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--draws", type=int, default=2000)
    asyncio.run(main_async(ap.parse_args()))
