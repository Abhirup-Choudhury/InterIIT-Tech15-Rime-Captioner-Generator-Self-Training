#!/usr/bin/env python
"""Compare examiner models on the 256-clip partial-bank sample (data/partial), on real rollouts.

score mode (needs the examiner server; run once per examiner / prompt style):
    .venv/bin/python bench/examiner_compare.py score --tag qwen3_30b
    .venv/bin/python bench/examiner_compare.py score --tag qwen3_14b --no-think [--style hybrid]
    .venv/bin/python bench/examiner_compare.py score --tag nemotron9b --system-suffix '\\n/no_think'
  Captions scored per clip: the 8 round-1-captioner rollouts (bench/rollout_generate.py, runs/bench/
  rollouts_partial256), the golden description (should score near the top: the bank was written from it), a
  minimal caption ("Hindi speech.") and a swapped caption (a rollout of another clip of the same language).
  Output: runs/bench/examiner_compare/<tag>/{scored.jsonl,summary.json}

compare mode (no server):
    .venv/bin/python bench/examiner_compare.py compare --ref qwen3_30b qwen3_14b nemotron9b ...
  What matters for GRPO is not the absolute reward but whether the examiner ranks the rollouts of a clip the same
  way: the advantages. Reported against the reference examiner:
    ESR letters same          share of (caption, question) answers identical
    anchors found / tIoU diff ECTR extraction
    advantage corr            Pearson correlation of within-group advantages (8 rollouts per clip), mean over clips
    advantage sign same       share of rollouts pushed in the same direction (up / down)
    best rollout same         share of clips where both examiners pick the same best rollout
    golden > rollouts etc.    sanity ordering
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

PART = ROOT / "data" / "partial"
OUT = ROOT / "runs" / "bench" / "examiner_compare"


async def score(a):
    out_dir = OUT / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="examiner_compare", gpus=1)
    samples = load_jsonl(PART / "samples.jsonl")
    ids = {s["clip_id"] for s in samples}
    bank = {r["clip_id"]: r["questions"] for r in load_jsonl(PART / "question_bank.jsonl") if r["clip_id"] in ids}
    anchors = {r["clip_id"]: r for r in load_jsonl(PART / "anchors.jsonl") if r["clip_id"] in ids}
    rolls = [r for r in load_jsonl(ROOT / "runs" / "bench" / a.rollouts / "rollouts.jsonl") if r["clip_id"] in ids]
    by_clip = defaultdict(list)
    for r in rolls:
        by_clip[r["clip_id"]].append(r)
    rng = random.Random(7)
    items = []                                    # (clip_id, variant, k, caption)
    for s in samples:
        c = s["clip_id"]
        for r in by_clip[c]:
            items.append((c, "rollout", r["k"], r["text"]))
        items.append((c, "golden", 0, s["golden"]["description"] or ""))
        items.append((c, "minimal", 0, f"{s['language'].capitalize()} speech."))
        other = rng.choice([x for x in samples if x["language"] == s["language"] and x["clip_id"] != c])
        items.append((c, "swapped", 0, by_clip[other["clip_id"]][0]["text"]))

    ex = Examiner(base_url=a.base_url, model="examiner", max_concurrency=a.concurrency, use_cache=False,
                  style=a.style, system_suffix=a.system_suffix.replace("\\n", "\n"),
                  chat_template_kwargs={"enable_thinking": False} if a.no_think else None)
    scorer = RewardScorer(bank, anchors, ex)
    await scorer.score_async([items[0][0]], [items[0][3]])            # warm-up
    with timer.stage("score", captions=len(items)):
        t0 = time.perf_counter()
        res = await scorer.score_async([i[0] for i in items], [i[3] for i in items])
        wall = time.perf_counter() - t0
    await ex.close()
    with open(out_dir / "scored.jsonl", "w", encoding="utf-8") as f:
        for (c, v, k, _), r in zip(items, res):
            f.write(json.dumps({"clip_id": c, "variant": v, "k": k, **r.row(),
                                "letters": {q: d["pred"] for q, d in r.detail["esr"].items()},
                                "tiou": {x: d["tiou"] for x, d in r.detail["ectr"].items()},
                                "found": {x: d["pred"] is not None for x, d in r.detail["ectr"].items()}}) + "\n")
    summary = {"tag": a.tag, "style": a.style, "captions": len(items), "seconds": round(wall, 1),
               "captions_per_s": round(len(items) / wall, 2), "examiner": ex.stats.as_dict(), "failures": ex.stats.failures}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1, default=str)
    print(json.dumps(summary, default=str))


def zscores(xs):
    m, sd = statistics.fmean(xs), statistics.pstdev(xs)
    return [(x - m) / sd if sd > 1e-9 else 0.0 for x in xs]


def pearson(x, y):
    if statistics.pstdev(x) < 1e-9 or statistics.pstdev(y) < 1e-9:
        return None
    return statistics.correlation(x, y)


def compare(a):
    def load(tag):
        rows = load_jsonl(OUT / tag / "scored.jsonl")
        return {(r["clip_id"], r["variant"], r["k"]): r for r in rows}, json.load(open(OUT / tag / "summary.json"))
    ref, ref_sum = load(a.ref)
    anchors = {r["clip_id"]: {x["aid"]: x["event"] for x in r["anchors"]} for r in load_jsonl(PART / "anchors.jsonl")}
    tags = [a.ref] + [t for t in a.tags if t != a.ref]
    table = []
    for tag in tags:
        cur, summ = load(tag)
        reward = lambda r, stage: combine(r["esr"], r["ectr"], r["length"], STAGES[stage])  # noqa: E731
        same = n = found_ref = found_cur = 0
        tdiff = []
        lost = defaultdict(int)
        for key, r in ref.items():
            if key[1] != "rollout" or key not in cur:
                continue
            c = cur[key]
            for q, l in r["letters"].items():
                n += 1
                same += c["letters"].get(q) == l
            for x in r["tiou"]:
                found_ref += r["found"][x]
                found_cur += c["found"].get(x, False)
                tdiff.append(abs(r["tiou"][x] - c["tiou"].get(x, 0.0)))
                if r["found"][x] and not c["found"].get(x, False):
                    lost[anchors[key[0]][x].split()[-1]] += 1
        row = {"examiner": tag, "captions_per_s": summ["captions_per_s"], "failures": summ["failures"],
               "esr_same": round(same / max(n, 1), 4), "anchors_found": found_cur, "anchors_found_ref": found_ref,
               "tiou_abs_diff": round(statistics.fmean(tdiff), 4) if tdiff else None,
               "lost_by_kind": dict(sorted(lost.items(), key=lambda kv: -kv[1])[:5])}
        for stage in ("full", "esr_len"):
            corrs, sign, best, zero = [], [], [], 0
            groups = defaultdict(list)
            for key in cur:
                if key[1] == "rollout":
                    groups[key[0]].append(key)
            for clip, keys in groups.items():
                keys.sort(key=lambda k: k[2])
                rc = [reward(cur[k], stage) for k in keys]
                rr = [reward(ref[k], stage) for k in keys]
                zero += statistics.pstdev(rc) < 1e-9
                p = pearson(rc, rr)
                if p is not None:
                    corrs.append(p)
                zc, zr = zscores(rc), zscores(rr)
                sign += [(x > 0) == (y > 0) for x, y, in zip(zc, zr) if abs(y) > 1e-9]
                best.append(max(range(len(rc)), key=rc.__getitem__) == max(range(len(rr)), key=rr.__getitem__))
            row[stage] = {"adv_corr": round(statistics.fmean(corrs), 3) if corrs else None,
                          "adv_sign_same": round(statistics.fmean(sign), 3) if sign else None,
                          "best_same": round(statistics.fmean(best), 3), "zero_spread_groups": zero,
                          "groups": len(groups)}
        means = {}
        for v in ("rollout", "golden", "minimal", "swapped"):
            xs = [r for k, r in cur.items() if k[1] == v]
            means[v] = {m: round(statistics.fmean(r[m] for r in xs), 3) for m in ("reward", "esr", "ectr")}
        row["means"] = means
        gold_wins = sum(cur[(c, "golden", 0)]["esr"] > statistics.fmean(cur[k]["esr"] for k in ks)
                        for c, ks in groups.items())
        row["golden_esr_above_rollout_mean"] = f"{gold_wins}/{len(groups)}"
        table.append(row)
    json.dump(table, open(OUT / "compare.json", "w"), indent=1)
    print(f"reference: {a.ref}")
    print(f"{'examiner':26s} {'capt/s':>6s} {'fail':>4s} {'ESR same':>8s} {'anchors':>9s} {'|dIoU|':>6s} "
          f"{'adv corr':>8s} {'sign':>5s} {'best':>5s} {'zero':>4s} | {'R roll':>6s} {'R gold':>6s} {'R swap':>6s} {'R min':>6s}")
    for r in table:
        f, m = r["full"], r["means"]
        print(f"{r['examiner']:26s} {r['captions_per_s']:6.2f} {r['failures']:4d} {100 * r['esr_same']:7.1f}% "
              f"{r['anchors_found']:4d}/{r['anchors_found_ref']:<4d} {r['tiou_abs_diff']:6.3f} "
              f"{f['adv_corr']:8.3f} {100 * f['adv_sign_same']:4.0f}% {100 * f['best_same']:4.0f}% {f['zero_spread_groups']:4d} | "
              f"{m['rollout']['reward']:6.3f} {m['golden']['reward']:6.3f} {m['swapped']['reward']:6.3f} {m['minimal']['reward']:6.3f}")
    print("\nESR+length only (stage esr_len):")
    for r in table:
        e = r["esr_len"]
        print(f"  {r['examiner']:26s} adv corr {e['adv_corr']:.3f}  sign {100 * e['adv_sign_same']:.0f}%  "
              f"best {100 * e['best_same']:.0f}%  zero-spread groups {e['zero_spread_groups']}")
    print("\nanchors lost vs reference, by kind:", {r["examiner"]: r["lost_by_kind"] for r in table[1:]})
    print(f"written: {(OUT / 'compare.json').relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--tag", required=True)
    s.add_argument("--rollouts", default="rollouts_partial256")
    s.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    s.add_argument("--concurrency", type=int, default=128)
    s.add_argument("--style", default="plain", choices=["plain", "evidence", "hybrid"])
    s.add_argument("--no-think", action="store_true")
    s.add_argument("--system-suffix", default="")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("tags", nargs="+")
    a = ap.parse_args()
    asyncio.run(score(a)) if a.cmd == "score" else compare(a)
