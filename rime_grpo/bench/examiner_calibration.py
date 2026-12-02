#!/usr/bin/env python
"""Does the examiner + dummy bank separate good captions from bad ones?

For each of the 16 dummy clips it scores seven captions:
  oracle      statements built from the bank's correct answers and the anchor times (upper bound)
  golden      the golden description from pipeline.sqlite (it describes the ORIGINAL clip, before the transform)
  round1      the real round-1 caption, read in full
  round1_300  the same caption, but the examiner reads only the first 300 words (as the competition scorer does)
  swapped     the round-1 caption of a different clip
  corrupted   statements built from WRONG options, with the anchor times shifted
  minimal     "<Language> speech."

Expected: oracle > round1 >= round1_300 > swapped ~ corrupted, and minimal ~ -0.4 on ESR (mostly "Not given").
It also reports batched vs one-question-per-call agreement, run-to-run determinism, and agreement with the round-1
rubric verdicts on gender and inserted events.

Needs the examiner server (scripts/launch_examiner.sh).
Run:  .venv/bin/python bench/examiner_calibration.py [--layout caption_first] [--base-url http://127.0.0.1:8001/v1]
Output: runs/bench/calibration_<layout>/
"""
import argparse
import asyncio
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.examiner.client import Examiner  # noqa: E402
from rime_grpo.rewards.scorer import RewardScorer, load_jsonl  # noqa: E402
from rime_grpo.utils.timing import PhaseTimer  # noqa: E402

DUMMY = ROOT / "data" / "dummy"
VARIANTS = ["oracle", "golden", "round1", "round1_300", "swapped", "corrupted", "minimal"]


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def oracle_caption(questions, anchors, wrong=False, duration=None) -> str:
    """Fill every cloze passage with the correct option (or, for `wrong`, the next option) and state anchor times."""
    parts = []
    for q in questions:
        letter = q["answer"]
        if wrong:
            letter = "ABCD"[("ABCD".index(letter) + 1) % 4]
        parts.append(q["passage"].replace("[BLANK]", q["options"][letter]))
    shift = (duration or 10.0) * 0.4 if wrong else 0.0
    for a in anchors:
        s, e = a["start"] + shift, a["end"] + shift
        if duration and e > duration:                      # wrap so the shifted time stays inside the clip
            s, e = s - duration, e - duration
            s, e = max(0.0, s), max(0.2, e)
        if a["kind"] == "point":
            parts.append(f"{cap(a['event'])} is at {s:.2f} s.")
        else:
            parts.append(f"{cap(a['event'])} is at {s:.2f}–{e:.2f} s.")
    return " ".join(parts)


async def main_async(args):
    out_dir = ROOT / "runs" / "bench" / (f"calibration_{args.layout}" + (f"_{args.tag}" if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = PhaseTimer(out_dir, script="examiner_calibration", gpus=args.gpus)

    samples = load_jsonl(DUMMY / "samples.jsonl")
    bank = {r["clip_id"]: r["questions"] for r in load_jsonl(DUMMY / "question_bank.jsonl")}
    anchors = {r["clip_id"]: r for r in load_jsonl(DUMMY / "anchors.jsonl")}
    ids = [s["clip_id"] for s in samples]
    by_id = {s["clip_id"]: s for s in samples}

    captions = {}
    for i, s in enumerate(samples):
        c = s["clip_id"]
        other = samples[(i + 5) % len(samples)]            # a clip from a different group
        captions[c] = {
            "oracle": oracle_caption(bank[c], anchors[c]["anchors"]),
            "golden": (s["golden"] or {}).get("description") or "",
            "round1": s["round1_caption"],
            "round1_300": s["round1_caption"],
            "swapped": other["round1_caption"],
            "corrupted": oracle_caption(bank[c], anchors[c]["anchors"], wrong=True, duration=s["duration_s"]),
            "minimal": f"{s['language'].capitalize()} speech.",
        }

    opts = {"style": args.style, "system_suffix": args.system_suffix.replace("\\n", "\n"),
            "chat_template_kwargs": {"enable_thinking": False} if args.no_think else None}
    ex = Examiner(base_url=args.base_url, model=args.model, max_concurrency=args.concurrency, layout=args.layout, **opts)
    full = RewardScorer(bank, anchors, ex, max_caption_words=None)
    cut = RewardScorer(bank, anchors, ex, max_caption_words=300)

    rows = []
    with timer.stage("score_variants", captions=len(ids) * len(VARIANTS)):
        for v in VARIANTS:
            scorer = cut if v == "round1_300" else full
            res = await scorer.score_async(ids, [captions[c][v] for c in ids])
            for r in res:
                rows.append({"variant": v, **r.row(), "detail": r.detail})
    by_var = defaultdict(list)
    for r in rows:
        by_var[r["variant"]].append(r)

    # ---- batched vs per-question, and determinism, on the round-1 captions
    r1 = {r["clip_id"]: r for r in by_var["round1"]}
    ex2 = Examiner(base_url=args.base_url, model=args.model, max_concurrency=args.concurrency, use_cache=False,
                   layout=args.layout, **opts)
    with timer.stage("per_question_and_rerun"):
        single = await asyncio.gather(*(ex2.esr(captions[c]["round1"], bank[c], per_question=True) for c in ids))
        both = await asyncio.gather(*(ex2.score(captions[c]["round1"], bank[c], anchors[c]["anchors"]) for c in ids))
        again, again_t = [b[0] for b in both], [b[1] for b in both]
    same_mode = same_run = n_q = 0
    disagreements = []
    for c, s1, s2 in zip(ids, single, again):
        for q in bank[c]:
            batched = r1[c]["detail"]["esr"][q["qid"]]["pred"]
            n_q += 1
            same_mode += batched == s1.get(q["qid"])
            same_run += batched == s2.get(q["qid"])
            if batched != s1.get(q["qid"]):
                disagreements.append({"clip_id": c, "qid": q["qid"], "dimension": q["dimension"],
                                      "batched": batched, "per_question": s1.get(q["qid"]), "answer": q["answer"]})
    same_t = n_t = 0
    for c, t2 in zip(ids, again_t):
        for a in anchors[c]["anchors"]:
            first = r1[c]["detail"]["ectr"][a["aid"]]["pred"]
            p = t2.get(a["aid"])
            second = None if p is None else (p["start"], p["end"])
            n_t += 1
            # compare on the raw examiner output: both null, or both the same interval (points get expanded later)
            same_t += (first is None) == (second is None) and (
                first is None or abs((first[1] - first[0]) - max(second[1] - second[0], 0.5 * (second[1] == second[0]))) < 1e-6
                or (abs(first[0] - second[0]) < 0.26 and abs(first[1] - second[1]) < 0.26))

    # ---- agreement with the round-1 rubric on gender and inserted events
    rubric = []
    for c in ids:
        verdicts = {x["item"]: x["verdict"] for x in by_id[c]["rubric_items"]}
        for q in bank[c]:
            item = {"gender": "gender"}.get(q["dimension"])
            if q["dimension"] == "event":
                item = "vocal_event" if "vocal_event" in verdicts else "sound_event"
            if item is None or item not in verdicts:
                continue
            d = r1[c]["detail"]["esr"][q["qid"]]
            examiner_says = "stated" if d["pred"] == d["answer"] else ("not_stated" if d["pred"] == "E" else "contradicted")
            rubric.append({"clip_id": c, "item": item, "rubric": verdicts[item], "examiner": examiner_says,
                           "agree": verdicts[item] == examiner_says})

    # ---- ESR split by question kind (heard vs measured) for the round-1 captions
    kind_r = defaultdict(list)
    for c in ids:
        for q in bank[c]:
            kind_r[q["kind"]].append(r1[c]["detail"]["esr"][q["qid"]]["r"])

    mean = lambda xs: round(statistics.fmean(xs), 3) if xs else None  # noqa: E731
    summary = {
        "layout": args.layout,
        "variants": {v: {"reward": mean([r["reward"] for r in by_var[v]]), "esr": mean([r["esr"] for r in by_var[v]]),
                         "ectr": mean([r["ectr"] for r in by_var[v]]), "length": mean([r["length"] for r in by_var[v]]),
                         "words": mean([r["words"] for r in by_var[v]]),
                         "correct": sum(r["esr_correct"] for r in by_var[v]),
                         "abstained": sum(r["esr_abstained"] for r in by_var[v]),
                         "wrong": sum(r["esr_wrong"] for r in by_var[v]),
                         "invalid": sum(r["esr_invalid"] for r in by_var[v]),
                         "questions": sum(r["esr_n"] for r in by_var[v]),
                         "anchors_found": sum(r["ectr_found"] for r in by_var[v]),
                         "anchors": sum(r["ectr_n"] for r in by_var[v])} for v in VARIANTS},
        "ordering_per_clip": {
            "oracle_gt_round1": sum(a["reward"] > b["reward"] for a, b in zip(by_var["oracle"], by_var["round1"])),
            "round1_gt_swapped": sum(a["reward"] > b["reward"] for a, b in zip(by_var["round1"], by_var["swapped"])),
            "round1_gt_corrupted": sum(a["reward"] > b["reward"] for a, b in zip(by_var["round1"], by_var["corrupted"])),
            "round1_gt_minimal": sum(a["reward"] > b["reward"] for a, b in zip(by_var["round1"], by_var["minimal"])),
            "clips": len(ids)},
        "round1_esr_by_kind": {k: {"mean_r": mean(v), "n": len(v)} for k, v in kind_r.items()},
        "batched_vs_per_question_agreement": round(same_mode / n_q, 3),
        "rerun_agreement_esr": round(same_run / n_q, 3),
        "rerun_agreement_ectr": round(same_t / n_t, 3),
        "rubric_agreement": {"agree": sum(x["agree"] for x in rubric), "n": len(rubric)},
        "examiner_stats": ex.stats.as_dict(),
        "examiner_failures": ex.stats.failures + ex2.stats.failures,
    }

    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"summary": summary, "mode_disagreements": disagreements, "rubric_rows": rubric,
               "captions": captions}, open(out_dir / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\nlayout: {args.layout}")
    print(f"{'variant':12s} {'reward':>7s} {'ESR':>7s} {'ECTR':>6s} {'len':>5s} {'words':>6s}   "
          f"{'right':>5s} {'E':>4s} {'wrong':>5s} {'bad':>4s} / {'K':>4s}   anchors found")
    for v in VARIANTS:
        s = summary["variants"][v]
        print(f"{v:12s} {s['reward']:7.3f} {s['esr']:7.3f} {s['ectr']:6.3f} {s['length']:5.2f} {s['words']:6.0f}   "
              f"{s['correct']:5d} {s['abstained']:4d} {s['wrong']:5d} {s['invalid']:4d} / {s['questions']:4d}   "
              f"{s['anchors_found']}/{s['anchors']}")
    print("\nordering per clip:", summary["ordering_per_clip"])
    print("round-1 ESR by question kind:", summary["round1_esr_by_kind"])
    print("batched vs per-question agreement:", summary["batched_vs_per_question_agreement"],
          f"({len(disagreements)} of {n_q} differ)")
    print("re-run agreement: ESR", summary["rerun_agreement_esr"], " ECTR", summary["rerun_agreement_ectr"])
    print("agreement with round-1 rubric (gender, events):", summary["rubric_agreement"])
    for x in rubric:
        if not x["agree"]:
            print("   differs:", x)
    print("examiner failures:", summary["examiner_failures"])
    print(f"written: {out_dir.relative_to(ROOT)}/{{rows.jsonl,summary.json,timing.jsonl}}")
    await ex.close()
    await ex2.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="examiner")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--layout", default="caption_first", choices=["caption_first", "tasks_first", "merged"])
    ap.add_argument("--style", default="plain", choices=["plain", "evidence", "hybrid"])
    ap.add_argument("--tag", default="", help="suffix of the output folder, e.g. the examiner model")
    ap.add_argument("--no-think", action="store_true", help="chat_template_kwargs enable_thinking=False (Qwen3 hybrid)")
    ap.add_argument("--system-suffix", default="", help='appended to the system prompt, e.g. "\\n/no_think"')
    asyncio.run(main_async(ap.parse_args()))
