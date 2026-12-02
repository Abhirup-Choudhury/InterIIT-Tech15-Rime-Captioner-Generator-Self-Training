#!/usr/bin/env python
"""Convert the partial question bank (qa_anchors_partial.zip -> data/qa_partial/qa_anchors_partial.sqlite) to the
project's bank / anchor format, and pick an evaluation sample of N clips with prompt, golden description and audio.

Source format (one JSON per clip in table `samples`):
  questions: [{qid, item_type, question, options {A..E, E = "Info not available"}, answer}]   always 15
  anchors:   [{event, start, end}]                                                             0-27, median 3

Our format (what rime_grpo.rewards / examiner use):
  question_bank.jsonl  {clip_id, questions: [{qid, item_type, passage (= question), options, answer}]}
  anchors.jsonl        {clip_id, duration_s, point_half_width_s, anchors: [{aid, event, start, end, kind}]}
  samples.jsonl        {clip_id, language, source, duration_s, prompt_user, golden, wav}       the N picked clips

The bank for all 6,057 clips is written (minus the round-1 dev clips, kept out of GRPO); the sample is drawn from the
clips that have at least one anchor, balanced by language, seeded.

Run:  .venv/bin/python -I scripts/build_partial_set.py [--n 256] [--seed 256]
"""
import argparse
import json
import random
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.data import prompts as R1P  # noqa: E402
from rime_grpo.data.clips import ClipStore  # noqa: E402

SRC = ROOT / "data" / "qa_partial" / "qa_anchors_partial.sqlite"
OUT = ROOT / "data" / "partial"


def ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=256)
    a = ap.parse_args()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    dev = {json.loads(l)["clip_id"] for l in open(ROOT / "results" / "round1" / "zs_data" / "prompts.jsonl")}
    feat, pipe = ro(ROOT / "dataset" / "features.sqlite"), ro(ROOT / "dataset" / "pipeline.sqlite")
    rows = [json.loads(d) for (d,) in ro(SRC).execute("select data from samples order by clip_id")]
    bank, anchors, skipped_dev = [], {}, 0
    for r in rows:
        cid = r["clip_id"]
        if cid in dev:
            skipped_dev += 1
            continue
        qs = [{"qid": q["qid"], "item_type": q["item_type"], "passage": q["question"], "options": q["options"],
               "answer": q["answer"]} for q in r["questions"]]
        dur = feat.execute("select duration_s from clips where clip_id=?", (cid,)).fetchone()[0]
        an = [{"aid": f"a{i + 1}", "event": x["event"], "start": x["start"], "end": x["end"],
               "kind": "point" if abs(x["end"] - x["start"]) < 1e-9 else "interval"} for i, x in enumerate(r["anchors"])]
        bank.append({"clip_id": cid, "questions": qs})
        anchors[cid] = {"clip_id": cid, "duration_s": dur, "point_half_width_s": 0.25, "anchors": an}
    with open(OUT / "question_bank.jsonl", "w", encoding="utf-8") as f:
        for b in bank:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    with open(OUT / "anchors.jsonl", "w", encoding="utf-8") as f:
        for b in bank:
            f.write(json.dumps(anchors[b["clip_id"]], ensure_ascii=False) + "\n")

    # ---- sample: clips with >= 1 anchor, half Hindi / half Tamil
    meta = {}
    for b in bank:
        cid = b["clip_id"]
        lang, src, dur, mj = feat.execute("select c.language, c.source, c.duration_s, m.measure_json from clips c "
                                          "join measurements m using (clip_id) where c.clip_id=?", (cid,)).fetchone()
        meta[cid] = {"language": lang, "source": src, "duration_s": dur, "measure_json": mj}
    rng = random.Random(a.seed)
    picked = []
    for lang in ("hindi", "tamil"):
        pool = sorted(c for c in meta if meta[c]["language"] == lang and anchors[c]["anchors"])
        picked += rng.sample(pool, a.n // 2)
    store = ClipStore()
    wav_dir = OUT / "wavs"
    store.extract_audio(picked, wav_dir)
    with open(OUT / "samples.jsonl", "w", encoding="utf-8") as f:
        for cid in picked:
            m = meta[cid]
            st, desc = pipe.execute("select status, description from status where clip_id=?", (cid,)).fetchone()
            f.write(json.dumps({"clip_id": cid, "language": m["language"], "source": m["source"],
                                "duration_s": m["duration_s"],
                                "prompt_user": R1P.user_prompt(cid, m["language"], m["measure_json"]),
                                "golden": {"status": st, "description": desc},
                                "wav": str((wav_dir / f"{cid}.flac").relative_to(ROOT))}, ensure_ascii=False) + "\n")
    n_an = [len(anchors[c]["anchors"]) for c in picked]
    print(f"bank: {len(bank)} clips ({skipped_dev} round-1 dev clips left out), "
          f"{sum(not anchors[b['clip_id']]['anchors'] for b in bank)} without anchors")
    print(f"sample: {len(picked)} clips {dict(Counter(meta[c]['language'] for c in picked))}, "
          f"sources {dict(Counter(meta[c]['source'] for c in picked))}, anchors per clip mean {sum(n_an) / len(n_an):.1f}")
    print(f"written: {OUT.relative_to(ROOT)}/{{question_bank,anchors,samples}}.jsonl + wavs/  "
          f"({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
