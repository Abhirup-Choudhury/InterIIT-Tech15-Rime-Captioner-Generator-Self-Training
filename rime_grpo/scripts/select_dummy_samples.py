#!/usr/bin/env python
"""Pick the 16 dummy dev clips and write data/dummy/samples.jsonl.

Source: the round-1 eval run in results/round1 (500 transformed dev clips) joined with the golden description and
claims in dataset/pipeline.sqlite and the measured segments/pauses in dataset/features.sqlite (original clip).

Note: a dev clip is a *transformed* copy of the original (event inserted, noise added, phone codec, ...). The golden
description describes the original audio, so its timings can be off for the dev WAV. The `measured` field (fresh DSP
on the dev WAV) and `truth` (the known transform) are what the question bank and anchors are written from.

Run:  .venv/bin/python -I scripts/select_dummy_samples.py
"""
import csv
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R1 = ROOT / "results" / "round1"
OUT = ROOT / "data" / "dummy" / "samples.jsonl"
SEED = 1500

# (group, subtype or None for any) per slot; 16 slots, alternating language to get 8 Hindi + 8 Tamil.
SLOTS = [
    ("control", None), ("control", None),
    ("vocal_event", "laughing"), ("vocal_event", "coughing"), ("vocal_event", "sneezing"), ("vocal_event", "breathing"),
    ("sound_event", "dog"), ("sound_event", "door_wood_knock"), ("sound_event", "car_horn"),
    ("noise", "music"), ("noise", "babble"),
    ("room", "strong"), ("room", "moderate"),
    ("phone", "g711_mulaw"), ("phone", "g711_mulaw"),
    ("pitch", None),
]
# Clips where round 1 got gender wrong (results/round1/weak/weak_points.md): forced into their group's slot.
FORCED = [
    "ta_indicvoices_r_70efe840375304f7",   # control, female heard as male
    "ta_indicvoices_r_3921edd058580d70",   # sound_event, female heard as male
    "hi_indicvoices_r_ca5e2640f4ac1b96",   # noise, male heard as female
]


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    csv.field_size_limit(sys.maxsize)
    clips = {r["clip_id"]: r for r in csv.DictReader(open(R1 / "zs_data" / "clips.csv", encoding="utf-8"))}
    prompts = {r["clip_id"]: r for r in load_jsonl(R1 / "zs_data" / "prompts.jsonl")}
    captions = {r["clip_id"]: r for r in load_jsonl(R1 / "final" / "captions_final.jsonl")}

    group, truth, items = {}, {}, defaultdict(list)
    for r in csv.DictReader(open(R1 / "score_final" / "audit.csv", encoding="utf-8")):
        group[r["clip_id"]] = (r["group"], r["subtype"])
        if r["truth"]:
            truth[r["clip_id"]] = json.loads(r["truth"])
    for it in load_jsonl(R1 / "score_final" / "items.jsonl"):
        if it["view"] == "final":
            group.setdefault(it["clip_id"], (it["group"], it["subtype"]))
            items[it["clip_id"]].append({k: it[k] for k in ("item", "axis", "verdict", "note", "evidence")})

    rng = random.Random(SEED)
    pool = sorted(c for c in clips if c in group and c in prompts and c in captions
                  and (R1 / "zs_data" / "wavs" / f"{c}.wav").exists())
    rng.shuffle(pool)

    picked, used_forced = [], set()
    for i, (g, sub) in enumerate(SLOTS):
        want_lang = "hindi" if i % 2 == 0 else "tamil"
        cand = [c for c in FORCED if c not in used_forced and c in pool and group[c][0] == g
                and (sub is None or group[c][1] == sub or g in ("sound_event", "noise"))]
        if cand:
            c = cand[0]
            used_forced.add(c)
        else:
            c = next(c for c in pool if c not in picked and c not in FORCED and group[c][0] == g
                     and (sub is None or group[c][1] == sub) and clips[c]["language"] == want_lang)
        picked.append(c)

    # rebalance to 8/8 if the forced clips skewed the language split: swap non-forced picks of the majority language
    def lang_count():
        n = defaultdict(int)
        for c in picked:
            n[clips[c]["language"]] += 1
        return n
    n = lang_count()
    for i, c in enumerate(picked):
        major = max(n, key=n.get)
        if n[major] <= 8:
            break
        if c in FORCED or clips[c]["language"] != major:
            continue
        minor = "tamil" if major == "hindi" else "hindi"
        g, sub = group[c]
        alt = next((x for x in pool if x not in picked and x not in FORCED and group[x] == (g, sub)
                    and clips[x]["language"] == minor), None)
        if alt:
            picked[i] = alt
            n = lang_count()

    pipe = sqlite3.connect(f"file:{ROOT / 'dataset' / 'pipeline.sqlite'}?mode=ro", uri=True)
    feat = sqlite3.connect(f"file:{ROOT / 'dataset' / 'features.sqlite'}?mode=ro", uri=True)
    feat.row_factory = sqlite3.Row

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for c in picked:
            row = pipe.execute("select status, description, claims_json, describe_flags, problems from status "
                               "where clip_id=?", (c,)).fetchone()
            golden = None
            if row:
                golden = {"status": row[0], "description": row[1],
                          "claims": json.loads(row[2])["claims"] if row[2] else None,
                          "describe_flags": json.loads(row[3]) if row[3] else [],
                          "problems": json.loads(row[4]) if row[4] else []}
            segs = [dict(r) for r in feat.execute("select * from segments where clip_id=? order by idx", (c,))]
            pauses = [dict(r) for r in feat.execute("select * from pauses where clip_id=? order by idx", (c,))]
            p, cap = prompts[c], captions[c]
            rec = {
                "clip_id": c,
                "group": group[c][0], "subtype": group[c][1],
                "language": clips[c]["language"], "source": clips[c]["source"],
                "duration_s": float(clips[c]["wav_s"]),            # the dev WAV (after the transform)
                "original_duration_s": float(clips[c]["duration_s"]),
                "wav": str((R1 / "zs_data" / "wavs" / f"{c}.wav").relative_to(ROOT)),
                "gt_gender": (p.get("gt_meta") or {}).get("gender"),
                "gt_age_range": (p.get("gt_meta") or {}).get("age_range"),
                "transcript": (p.get("gt_meta") or {}).get("transcript_raw"),
                "truth": truth.get(c, {}),                          # the known transform
                "rubric_items": items[c],                           # round-1 rubric verdicts for this clip
                "prompt_describe": p["describe"],                   # 'improved' -> zs_common.round0_system()
                "prompt_user": p["user"],                           # exact user turn, includes MEASURED
                "measured": p["measured"],                          # fresh DSP on the dev WAV
                "golden": golden,                                   # pipeline.sqlite, original clip
                "golden_segments": segs, "golden_pauses": pauses,   # features.sqlite, original clip
                "round1_caption": cap["description"],               # as submitted (MOSS + code-written sentences)
                "round1_moss_text": cap["moss_text"],
                "round1_words": cap["words"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{c:42s} {rec['group']:12s} {rec['subtype']:16s} {rec['language']:6s} "
                  f"{rec['duration_s']:5.1f}s gender={rec['gt_gender']} golden={'yes' if golden and golden['description'] else 'NO'}")
    print(f"wrote {len(picked)} clips -> {OUT.relative_to(ROOT)}; languages: {dict(lang_count())}")


if __name__ == "__main__":
    main()
