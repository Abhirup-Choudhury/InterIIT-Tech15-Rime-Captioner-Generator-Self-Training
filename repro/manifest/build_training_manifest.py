#!/usr/bin/env python3
"""The Track 2 training-example manifest: the SOURCE and the LABELER of every training example of the released models.

Rounds (the whole training of this submission is round 0 + round 1):
  round 0            zero-shot public models; no training, no examples.
  round 1, stage 1   independent training: captioner SFT then GRPO (-> c1), generator map v2 (-> g1)
  round 1, stage 2   combined RL (loop/): each model's reward includes the other model's evaluation (-> c2, g2, final)
  round 1, stage 3   upsampling: writes the NEXT round's training list (repro/upsample/; its own manifest); it trains
                     nothing in round 1, so it adds no rows here.

One row per training example (a clip used by one training run). Inputs, all read-only (paths are arguments):
  --train25k    data/train_25k/manifest.csv            generator stage 1: clips, source, language, transcript, description
  --f5-rows     generator_f5/data/f5_v1/rows.jsonl     which train_25k clips were in the TRAIN split (2 % held out)
  --db22k       dataset_22k.sqlite (extracted)         captioner clips: language, source, reference-description version,
                                                       the model that converted each description into claims
  --pool10k     rime_grpo/data/pools/10k/pool.jsonl    GRPO run6k pool (selection re-done with the trainer's own rule)
  --loop-log    loop/runs/alt6k_v2/train_log.jsonl     combined loop: the exact clip ids of every half-step
  --sft-split   the SFT run's split.json               SFT counts (its per-clip list, train_tx/truth.jsonl, is not here)

    python repro/manifest/build_training_manifest.py --train25k ... --f5-rows ... --db22k ... --pool10k ... \
        --loop-log ... --sft-split ... --out manifests/training_examples.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
from collections import Counter
from pathlib import Path

DESCRIBE = ("qwen/qwen3.8-omni-flash describe pipeline (describe_pv {pv}): hears the clip and is given its DSP "
            "measurements; writes the reference description")
TRANSCRIPT = "the source dataset's own transcript"
COLS = ["example_id", "model", "round", "stage", "training_run", "half_step", "clip_id", "language", "audio_source",
        "transcript_labeler", "description_labeler", "target_or_reward_labeler", "in_released_models", "notes"]


def generator_stage1(a, rows: list[dict]) -> None:
    split = {}
    for line in open(a.f5_rows, encoding="utf-8"):
        r = json.loads(line)
        split[r["id"]] = r["split"]
    target = ("control map: rule parser generator_parser3 from the description, each part checked against the clip's "
              "own DSP measurements (Praat; team code, no model); flow-matching target: the clip's own audio")
    n_val = 0
    for m in csv.DictReader(open(a.train25k, encoding="utf-8")):
        s = split.get(m["clip_id"])
        if s != "train":
            n_val += s == "val"
            continue
        rows.append({"example_id": f"g1:{m['clip_id']}", "model": "generator", "round": 1,
                     "stage": "1 (independent training)", "training_run": "f5_v1 (xattn, full) -> ctrl_v1 -> ctrl_v2",
                     "half_step": "", "clip_id": m["clip_id"], "language": m["language"],
                     "audio_source": f"{m['source']} (real recording)", "transcript_labeler": TRANSCRIPT,
                     "description_labeler": DESCRIBE.format(pv="4f0996ab34d3"), "target_or_reward_labeler": target,
                     "in_released_models": "g1;g2", "notes": ""})
    print(f"generator stage 1: {sum(r['model'] == 'generator' for r in rows)} train clips ({n_val} val clips not trained)")


def captioner_sft(a, rows: list[dict]) -> None:
    s = json.load(open(a.sft_split, encoding="utf-8"))
    rows.append({"example_id": "c1-sft:ALL", "model": "captioner", "round": 1, "stage": "1 (independent training)",
                 "training_run": "SFT (captioner_sft_round1.ipynb, round-1 LoRA)", "half_step": "", "clip_id": "",
                 "language": "hi;ta", "audio_source": "notebook-07 training set train_tx (truth.jsonl sha256 "
                 "a362d00e59b146ed485fc00aec9e2faf5c78b3c7b4d45028ba1884614062367f)",
                 "transcript_labeler": TRANSCRIPT, "description_labeler": "notebook-07 targets (see notes)",
                 "target_or_reward_labeler": "supervised targets of train_tx/truth.jsonl",
                 "in_released_models": "c1;c2",
                 "notes": (f"AGGREGATE ROW: {s['n_train']} training examples ({s['train_short']} short + "
                           f"{s['train_full']} full) on {s['train_clips']} clips from {s['speakers']} speakers; "
                           f"{s['n_val']} validation examples on {len(s['heldout_clips'])} held-out clips. The per-clip "
                           "list (train_tx/truth.jsonl) is not in this repository.")})


def captioner_grpo(a, db: dict, rows: list[dict]) -> None:
    pool = [json.loads(line) for line in open(a.pool10k, encoding="utf-8")]
    rng = random.Random(1234)                     # rime_grpo/rime_grpo/train/data.py: select(), seed 1234, limit 6000
    rng.shuffle(pool)                             # (require_anchors false; the 10k eval clips come from outside it)
    train = pool[:6000]
    idx = list(range(len(train)))                 # loop.py plan_steps(): 16 clips per step, epoch 0 shuffled with
    random.Random(1234 * 1000 + 0).shuffle(idx)   # Random(seed * 1000 + epoch); step s uses idx[16(s-1):16s]
    step_of = {train[i]["clip_id"]: n // 16 + 1 for n, i in enumerate(idx)}
    for c in train:
        cid = c["clip_id"]
        st = step_of[cid]
        rows.append({"example_id": f"c1-grpo:{cid}", "model": "captioner", "round": 1,
                     "stage": "1 (independent training)", "training_run": "GRPO rime_grpo/runs/run6k",
                     "half_step": f"step {st}", "clip_id": cid, "language": db.get(cid, {}).get("language", ""),
                     "audio_source": f"{db.get(cid, {}).get('source', '?')} (real recording)",
                     "transcript_labeler": TRANSCRIPT,
                     "description_labeler": DESCRIBE.format(pv=db.get(cid, {}).get("describe_pv", "?")),
                     "target_or_reward_labeler": ("reward: QA examiner qwen/qwen3.7-flash answering the clip's questions "
                                                  "of the QA-anchor bank from the caption (ESR), anchor timing (ECTR), "
                                                  "length; the QA bank is provided data built outside this repository"),
                     "in_released_models": "c1;c2" if st <= 200 else "none (c1 merges adapter_step200: steps 1-200)",
                     "notes": "" if cid in db else "clip not in dataset_22k"})
    print(f"captioner GRPO: {len(train)} clips")


def loop_rows(a, db: dict, rows: list[dict]) -> None:
    log = [json.loads(line) for line in open(a.loop_log, encoding="utf-8")]
    seen = Counter()
    for r in log:
        hs, phase = int(r["step"]), r["phase"]
        for cid in r["clip_ids"]:
            d = db.get(cid, {})
            claims = d.get("model") or "?"
            if phase == "P1":
                model, rel = "captioner", ("c2" if hs <= 40 else "none (after c2's checkpoint, half-step 40)")
                tgt = (f"reward 0.6 claim + 0.4 audio round trip + 0.2 length: the reference description's claims "
                       f"({claims} converter, dataset_22k) and DSP-measured truth (team code); the caption's claims by "
                       "converter qwen/qwen3.7-flash; the round trip renders the caption with the frozen generator")
                audio = f"{d.get('source', '?')} (real recording)"
            else:
                model, rel = "generator", ("g2" if hs <= 20 else "none (after g2's checkpoint, half-step 20)")
                tgt = ("reward (GROW-RL): DSP relevance 0.5 (team code), facts heard by the frozen captioner + converter "
                       "qwen/qwen3.7-flash 0.2, voice spread (ECAPA) 0.2; CER gate (IndicConformer); dead-pause penalty")
                audio = ("the generator's own rollouts (4 samples) for this clip's transcript + reference description "
                         f"(clip from {d.get('source', '?')})")
            seen[(model, cid)] += 1
            rows.append({"example_id": f"loop-{phase}:{hs}:{cid}", "model": model, "round": 1,
                         "stage": "2 (combined RL, loop/)", "training_run": "loop/runs/alt6k_v2", "half_step": hs,
                         "clip_id": cid, "language": d.get("language", ""), "audio_source": audio,
                         "transcript_labeler": TRANSCRIPT,
                         "description_labeler": DESCRIBE.format(pv=d.get("describe_pv", "?")),
                         "target_or_reward_labeler": tgt, "in_released_models": rel,
                         "notes": "" if cid in db else "clip not in dataset_22k"})
    print(f"combined loop: {sum(1 for r in log if r['phase'] == 'P1')} captioner half-steps, "
          f"{sum(1 for r in log if r['phase'] == 'P2')} generator half-steps, {len(seen)} (model, clip) pairs")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("train25k", "f5_rows", "db22k", "pool10k", "loop_log", "sft_split", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True, dest=k)
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{a.db22k}?mode=ro", uri=True)
    db = {cid: {"language": lang, "source": src, "describe_pv": pv, "model": model}
          for cid, lang, src, pv, model in con.execute("select clip_id, language, source, describe_pv, model from status")}
    rows: list[dict] = []
    generator_stage1(a, rows)
    captioner_sft(a, rows)
    captioner_grpo(a, db, rows)
    loop_rows(a, db, rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    print(Counter((r["model"], r["stage"]) for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
