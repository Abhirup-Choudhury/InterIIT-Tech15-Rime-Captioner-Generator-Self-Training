"""The captioner prompt, built exactly as in the round-1 run (audio-only mode, "improved" describe prompt).

Round 1 (results/round1/zs_code: zs_prepare.py, zs_common.py) gives MOSS:
  system  zs_common.round0_system()                the golden describe prompt with the short reference templated
  user    describe_clip.build_describe_prompt()    LANGUAGE, DURATION, "decide by listening", the MEASURED block,
                                                   no transcript
  chatml  zs_common.moss_chatml(system, user)      system turn, user turn with the audio span, assistant header

The round-1 code is imported read-only from results/round1/zs_code; nothing is copied or changed.
Differences from the eval run, both deliberate:
  - language comes from the dataset (round 1 asked MOSS first; it was right on 499 of 500 dev clips)
  - MEASURED comes from the stored golden measure_json with the annotator-tag line removed, which the round-1
    parity check showed to be the same text as a fresh audio-only DSP run on an untransformed clip
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZS_CODE = ROOT / "results" / "round1" / "zs_code"


@lru_cache(maxsize=1)
def _round1():
    if str(ZS_CODE) not in sys.path:
        sys.path.insert(0, str(ZS_CODE))
    import zs_common as Z          # imports describe_clip as Z.dc (stubs openai if it is missing)
    return Z, Z.dc


@lru_cache(maxsize=1)
def system_prompt() -> str:
    Z, _ = _round1()
    return Z.round0_system()


def user_prompt(clip_id: str, language: str, measure_json: str | dict) -> str:
    """`language` as in the dataset ('hindi' / 'tamil'); `measure_json` from features.sqlite measurements."""
    Z, dc = _round1()
    f = Z.f_from_json(measure_json)
    f["transcript_tags"] = []                  # audio-only: no dataset transcript, so no annotator tags
    meta = dc.ClipMeta(clip_id=clip_id, in_manifest=False, language=language.title() if language else None,
                       gender=None, age=None, age_range=None, transcript_raw="")
    _, user = dc.build_describe_prompt(meta, f)
    return user


def chatml(system: str, user: str) -> str:
    Z, _ = _round1()
    return Z.moss_chatml(system, user)


def build(clip_id: str, language: str, measure_json: str | dict) -> dict:
    system, user = system_prompt(), user_prompt(clip_id, language, measure_json)
    return {"system": system, "user": user, "chatml": chatml(system, user)}


def sampling() -> dict:
    """Round-1 sampling settings for MOSS (temperature 0.8, top-p 0.95, top-k 50, max_new_tokens 1400)."""
    Z, _ = _round1()
    return dict(Z.MOSS_GEN)


if __name__ == "__main__":   # parity check against the prompts the round-1 run actually used
    import csv
    import sqlite3
    r1 = ROOT / "results" / "round1" / "zs_data"
    used = {json.loads(line)["clip_id"]: json.loads(line) for line in open(r1 / "prompts.jsonl", encoding="utf-8")}
    same_dsp = [r["clip_id"] for r in csv.DictReader(open(r1 / "clips.csv", encoding="utf-8"))
                if r["measured_identical"] == "True"]
    feat = sqlite3.connect(f"file:{ROOT / 'dataset' / 'features.sqlite'}?mode=ro", uri=True)
    ok = bad = 0
    for cid in same_dsp:
        lang, mj = feat.execute("select c.language, m.measure_json from clips c join measurements m using (clip_id) "
                                "where c.clip_id=?", (cid,)).fetchone()
        mine = user_prompt(cid, lang, mj)
        if mine == used[cid]["user"]:
            ok += 1
        else:
            bad += 1
            if bad <= 2:
                a, b = mine.splitlines(), used[cid]["user"].splitlines()
                print(cid, "differs:", [(x, y) for x, y in zip(a, b) if x != y][:3])
    s = system_prompt()
    print(f"user prompt identical to the round-1 prompt on {ok} of {ok + bad} untransformed dev clips")
    print(f"system prompt: {len(s):,} chars, {len(s.split()):,} words")
