"""Measurements of every clip's real audio, computed once (describe_clip.analyse, CPU) and cached: the phase-1
audio round trip compares each rendering with these.   -> loop/data/gt_measure.jsonl"""
from __future__ import annotations

import json
from pathlib import Path

import audio_worker as AW
from dataset import OUT, load_records

PATH = OUT / "gt_measure.jsonl"


def build(workers: int = 48) -> int:
    recs = load_records()
    have = set(load()) if PATH.is_file() else set()
    todo = [r for r in recs if r["clip_id"] not in have]
    if todo:
        root = Path(__file__).resolve().parent.parent
        pool = AW.make_pool(workers)
        futs = [(r["clip_id"], pool.submit(AW.measure_file, str(root / r["wav"]), r["transcript"])) for r in todo]
        with open(PATH, "a", encoding="utf-8") as f:
            for cid, fut in futs:
                f.write(json.dumps({"clip_id": cid, "measure": fut.result()}, ensure_ascii=False) + "\n")
        pool.shutdown()
    return len(todo)


def load(ids=None) -> dict:
    keep = set(ids) if ids is not None else None
    out = {}
    with open(PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if keep is None or r["clip_id"] in keep:
                out[r["clip_id"]] = r["measure"]
    return out


if __name__ == "__main__":
    print("measured now:", build())
