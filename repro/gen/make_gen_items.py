#!/usr/bin/env python3
"""The fixed 64 generator-evaluation items, built from the (separately provided) 22k data via loop/data/records.jsonl.

  test64   = loop/data/test64.txt (the loop's held-out clips; 32 Hindi + 32 Tamil): the reported evaluation
  select64 = the first 64 of loop/data/calib200.txt shuffled with seed 9786 (disjoint from test64): model selection

Each item: {item_id (= clip_id), language (hindi|tamil), text (transcript), description (GT description), claims_json}.
claims_json comes from the generator's deterministic rule converter (generator_claims/conv: rules.parse ->
schema.structure, as the shipped DSP stage and the loop use it), so scoring needs no paid convert call.
Writes <out> and prints its sha256.

    rime_grpo/.venv/bin/python repro/gen/make_gen_items.py --split test64 --out reports/items_test64.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GEN = REPO / "generator_map_v2_code"
N = 64


def split_ids(split: str) -> list[str]:
    d = REPO / "loop" / "data"
    if split == "test64":
        ids = (d / "test64.txt").read_text().split()
    elif split == "select64":
        ids = sorted((d / "calib200.txt").read_text().split())
        random.Random(9786).shuffle(ids)
        ids = ids[:N]
        assert not set(ids) & set((d / "test64.txt").read_text().split())
    else:
        raise SystemExit(f"unknown split {split}")
    assert len(ids) == N, (split, len(ids))
    return ids


def claims_for(description: str, text: str, language: str) -> dict:
    for p in (GEN / "generator_eval", GEN / "generator_claims", GEN / "generator_dsp"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if str(REPO / "loop" / ".deps") not in sys.path:
        sys.path.append(str(REPO / "loop" / ".deps"))
    from conv import rules
    from conv.schema import structure
    cj, _problems = structure(description, rules.parse(description), text, language)
    return cj


def from_22k(ids: list[str]) -> dict[str, dict]:
    """Clips outside loop/data/records.jsonl: GT description from dataset_22k (status), transcript + language from
    rime_grpo/dataset/features.sqlite (clips), the same sources loop/dataset.py builds the records from."""
    import sqlite3
    ro = lambda p: sqlite3.connect(f"file:{p}?mode=ro", uri=True)   # noqa: E731
    d22, feat = ro(REPO / "dataset_22k" / "dataset_22k.sqlite"), ro(REPO / "rime_grpo" / "dataset" / "features.sqlite")
    out = {}
    for cid in ids:
        g = d22.execute("select description from status where clip_id = ? and status = 'done'", (cid,)).fetchone()
        f = feat.execute("select transcript, language from clips where clip_id = ?", (cid,)).fetchone()
        if g and f and f[0] and f[0].strip():
            lang = {"hi": "hindi", "ta": "tamil"}.get(f[1], f[1])
            out[cid] = {"clip_id": cid, "language": lang, "transcript": f[0].strip(), "gt_description": g[0]}
    return out


def build(split: str, clips: list[str] | None = None) -> list[dict]:
    recs = {}
    rec_file = REPO / "loop" / "data" / "records.jsonl"      # built by loop/dataset.py (train_combined.sh prepare)
    if rec_file.is_file():
        with open(rec_file, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                recs[r["clip_id"]] = r
    ids = clips if clips is not None else split_ids(split)
    missing = [c for c in ids if c not in recs]
    if missing:
        recs.update(from_22k(missing))
    skipped = [c for c in ids if c not in recs]
    if skipped:
        print(f"skipped {len(skipped)} clips without a GT description or transcript, e.g. {skipped[:3]}",
              file=sys.stderr)
    items = []
    for cid in ids:
        if cid not in recs:
            continue
        r = recs[cid]
        items.append({"item_id": cid, "language": r["language"], "text": r["transcript"],
                      "description": r["gt_description"],
                      "claims_json": claims_for(r["gt_description"], r["transcript"], r["language"])})
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", choices=["test64", "select64"])
    g.add_argument("--clips", help="any clip list (one id per line), e.g. for repro/gen/score_clips.sh")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clips = Path(a.clips).read_text().split() if a.clips else None
    items = build(a.split, clips)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in items), encoding="utf-8")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    langs = {l: sum(i["language"] == l for i in items) for l in ("hindi", "tamil")}
    print(json.dumps({"split": a.split or a.clips, "items": len(items), "languages": langs, "out": str(out), "sha256": h}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
