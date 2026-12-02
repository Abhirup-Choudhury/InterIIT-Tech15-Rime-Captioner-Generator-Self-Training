"""Test B data (any env): for every training clip of generator_f5's mel cache, a DIFFERENT clip of the same speaker
(train_25k manifest: language + source + speaker_id) to put in front as the audio prompt. Partners: train split,
seconds in [min_s, max_s], chosen by a fixed hash. Clips with no speaker id or no partner get none (counted).
    python -m r2.pairs --f5-run f5_v1 --out data/pairs.json"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from . import paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--f5-run", default="f5_v1")
    ap.add_argument("--out", default=str(paths.DATA / "pairs.json"))
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=6.0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(paths.F5 / "data" / a.f5_run / "rows.jsonl", encoding="utf-8")]
    tr = {r["id"]: r for r in rows if r["split"] == "train"}
    spk = {}
    for m in csv.DictReader(open(paths.MANIFEST, encoding="utf-8")):
        if m["speaker_id"]:
            spk[m["clip_id"]] = f"{m['language']}|{m['source']}|{m['speaker_id']}"
    by = defaultdict(list)
    for cid, r in tr.items():
        if cid in spk:
            by[spk[cid]].append(cid)
    pairs, funnel = {}, defaultdict(int)
    for cid, r in tr.items():
        if cid not in spk:
            funnel["no speaker id"] += 1
            continue
        cands = [c for c in by[spk[cid]] if c != cid and a.min_s <= float(tr[c]["seconds"]) <= a.max_s]
        if not cands:
            funnel["no partner in range"] += 1
            continue
        pairs[cid] = min(cands, key=lambda c: hashlib.sha256(f"{cid}|{c}".encode()).hexdigest())
        funnel["paired"] += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pairs))
    st = {"train_clips": len(tr), **funnel, "speakers_with_pairs": len({spk[c] for c in pairs})}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(st, indent=1))
    print(f"[pairs] {st}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
