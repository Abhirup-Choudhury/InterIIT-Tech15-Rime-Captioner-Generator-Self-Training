"""Stage refs (F5 env, CPU): what Phase 0's zero-shot modes need.

    generator_benchmark/envs/f5/bin/python -m f5desc.refs --config configs/f5_v1.json

  pool             for "clone" (voice cloning, SPRING_F5's normal use): reference clips from train_25k (never an
                   eval_500 / val_400 clip, speaker or text), per language x gender, from the cleanest sources
                   (config refs.sources), refs.min_s-refs.max_s long, ONE clip per speaker, up to refs.per_group.
                   A sample picks its reference from the group in an order shuffled per item (pick()), so the K
                   samples of an item get K different speakers. The description's gender picks the group (both
                   groups when it names none).
  seconds per char for "noref" (no reference): the median seconds per character (F5's text path) of train_25k per
                   language; duration = characters x that.
-> data/refs_<config name>.json; every filter is counted."""
import argparse
import collections
import csv
import hashlib
import json
import statistics

from . import f5base, paths


def build(cfg: dict) -> dict:
    R = cfg["refs"]
    rows = list(csv.DictReader(open(paths.TRAIN / "manifest.csv", encoding="utf-8", newline="")))
    spc = collections.defaultdict(list)
    for r in rows:
        n = len(f5base.prep_text(r["text"], r["language"]))
        if n:
            spc[r["language"]].append(float(r["duration_s"]) / n)
    stats = {lang: statistics.median(v) for lang, v in spc.items()}
    funnel = collections.Counter()
    groups = collections.defaultdict(list)
    seen_spk = set()
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["clip_id"].encode()).hexdigest()):
        funnel["listed"] += 1
        if r["source"] not in R["sources"]:
            funnel["other source"] += 1
            continue
        d = float(r["duration_s"])
        if not (R["min_s"] <= d <= R["max_s"]):
            funnel["outside length window"] += 1
            continue
        if r["gender"] not in ("female", "male"):
            funnel["gender not female / male"] += 1
            continue
        if not r["speaker_id"]:
            funnel["no speaker id"] += 1
            continue
        key = (r["source"], r["speaker_id"])
        if key in seen_spk:
            funnel["speaker already in the pool"] += 1
            continue
        g = f"{'hi' if r['language'] == 'hindi' else 'ta'}_{r['gender']}"
        if len(groups[g]) >= R["per_group"]:
            funnel["group full"] += 1
            continue
        seen_spk.add(key)
        groups[g].append({"clip_id": r["clip_id"], "path": str(paths.TRAIN / r["audio_path"]), "text": r["text"],
                          "seconds": d, "source": r["source"], "speaker_id": r["speaker_id"]})
        funnel["kept"] += 1
    return {"pool": groups, "seconds_per_char": stats, "funnel": dict(funnel),
            "group_sizes": {g: len(v) for g, v in groups.items()}, "settings": R}


def pick(refs: dict, lang: str, gender: str | None, item_id: str, k: int) -> dict:
    """The reference of sample k of an item: the k-th clip of the language x gender pool in an order shuffled by a hash
    of (item, clip), so the K samples of an item always get K DIFFERENT speakers (one clip per speaker in the pool;
    for k < pool size) and every run picks the same ones. gender None (the description names none) = both pools."""
    if gender in ("female", "male"):
        pool = refs["pool"][f"{lang}_{gender}"]
    else:
        pool = refs["pool"][f"{lang}_female"] + refs["pool"][f"{lang}_male"]
    order = sorted(pool, key=lambda r: hashlib.sha256(f"{item_id}|{r['clip_id']}".encode()).hexdigest())
    return order[k % len(order)]


def file_of(name: str):
    return paths.CACHE / f"refs_{name}.json"


def load(path) -> dict:
    return paths.relocate(json.loads(open(path, encoding="utf-8").read()))      # pool clip paths follow the project


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    out = build(cfg)
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    f = file_of(cfg["name"])
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[refs] {out['group_sizes']} reference clips; seconds per character {out['seconds_per_char']}; "
          f"funnel {out['funnel']} -> {f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
