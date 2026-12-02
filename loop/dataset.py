"""The loop's data: one record per usable clip of rime_grpo/sample_10k.txt, plus two fixed subsets.

A record joins, per clip_id:
  rime_grpo/data/pools/10k/pool.jsonl        language, source, duration_s, prompt_user (captioner prompt incl. MEASURED), wav
  dataset_22k/dataset_22k.sqlite (status)    GT description + GT claims (schema 3.2, converter v7/api-3/pp-3)
  rime_grpo/dataset/features.sqlite (clips)  transcript (native script: the generator's text), gender, age_group, scenario

Usable = in the 10k list, in the pool (round-1 dev clips and no-QA clips excluded there), status 'done' in dataset_22k.
Subsets (deterministic: sha256 of "loop|<name>|<clip_id>", balanced Hindi / Tamil, disjoint):
  test64     the 64-clip test sample (also the held-out set: never trained on in the full run)
  calib200   200 clips whose GT descriptions calibrate the candidate converters
  train      everything else

    rime_grpo/.venv/bin/python loop/dataset.py            -> loop/data/{records.jsonl, test64.txt, calib200.txt, train.txt, info.json}
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "loop" / "data"
SAMPLE = ROOT / "rime_grpo" / "sample_10k.txt"
POOL = ROOT / "rime_grpo" / "data" / "pools" / "10k" / "pool.jsonl"
D22K = ROOT / "dataset_22k" / "dataset_22k.sqlite"
FEATURES = ROOT / "rime_grpo" / "dataset" / "features.sqlite"
LANG = {"hindi": "hi", "tamil": "ta"}


def ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def h(name: str, cid: str) -> int:
    return int(hashlib.sha256(f"loop|{name}|{cid}".encode()).hexdigest(), 16)


def pick(ids: list[str], recs: dict, name: str, n: int) -> list[str]:
    """n clips, half Hindi / half Tamil, in hash order."""
    out = []
    for lang in ("hindi", "tamil"):
        cand = sorted((c for c in ids if recs[c]["language"] == lang), key=lambda c: h(name, c))
        out += cand[: n // 2]
    return sorted(out)


def build() -> dict:
    ids = [l.strip() for l in open(SAMPLE, encoding="utf-8") if l.strip()]
    pool = {}
    with open(POOL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pool[r["clip_id"]] = r
    d22 = {r[0]: r for r in ro(D22K).execute(
        "select clip_id, status, description, claims_json, n_claims from status")}
    feat = {r[0]: r for r in ro(FEATURES).execute(
        "select clip_id, transcript, gender, age_group, scenario from clips")}
    recs, skipped = {}, {"not_in_pool": 0, "no_gt_claims": 0, "no_transcript": 0}
    for cid in ids:
        if cid not in pool:
            skipped["not_in_pool"] += 1
            continue
        g = d22.get(cid)
        if not g or g[1] != "done" or not g[3]:
            skipped["no_gt_claims"] += 1
            continue
        fr = feat.get(cid)
        if not fr or not (fr[1] or "").strip():
            skipped["no_transcript"] += 1
            continue
        p = pool[cid]
        recs[cid] = {"clip_id": cid, "language": p["language"], "lang": LANG[p["language"]], "source": p["source"],
                     "duration_s": p["duration_s"], "wav": "rime_grpo/" + p["wav"], "prompt_user": p["prompt_user"],
                     "gt_description": g[2], "gt_claims": json.loads(g[3])["claims"], "transcript": fr[1].strip(),
                     "gender": fr[2], "age_group": fr[3], "scenario": fr[4]}
    usable = sorted(recs)
    test64 = pick(usable, recs, "test64", 64)
    rest = [c for c in usable if c not in set(test64)]
    calib200 = pick(rest, recs, "calib200", 200)
    train = sorted(set(rest) - set(calib200))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "records.jsonl", "w", encoding="utf-8") as f:
        for c in usable:
            f.write(json.dumps(recs[c], ensure_ascii=False) + "\n")
    for name, lst in (("test64", test64), ("calib200", calib200), ("train", train)):
        (OUT / f"{name}.txt").write_text("\n".join(lst) + "\n", encoding="utf-8")
    info = {"ids_in_list": len(ids), "usable": len(usable), "skipped": skipped,
            "test64": len(test64), "calib200": len(calib200), "train": len(train),
            "languages": {l: sum(recs[c]["language"] == l for c in usable) for l in LANG}}
    (OUT / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def load_records(subset: str | None = None) -> list[dict]:
    keep = None
    if subset:
        keep = {l.strip() for l in open(OUT / f"{subset}.txt", encoding="utf-8") if l.strip()}
    out = []
    with open(OUT / "records.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if keep is None or r["clip_id"] in keep:
                out.append(r)
    return out


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
