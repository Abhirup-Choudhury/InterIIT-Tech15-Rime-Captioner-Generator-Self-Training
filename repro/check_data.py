#!/usr/bin/env python3
"""Check that the separately provided data (the fixed 22k-clip sample + QA anchors) is in place and is the same data
the released models were trained and evaluated on. Read-only; no GPU, no API. Run from anywhere:

    python repro/check_data.py            # exit 0 = everything present and identical

Expected layout (relative to the repository root):
  dataset_22k.sqlite                     ZIP holding dataset_22k.sqlite: GT descriptions + schema-3.2 claims, 22,000 rows
  dataset_22k/dataset_22k.sqlite         the same file extracted (unzip -n dataset_22k.sqlite -d dataset_22k)
  rime_grpo/dataset_22k_sqlite.zip       symlink -> ../dataset_22k.sqlite (name the captioner evaluator expects)
  rime_grpo/sample_10k.txt               10,000 clip ids (all captioner GRPO + combined-loop training clips)
  rime_grpo/sample_20k.txt               22,000 clip ids (the whole fixed sample)
  rime_grpo/qa_anchors.zip               QA bank (15 multiple-choice questions + anchor events per clip), 21,506 clips
  rime_grpo/dataset/features.sqlite      Praat measurements, segments, pauses, metadata (superset of the 22k)
  rime_grpo/dataset/pipeline.sqlite      reference descriptions (qwen3.8-omni-flash) (superset of the 22k)
  rime_grpo/data/audio/<clip_id>.flac    16 kHz mono audio: 22,000 clips + 28 round-1 dev clips = 22,028 files
"""
from __future__ import annotations

import hashlib
import sqlite3
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FILE_SHA = {                                            # sha256 of the files as used for the released models
    "rime_grpo/sample_10k.txt": "60e03f51bb768757e04f351a97fd4c56e76c9e385eb0487c0bfed803ce302a0a",
    "rime_grpo/sample_20k.txt": "5b86dccb236bd06480e0fcd4e742077c1dbb22b09c7ec431e7ae55dd3d5377d1",
    "rime_grpo/qa_anchors.zip": "7a15c605396da9ef8e5a4ca1fa8dd7b693ae077e3841df5d54213758e7ae5935",
    "dataset_22k.sqlite": "277b11baeebe801920f4add2f1c177979d401896201f3fb8e6d3a5c7c54b1b49",
}
DERIVED_SHA = {                                         # built from the above by loop/dataset.py (checked if present)
    "loop/data/train.txt": "9268522c7e6204beb89fd0d2bc1ce9a2f09a35ff79a62e8517ab38e4cdf11ba9",
    "loop/data/test64.txt": "3b1887cec05f3c38f072f7f9c8e4327fbff59602bac719a1b149247c82e948e5",
    "loop/data/calib200.txt": "a08e5df53311e873d312fcd8b8b3a4fcaf06a843efe3521a375deb82c35e6933",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    # first link the user's downloads (repro/paths.env / RIME_* variables) into place; no-op when none are given
    import subprocess
    subprocess.run([sys.executable, str(REPO / "repro" / "link_paths.py")], check=True)
    ok = True

    def report(good: bool, msg: str) -> None:
        nonlocal ok
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} {msg}", flush=True)

    for rel, h in FILE_SHA.items():
        p = REPO / rel
        report(p.is_file() and sha256(p) == h, f"{rel} {'(sha256 matches)' if p.is_file() else 'MISSING'}")
    for rel, h in DERIVED_SHA.items():
        p = REPO / rel
        if p.is_file():
            report(sha256(p) == h, f"{rel} (built by loop/dataset.py) sha256 {'matches' if sha256(p) == h else 'DIFFERS'}")
        else:
            print(f"--   {rel} not built yet (loop/train --prepare-only builds it)")
    zp = REPO / "dataset_22k.sqlite"
    if zp.is_file():
        report(zipfile.is_zipfile(zp), "dataset_22k.sqlite is a ZIP (holding dataset_22k.sqlite)")
    link = REPO / "rime_grpo" / "dataset_22k_sqlite.zip"
    report(link.exists(), "rime_grpo/dataset_22k_sqlite.zip present (ln -s ../dataset_22k.sqlite "
                          "rime_grpo/dataset_22k_sqlite.zip)")
    ids = (REPO / "rime_grpo" / "sample_20k.txt").read_text().split() if (REPO / "rime_grpo/sample_20k.txt").is_file() else []
    s = set(ids)
    ext = REPO / "dataset_22k" / "dataset_22k.sqlite"
    if ext.is_file():
        d = sqlite3.connect(f"file:{ext}?mode=ro", uri=True)
        ids22 = [r[0] for r in d.execute("select clip_id from status order by seq")]
        report(len(ids22) == 22000 and set(ids22) == s, f"dataset_22k/dataset_22k.sqlite: {len(ids22)} rows = sample_20k")
    else:
        report(False, "dataset_22k/dataset_22k.sqlite missing (unzip -n dataset_22k.sqlite -d dataset_22k)")
    for name, table in (("features.sqlite", "clips"), ("pipeline.sqlite", "status")):
        p = REPO / "rime_grpo" / "dataset" / name
        if not p.is_file():
            report(False, f"rime_grpo/dataset/{name} missing")
            continue
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        n = sum(1 for (cid,) in c.execute(f"select clip_id from {table}") if cid in s)
        report(n == len(s) == 22000, f"rime_grpo/dataset/{name}: {n} of the 22,000 clips")
    audio = REPO / "rime_grpo" / "data" / "audio"
    have = {p.stem for p in audio.glob("*.flac")} if audio.is_dir() else set()
    report(s <= have, f"rime_grpo/data/audio: {len(have)} FLAC files, {len(s - have)} of the 22k missing")
    qa = REPO / "rime_grpo" / "data" / "qa_full" / "qa_anchors.sqlite"
    if qa.is_file():
        n = sqlite3.connect(f"file:{qa}?mode=ro", uri=True).execute(
            "select count(distinct clip_id) from samples").fetchone()[0]
        report(n == 21506, f"rime_grpo/data/qa_full/qa_anchors.sqlite: {n} clips (unpacked from qa_anchors.zip)")
    else:
        print("--   qa_anchors.sqlite not unpacked yet (rime_grpo/train unpacks qa_anchors.zip on first use)")
    print("DATA OK" if ok else "DATA NOT OK: see FAIL lines")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
