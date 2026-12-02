#!/usr/bin/env python3
"""Download the released models from the team's Google Drive folder and check every file against the frozen hashes.

    rime_grpo/.venv/bin/python repro/download_models.py --dest DIR [--only c2] [--only g2] [--link URL]

Released (round 1 final, the models that produced the outputs):
  c2  captioner_c2_combined   round 1, stage 2 (combined RL): the final captioner
  g2  generator_g2_combined   round 1, stage 2 (combined RL): the final generator
Not distributed: c1 and g1, the round-1 stage-1 checkpoints (rebuild them with repro/train_captioner.sh and
repro/train_generator.sh if needed). Round 0 uses public models (repro/gen/fetch_public_models.py).

1. The folder link (repro/model_links.env, GDRIVE_MODELS_FOLDER) is listed with gdown, and each file of the requested
   model folders is downloaded to DIR/<folder>/ (a file already complete is kept; interrupted downloads resume).
2. The downloaded SHA256SUMS must equal the frozen copy in repro/model_hashes/<folder>.SHA256SUMS, and every file it
   lists must hash to that value (repro/verify_models.py, which also prints the model's lineage from MODEL_CARD.json).
Exit 1 on any missing file or mismatch. Then point repro/paths.env at the folders: RIME_C2=DIR/captioner_c2_combined,
RIME_G2=DIR/generator_g2_combined.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = {"c2": "captioner_c2_combined", "g2": "generator_g2_combined"}


def folder_link() -> str:
    txt = (REPO / "repro" / "model_links.env").read_text(encoding="utf-8")
    m = re.search(r'^GDRIVE_MODELS_FOLDER="([^"]+)"', txt, re.M)
    if not m:
        raise SystemExit("repro/model_links.env: GDRIVE_MODELS_FOLDER not set")
    return m.group(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--only", action="append", choices=list(MODELS), help="default: c2 and g2")
    ap.add_argument("--link", default="", help="Drive folder link (default: repro/model_links.env)")
    a = ap.parse_args()
    import gdown

    dest = Path(a.dest).resolve()
    want = [MODELS[k] for k in (a.only or list(MODELS))]
    link = a.link or folder_link()
    print(f"listing {link}", flush=True)
    listing = gdown.download_folder(url=link, skip_download=True, quiet=True)
    files = {f.path: f.id for f in listing}
    for name in want:
        mine = {p: i for p, i in files.items() if p.startswith(name + "/")}
        if not mine:
            raise SystemExit(f"{name}/ not found in the Drive folder")
        pinned = (REPO / "repro" / "model_hashes" / f"{name}.SHA256SUMS").read_text(encoding="utf-8")
        listed = {line.split("  ", 1)[1] for line in pinned.splitlines() if line.strip()}
        missing = sorted(p for p in listed if f"{name}/{p}" not in mine)
        if missing:
            raise SystemExit(f"{name}: not in the Drive folder: {missing}")
        print(f"== {name}: {len(mine)} files", flush=True)
        for path, fid in sorted(mine.items()):
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {path}", flush=True)
            gdown.download(id=fid, output=str(out), quiet=True, resume=True, retries=3)
        got = (dest / name / "SHA256SUMS").read_text(encoding="utf-8")
        if got != pinned:
            raise SystemExit(f"{name}: the downloaded SHA256SUMS differs from repro/model_hashes/{name}.SHA256SUMS")
    r = subprocess.run([sys.executable, str(REPO / "repro" / "verify_models.py"), *[str(dest / n) for n in want]])
    if r.returncode:
        return r.returncode
    print("\nall files match the frozen hashes. In repro/paths.env:")
    for k, n in MODELS.items():
        if n in want:
            print(f"  RIME_{k.upper()}={dest / n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
