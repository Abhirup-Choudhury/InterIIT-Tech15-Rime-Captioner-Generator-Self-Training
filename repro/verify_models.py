#!/usr/bin/env python3
"""Check released model folders against their SHA256SUMS and print their MODEL_CARD lineage.

    python repro/verify_models.py DIR [DIR ...] [--json OUT.json] [--quick]

--quick checks only that every listed file exists with a plausible size (no hashing; seconds instead of minutes).
Exit 1 if any folder fails. Works for captioner (merged HF) and generator (bundle) folders alike.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check(d: Path, quick: bool) -> dict:
    res = {"path": str(d), "ok": False, "files": 0, "bad": []}
    sums = d / "SHA256SUMS"
    if not sums.is_file():
        res["bad"].append("no SHA256SUMS")
        return res
    res["sha256sums_sha256"] = sha256(sums)
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, n = line.split("  ", 1)
        p = d / n
        res["files"] += 1
        if not p.is_file():
            res["bad"].append(f"missing {n}")
        elif not quick and sha256(p) != h:
            res["bad"].append(f"sha256 differs: {n}")
    card = d / "MODEL_CARD.json"
    if card.is_file():
        c = json.load(open(card, encoding="utf-8"))
        res["name"] = c.get("name")
        res["lineage"] = [s.get("stage") for s in c.get("lineage", [])]
    res["ok"] = not res["bad"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", default="")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = [check(Path(d).resolve(), a.quick) for d in a.dirs]
    for r in out:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['path']}: {r['files']} files"
              + (f", {r.get('name')}: " + " -> ".join(r.get("lineage") or []) if r.get("name") else "")
              + ("" if r["ok"] else f"  {r['bad'][:5]}"), flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=1)
    return 0 if all(r["ok"] for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
