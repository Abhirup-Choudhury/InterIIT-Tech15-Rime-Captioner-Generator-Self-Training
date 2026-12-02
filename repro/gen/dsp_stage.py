#!/usr/bin/env python3
"""The shipped DSP post-stage (generator_map_v2_code/apply_dsp.py) without its one subprocess.

apply_dsp.py converts the descriptions with the rule converter "cp" by spawning generator_map_v2_code/venv/bin/python
(that venv is not shipped). "cp" is generator_claims/conv rules.parse -> schema.structure, deterministic, no model;
the items' claims_json (repro/gen/make_gen_items.py) is exactly that output, so this script uses it in-process and
then makes the same calls as apply_dsp.py: atomics_for_render(ground=True) -> render_dir(groups "safe", caps
"default"), seeded per sample by sha256("<id>|<k>") inside render_dir. Per-sample actions: <out>/render_log.jsonl.

    rime_grpo/.venv/bin/python repro/gen/dsp_stage.py --src OUT/raw --items items.jsonl --out OUT/dsp --k 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GEN = REPO / "generator_map_v2_code"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--groups", default="safe", choices=["safe", "all"])
    ap.add_argument("--caps", default="default")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    sys.path.insert(0, str(GEN / "generator_methods"))
    sys.path.append(str(REPO / "loop" / ".deps"))
    from methods import paths as MP
    MP.setup()
    from conv.dsp_io import VARIANTS, atomics_for_render, caps, render_dir
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    atoms, removed = {}, 0
    for it in items:
        atoms[it["item_id"]], rm = atomics_for_render(it["claims_json"], it["description"], True)
        removed += rm
    texts = {it["item_id"]: it["text"] for it in items}
    st = render_dir(Path(a.src), Path(a.out), [(it["item_id"], k) for it in items for k in range(a.k)], atoms, texts,
                    VARIANTS[a.groups], caps(a.caps), a.workers, Path(a.out).name)
    print(f"[dsp_stage] {st}; grounding removed {removed} numbers; actions in {a.out}/render_log.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
