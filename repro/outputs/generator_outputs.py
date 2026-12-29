#!/usr/bin/env python3
"""Outputs of a map-v2 generator (the final round-1 generator g2, or g1) for evaluation descriptions: 10 samples each.

The generator SYSTEM = the model (repro/gen/render.py: NFE 32, CFG 2 with the map in the unconditional branch, rescale
0.7, fp32; item seed = int(sha256(item_id)[:8], 16) % 2**31, sample k uses seed + k) + the DSP post-stage
(repro/gen/dsp_stage.py, groups "safe": onset, loudness, room, noise, channel; seeded per sample). No API, no person
choosing: the 10 samples written are the 10 samples generated.

Input: one or more CSV or JSONL files with id, language, text, description per row (repro/outputs/inputs.py), e.g. the
organizers' hindi_descriptions.csv / tamil_descriptions.csv (description_id,language,text,description). The description
is used whole (no cut). Each item's claims for the DSP stage come from the deterministic rule converter (the same
function as repro/gen/make_gen_items.py: generator_claims/conv rules.parse -> schema.structure).
Output: OUT/raw/<item_id>/<k>.wav (model), OUT/final/<item_id>/<k>.wav (system = submitted outputs), OUT/items.jsonl,
OUT/outputs_info.json (generator, items sha256, seeds, counts).

    CUDA_VISIBLE_DEVICES=0 rime_grpo/.venv/bin/python repro/outputs/generator_outputs.py \
        --generator /path/generator_g2_combined --items hindi_descriptions.csv tamil_descriptions.csv \
        --out outputs/generator_final
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from repro.gen.make_gen_items import claims_for  # noqa: E402
from repro.outputs import inputs as I  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", required=True, help="release bundle folder (generator_g2_combined = final round 1)")
    ap.add_argument("--items", required=True, nargs="+", help="CSV / JSONL file(s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0,
                    help="sampling seed, added to every item seed (repro/gen/render.py); 0 = the frozen seeds")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = I.load(a.items, need=("id", "language", "text", "description"))
    items = [{"item_id": r["id"], "language": r["language"], "text": r["text"], "description": r["description"],
              "claims_json": claims_for(r["description"], r["text"], r["language"])} for r in rows]
    prepared = out / "items.jsonl"
    with open(prepared, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[outputs] {len(items)} items, k = {a.k}", flush=True)
    py = sys.executable
    subprocess.run([py, str(REPO / "repro" / "gen" / "render.py"), "--generator", a.generator, "--items", str(prepared),
                    "--out", str(out / "raw"), "--k", str(a.k), "--seed", str(a.seed)], check=True)
    subprocess.run([py, str(REPO / "repro" / "gen" / "dsp_stage.py"), "--src", str(out / "raw"), "--items",
                    str(prepared), "--out", str(out / "final"), "--k", str(a.k)], check=True)
    missing = [f"{i['item_id']}/{k}" for i in items for k in range(a.k) if not (out / "final" / i["item_id"] / f"{k}.wav").is_file()]
    info = {"generator": str(Path(a.generator).resolve()),
            "inputs": {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.items},
            "n_items": len(items), "k": a.k, "seed": a.seed,
            "missing_outputs": missing, "render_info": "raw/render_info.json", "dsp_log": "final/render_log.jsonl"}
    (out / "outputs_info.json").write_text(json.dumps(info, indent=1))
    if missing:
        raise SystemExit(f"{len(missing)} outputs missing, e.g. {missing[:3]}")
    print(f"[outputs] {len(items) * a.k} wavs in {out / 'final'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
