#!/usr/bin/env python3
"""Round-0 generator outputs: Indic Parler-TTS, unchanged (ai4bharat/indic-parler-tts @ 660bc53c64ae), 10 samples per
evaluation description, through the benchmark runner exactly as the round-0 results were produced.

- The description is passed WHOLE to Parler's description encoder (no character or word cut).
- Seeds: sample k of item i uses bench.textutil.seed_for("indic-parler-tts", item_id, k, base=0) (run_benchmark --seed 0).
- Environment: the runner (this interpreter) starts Parler in generator_map_v2_code/generator_benchmark/envs/parler
  (build it once: python generator_map_v2_code/generator_benchmark/setup_envs.py parler). Weights:
  repro/gen/fetch_public_models.py --only indic_parler_tts flan_t5_tokenizer (gated: HF_TOKEN).

Input: one or more CSV or JSONL files with id, language, text, description per row (repro/outputs/inputs.py), e.g. the
organizers' hindi_descriptions.csv / tamil_descriptions.csv.
Output: OUT/set/manifest.csv (the runner's input), OUT/run/indic-parler-tts/<item_id>/<k>.wav (44.1 kHz), and
OUT/outputs_info.json. A sample the runner could not generate (it leaves a silent placeholder + <k>.failed) is an
error: the script exits non-zero and lists it, so no placeholder can reach outputs.zip.

    rime_grpo/.venv/bin/python repro/outputs/round0_generator.py --items hindi_descriptions.csv tamil_descriptions.csv \
        --out outputs/generator_round0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from repro.outputs import inputs as I  # noqa: E402
BENCH = REPO / "generator_map_v2_code" / "generator_benchmark"
MODEL = "indic-parler-tts"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True, nargs="+", help="CSV / JSONL file(s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    (out / "set").mkdir(parents=True, exist_ok=True)
    # duration_s / source are manifest columns the runner reads; Parler does not use them
    rows = [{"clip_id": r["id"], "language": r["language"], "text": r["text"], "description": r["description"],
             "duration_s": 0.0, "source": "evaluation_input"}
            for r in I.load(a.items, need=("id", "language", "text", "description"))]
    with open(out / "set" / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[round0] {len(rows)} items, k = {a.k}, seed base {a.seed}", flush=True)
    subprocess.run([sys.executable, str(BENCH / "run_benchmark.py"), "--set", str(out / "set"), "--models", MODEL,
                    "--k", str(a.k), "--seed", str(a.seed), "--stage", "generate", "--run-name", str(out / "run")],
                   check=True, cwd=str(BENCH.parent))
    gen = out / "run" / MODEL
    missing = [f"{r['clip_id']}/{k}" for r in rows for k in range(a.k) if not (gen / r["clip_id"] / f"{k}.wav").is_file()]
    # the runner writes a 1 s silent placeholder + <k>.failed after repeated failures: never ship one as an output
    missing += [f"{p.parent.name}/{p.stem} (placeholder: {p.read_text()[:80]})" for p in sorted(gen.glob("*/*.failed"))]
    info = {"model": "ai4bharat/indic-parler-tts @ 660bc53c64ae83150613264111708a0465211237 (unchanged)",
            "inputs": {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.items},
            "n_items": len(rows), "k": a.k, "seed_base": a.seed, "outputs": str(gen), "missing_outputs": missing}
    (out / "outputs_info.json").write_text(json.dumps(info, indent=1))
    if missing:
        raise SystemExit(f"{len(missing)} outputs missing, e.g. {missing[:3]}")
    print(f"[round0] {len(rows) * a.k} wavs in {gen}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
