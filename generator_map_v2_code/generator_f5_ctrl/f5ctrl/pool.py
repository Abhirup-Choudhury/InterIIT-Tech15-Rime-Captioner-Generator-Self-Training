"""Stage pool (main venv, CPU, ~1 min): the reference pool's pitch as the scorer measures it (median pitch, pitch range),
for references matched to the described pitch (adapter F5_REF_MATCH).

    venv/bin/python -m f5ctrl.pool --refs <generator_f5 refs json> --out <json>
-> {clip_id: {"f0_st": median pitch in semitones re 100 Hz, "range_st": pitch range in semitones}}; clips the scorer
finds no pitch in are left out (counted in the printed line)."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import paths


def _one(path):
    import soundfile as sf
    from dsp.audio import measure
    y, sr = sf.read(path, dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    m = measure(y, sr, "")
    return m.get("median_pitch_hz"), m.get("pitch_range_semitones")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    paths.setup()
    sys.path.insert(0, str(paths.REPO / "generator_methods"))
    from methods import paths as MP
    MP.setup()
    from f5desc.paths import relocate
    refs = relocate(json.loads(Path(a.refs).read_text()))
    clips = [r for g in refs["pool"].values() for r in g]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, [r["path"] for r in clips]))
    out = {r["clip_id"]: {"f0_st": round(12 * float(np.log2(f0 / 100.0)), 3), "range_st": rg}
           for r, (f0, rg) in zip(clips, res) if f0}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=0))
    print(f"[pool] {len(clips)} reference clips, {len(out)} with a pitch -> {a.out}", flush=True)
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main())
