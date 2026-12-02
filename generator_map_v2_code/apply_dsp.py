"""The shipped system's post-generation step (MAIN venv, CPU): the DSP recording groups applied to generated samples.

For each description: the rule converter "cp" (generator_claims/conv, rules only, no model) turns it into atomic
claims, numbers not present in the description are dropped ("grounding"), and the renderer (generator_dsp/dsp) measures
each sample exactly as the scorer does and edits ONLY the claims it fails, group by group, keeping an edit only if more
claims are met afterwards. Groups "safe" = onset, loudness, room, noise, channel (no pause cutting, no pitch shifting:
the map model places pauses and pitch itself). Seeded per sample (sha256 of "<id>|<k>"). This is what every
"+ rec DSP" / "+ recording DSP" number of the map models was scored with
(generator_methods/methods/evalset.py: dsp()).

    venv/bin/python apply_dsp.py --src out_raw --items items.jsonl --out out_dsp [--k 10] [--groups safe]
      src:   <id>/<k>.wav (any rate >= 24 kHz; infer.py writes 24 kHz)
      items: one {"id", "text", "description"} per line (the text is needed by the renderer's speech measurement)"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "generator_methods"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--groups", default="safe", choices=["safe", "all"])
    ap.add_argument("--caps", default="default")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    from methods import paths as MP
    MP.setup()                                      # generator_raft_dsp / generator_claims / generator_dsp / generator_eval
    from conv.dsp_io import VARIANTS, caps, render_dir
    from rdsp import system as S
    rows = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    cl = S.claims_for(rows, "cp", ROOT / "generator_claims" / "configs" / "parsers.json", "claims_apply_dsp.log")
    atoms, grounding = S.atomics(rows, cl, True)
    texts = {r["id"]: r["text"] for r in rows}
    st = render_dir(Path(a.src), Path(a.out), [(r["id"], k) for r in rows for k in range(a.k)], atoms, texts,
                    VARIANTS[a.groups], caps(a.caps), a.workers, Path(a.out).name)
    print(f"[apply_dsp] {st}; claims grounding {grounding}; per-sample actions in {a.out}/render_log.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
