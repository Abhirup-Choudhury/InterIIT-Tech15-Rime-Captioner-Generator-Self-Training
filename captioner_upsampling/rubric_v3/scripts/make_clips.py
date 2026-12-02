"""Canonical clips (data/sources.py format) from the rime22k bundle, for the clips one captioner run described.

    python -m scripts.make_clips --dataset DATA --run CAPTIONS/captions.jsonl --out DATA_ROOT

--run: the captioner run's full output (one line per clip with `clip_id` and `measured`); its clip ids pick the
clips and its `measured` dict becomes DSP source B (pitch, range, noise, pauses; see RIME22K_ADAPTER).
Writes DATA_ROOT/clips.jsonl and DATA_ROOT/clips_info.json. Then:
    BENCH_DATA_ROOT=DATA_ROOT BENCH_OUT_ROOT=OUT python -m scripts.build_gt
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from configs import rubric_config as RC
from data.sources import adapt_team_rows


def read_jsonl(p, keep=None):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if keep is None or r["clip_id"] in keep:
                out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", "--rime22k", dest="rime22k", required=True, help="dataset folder (stage1 DATA_FORMAT.md)")
    ap.add_argument("--run", required=True, help="captioner run output with clip_id + measured (captions.jsonl)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.rime22k), Path(a.out)
    run = read_jsonl(a.run)
    keep = {r["clip_id"] for r in run}
    b_rows = {r["clip_id"]: r["measured"] for r in run if r.get("measured")}
    csv.field_size_limit(1 << 30)
    with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
        man = [r for r in csv.DictReader(f) if r["clip_id"] in keep]
    for r in man:                                   # absolute wav path (DATA_ROOT / absolute = absolute)
        if r.get("audio_path"):
            r["audio_path"] = str((root / r["audio_path"]).resolve())
    missing = sorted(keep - {r["clip_id"] for r in man})
    clips = adapt_team_rows(man, read_jsonl(root / "dsp.jsonl", keep), read_jsonl(root / "segments.jsonl", keep),
                            read_jsonl(root / "pauses.jsonl", keep), read_jsonl(root / "gt.jsonl", keep), b_rows)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "clips.jsonl", "w", encoding="utf-8") as f:
        for c in sorted(clips, key=lambda c: c["clip_id"]):
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    info = {"n_clips": len(clips), "missing_from_rime22k": missing, "with_B": sum("B" in c["measurements"] for c in clips),
            "with_teacher": sum("teacher" in c for c in clips),
            "bandwidth_A": dict(Counter("none" if "bandwidth_khz" not in c["measurements"]["A"] else
                                        ("narrowband" if c["measurements"]["A"]["bandwidth_khz"] < RC.NARROWBAND_MAX_KHZ
                                         else "wideband") for c in clips)),
            "adapter": RC.RIME22K_ADAPTER, "run": str(a.run), "rime22k": str(root)}
    with open(out / "clips_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "adapter"}, ensure_ascii=False, indent=1))
    return 0 if clips and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
