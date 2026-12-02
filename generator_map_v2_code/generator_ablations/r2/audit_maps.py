"""The teammate's Phase B audit (F5 env, CPU): how many pitch claims survive the audio check in the training maps, by
kind, and which clips to oversample.

For each training clip: the map drawn from its description alone (f5ctrl.maps.from_description, no audio check) vs
the stored training map (checked against the clip's own audio; disagreeing parts set to unknown). Per kind (rise,
fall, level, a stated move size, range, pitch level): frames stated -> frames kept.
Oversampling: clips whose TRAINING map keeps a rise, or a range >= wide_st, get `copies` copies (f5ctrl.train
train.oversample).
    python -m r2.audit_maps --ctrl-run ctrl_v2 --out runs/audit"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import paths

paths.setup_f5()
KINDS = {"rise": ("rise",), "fall": ("fall",), "level": ("level",), "move_size": ("move_k",), "range": ("range_k",),
         "pitch_level": ("pitch_k",)}
_A = {}


def _init(md, version, opts):
    _A.update(md=Path(md), version=version, opts=opts)


def _one(r):
    from f5ctrl import maps
    I = maps.IX
    p = _A["md"] / f"{r['id']}.npy"
    if not p.exists():
        return None
    kept = np.load(p)
    stated = maps.from_description(r["description"], kept.shape[0], _A["version"], _A["opts"])
    out = {"id": r["id"]}
    for k, chs in KINDS.items():
        c = I[chs[0]]
        out[f"{k}_stated"] = int((stated[:, c] != 0).sum())
        out[f"{k}_kept"] = int((kept[:, c] != 0).sum())
    rng = kept[:, I["range"]] * (kept[:, I["range_k"]] > 0)
    out["wide"] = bool((12 * rng).max() >= _A["opts"].get("_wide_st", 6.0)) if rng.size else False
    out["rise_kept_any"] = out["rise_kept"] > 0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-run", default="ctrl_v2")
    ap.add_argument("--out", default=str(paths.RUNS / "audit"))
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--wide-st", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    md = paths.CTRL / "data" / a.ctrl_run / "map"
    mj = json.loads((paths.CTRL / "runs" / a.ctrl_run / "maps.json").read_text())
    rows = [json.loads(l) for l in open(paths.CTRL / "data" / a.ctrl_run / "rows.jsonl", encoding="utf-8")]
    f5 = {r["id"]: r for r in map(json.loads, open(paths.F5 / "data" / "f5_v1" / "rows.jsonl", encoding="utf-8"))}
    rows = [{**f5[r["id"]], **r} for r in rows if r["id"] in f5 and f5[r["id"]]["split"] == "train"][: a.limit]
    opts = dict(mj.get("inference_opts") or {}, _wide_st=a.wide_st)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(md), int(mj.get("map_version", 1)), opts)) as ex:
        res = [x for x in ex.map(_one, rows, chunksize=64) if x]
    tot = {}
    for k in KINDS:
        s, kk = sum(x[f"{k}_stated"] for x in res), sum(x[f"{k}_kept"] for x in res)
        tot[k] = {"frames_stated": s, "frames_kept": kk, "survival": round(kk / s, 3) if s else None,
                  "clips_stated": sum(x[f"{k}_stated"] > 0 for x in res), "clips_kept": sum(x[f"{k}_kept"] > 0 for x in res)}
    ov = {x["id"]: a.copies for x in res if x["rise_kept_any"] or x["wide"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "oversample.json").write_text(json.dumps(ov))
    rep = {"clips": len(res), "missing_maps": len(rows) - len(res), "by_kind": tot,
           "oversampled_clips": len(ov), "copies": a.copies, "rule": f"a kept rise, or a kept range >= {a.wide_st} st"}
    (out / "audit.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
