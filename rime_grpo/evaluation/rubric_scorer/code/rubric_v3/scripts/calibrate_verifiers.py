"""Measure the false-alarm rate of each check type on transform clips with KNOWN content
(prompt 7.3). A check type may be used for penalties only if its false-alarm rate is
<= FALSE_OTHER.max_false_alarm; otherwise it is forced inconclusive.

false alarm = a TRUE claim that the verifier calls false (p_false >= p_false_min).

    python -m scripts.calibrate_verifiers --manifest artifacts/transforms/manifest.jsonl
"""
import argparse
import json
from collections import defaultdict

from configs import paths
from configs import rubric_config as RC
from dsp.audio import read_wav
from scoring import router as RT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(paths.OUT_ROOT / "transforms" / "manifest.jsonl"))
    a = ap.parse_args(argv)
    stat = defaultdict(lambda: {"n_true": 0, "fa": 0, "n_false": 0, "detected": 0, "inconclusive": 0})
    tagger = RT.get_event_tagger()
    with open(a.manifest, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    for r in rows:
        claim = r["claim"]
        cls, check, detail = RT.route(claim, {"facts": []})
        if check != r["check"]:
            stat[r["check"]]["inconclusive"] += 1
            continue
        if check == "transcript":
            p = RT.verify_transcript(detail["quotes"], r.get("transcript"))
        elif check == "dsp":
            p = RT.verify_dsp(detail["sub"], claim, read_wav(r["wav"]))
        else:
            p = tagger.p_false(read_wav(r["wav"]), claim.get("start"), claim.get("end"), detail["labels"][0])
        s = stat[check]
        hit = p is not None and p >= RC.FALSE_OTHER["p_false_min"]
        if p is None:
            s["inconclusive"] += 1
        if r["truth"]:
            s["n_true"] += 1
            s["fa"] += hit
        else:
            s["n_false"] += 1
            s["detected"] += hit
    out = {}
    for check, s in sorted(stat.items()):
        fa = s["fa"] / s["n_true"] if s["n_true"] else 1.0
        out[check] = {"n": s["n_true"] + s["n_false"], "n_true": s["n_true"], "false_alarm": fa,
                      "detection_rate": s["detected"] / s["n_false"] if s["n_false"] else 0.0,
                      "inconclusive": s["inconclusive"],
                      "usable": fa <= RC.FALSE_OTHER["max_false_alarm"] and s["n_true"] > 0}
        print(f"{check:10s} n={out[check]['n']:3d} false_alarm={fa:.3f} detection={out[check]['detection_rate']:.3f} "
              f"usable={out[check]['usable']}")
    out["_manifest"] = a.manifest
    paths.CALIBRATION_FILE.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print("wrote", paths.CALIBRATION_FILE)
    return out


if __name__ == "__main__":
    main()
