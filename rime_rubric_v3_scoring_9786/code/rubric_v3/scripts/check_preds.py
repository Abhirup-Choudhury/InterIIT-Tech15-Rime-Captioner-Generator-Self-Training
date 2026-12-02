"""Check prediction files and list EVERY unknown atom/value or invalid claim that would be dropped.

    python -m scripts.check_preds examples/demo_preds
"""
import argparse
import sys
from collections import Counter

from scoring import pred_format as PF


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="?", default=None)
    a = ap.parse_args(argv)
    from configs import paths
    preds, dropped = PF.load_dir(a.preds or paths.PREDS_DIR)
    for m, per in sorted(preds.items()):
        n = len(per)
        fails = sum(1 for p in per.values() if p["status"] in PF.FAILED)
        raw = sum(p["n_raw"] for p in per.values())
        inv = sum(p["invalid"] for p in per.values())
        fmts = Counter(p["format"] for p in per.values())
        needs = sum(1 for p in per.values() if p["claims"] is None and p["status"] not in PF.FAILED)
        print(f"{m}: lines={n} failed={fails} formats={dict(fmts)} claims={raw} invalid={inv} "
              f"invalid_rate={inv / raw if raw else 0:.3f} need_converter={needs}")
    if dropped:
        print(f"\nDROPPED ({len(dropped)}):")
        for d in dropped:
            print(f"  clip={d.get('clip_id')} reason={d['reason']} item={d.get('claim', d.get('label'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
