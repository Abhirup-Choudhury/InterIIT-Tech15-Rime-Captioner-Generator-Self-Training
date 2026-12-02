"""Build the frozen naturalness reference of one language (SPEC 10.5): real clips' DSP features, mHuBERT embeddings
and tags in CACHE_DIR/reference_<lang>.npz. Rebuilding is deliberate (needs --force).
Run as: python -m scripts.build_reference --language hindi --n 1000 [--include eval_set.txt] [--force]"""
import argparse
import random
from collections import Counter

import numpy as np

from core import data, settings
from core.measure import check_pins
from metrics import naturalness
from metrics.tags import FAMILIES, tags_from_row


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["hindi", "tamil"], required=True)
    p.add_argument("--n", type=int, required=True, help="clips sampled from the pool (besides --include)")
    p.add_argument("--include", help="file of clip_ids that must be in the reference (one per line), e.g. the eval set")
    p.add_argument("--force", action="store_true", help="overwrite an existing reference")
    args = p.parse_args(argv)
    out = settings.CACHE_DIR / f"reference_{args.language}.npz"
    if out.exists() and not args.force:
        p.error(f"{out} exists; rebuilding the reference is deliberate, pass --force")
    check_pins()
    con = data.connect()
    pool = data.clip_ids(con, args.language)
    must = [l.strip() for l in open(args.include)] if args.include else []
    must = [c for c in must if c]
    missing = sorted(set(must) - set(pool))
    if missing:
        p.error(f"{len(missing)} --include clip_ids are not done {args.language} rows, e.g. {missing[:3]}")
    rest = sorted(set(pool) - set(must))
    ids = sorted(set(must) | set(random.Random(settings.NAT_SEED).sample(rest, min(args.n, len(rest)))))
    feats, embs, tags = [], [], []
    for i, cid in enumerate(ids, 1):
        item = data.load_item(con, cid)
        y, _ = data.load_gt_audio(item)
        f, e = naturalness.clip_features(y, 16000)
        feats.append(f)
        embs.append(e)
        tags.append(tags_from_row(item))
        if i % 100 == 0:
            print(f"{i}/{len(ids)}")
    sha = naturalness.save_reference(out, ids, tags, np.stack(feats), np.stack(embs))
    print(f"{len(ids)} clips ({len(must)} included) on {naturalness.device()} -> {out}\ncontent sha256 {sha}")
    for fam in FAMILIES:
        print(f"  {fam:11}", dict(Counter(t[fam] for t in tags).most_common()))


if __name__ == "__main__":
    main()
