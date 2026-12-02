"""Test C block selection (F5 env, CPU): per DiT block, the Frobenius norm of the feed-forward weight change from
SPRING_F5 to generator_f5's full fine-tune (the blocks the description training moved most), and the top-n.
    python -m r2.select_blocks --n 8 --out runs/growffn/blocks.json"""
import argparse
import json
from pathlib import Path

import torch

from . import paths

paths.setup_f5()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--tuned", default=str(paths.F5 / "checkpoints" / "f5_v1" / "full" / "s1500"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from f5desc import f5base
    from f5desc.growffn import block_shift
    cfm = f5base.load_cfm("cpu", "model")
    base = {k: v.detach().cpu() for k, v in cfm.transformer.state_dict().items()}
    tuned = torch.load(Path(a.tuned) / "ema.pt", map_location="cpu", weights_only=True)["dit"]
    nb = len(cfm.transformer.transformer_blocks)
    sh = block_shift(base, tuned, nb)
    top = sorted(range(nb), key=lambda i: -sh[i])[: a.n]
    rep = {"shift": [round(x, 4) for x in sh], "blocks": sorted(top), "n": a.n, "tuned": a.tuned}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"[select_blocks] {rep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
