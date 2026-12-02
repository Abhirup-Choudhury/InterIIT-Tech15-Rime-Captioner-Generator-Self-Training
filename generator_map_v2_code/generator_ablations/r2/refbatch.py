"""Test B (F5 env, inside f5ctrl.train): a different clip of the SAME speaker in front of each training clip, as F5's
audio prompt (its own infilling format). The prompt is conditioning, not a target: the flow loss covers the target
frames only; the map is zero (nothing known) over the prompt; the prompt's character ids go in front of the target's,
joined by ". " as F5's inference joins reference and new text. The prompt is dropped with p_drop_ref (the no-reference
mode survives) and always in the unconditional branch (f5ctrl.train ties it to the text + description drop).
Pairs: r2/pairs.py -> data/pairs.json {clip id: partner clip id}; clips without a partner train with no prompt
(counted at setup)."""
import json
import random

import numpy as np
import torch

_S = {}


def setup(rc: dict, od, repo) -> None:
    from f5desc import f5base
    vmap, _ = f5base.vocab()
    pairs = json.loads(open(repo / rc["pairs"], encoding="utf-8").read())
    _S.update(pairs=pairs, od=od, p=float(rc.get("p_drop_ref", 0.2)), seed=int(rc.get("seed", 0)),
              sep=[vmap[c] for c in ". " if c in vmap], rows={})
    rows = [json.loads(l) for l in open(od / "rows.jsonl", encoding="utf-8")]
    _S["rows"] = {r["id"]: r for r in rows}
    print(f"[refbatch] {len(pairs)} clips have a same-speaker partner; separator ids {_S['sep']}", flush=True)


def add_prompts(rs, x1, mask, text, ctrl, step):
    """-> x1, mask, text, ctrl with prompts in front, and {"cond", "drop_cond", "loss_mask"} for step_loss."""
    dev = x1.device
    rng = random.Random(f"{_S['seed']}|{step}")
    b = len(rs)
    proms = []
    for r in rs:
        pid = _S["pairs"].get(r["id"])
        if pid is None or rng.random() < _S["p"] or pid not in _S["rows"]:
            proms.append(None)
            continue
        m = torch.from_numpy(np.load(_S["od"] / "mel" / f"{pid}.npy").astype(np.float32))
        proms.append((m, list(_S["rows"][pid]["ids"]) + _S["sep"]))
    lens = mask.sum(1).tolist()
    n_p = [0 if p is None else p[0].shape[0] for p in proms]
    n = max(a + int(c) for a, c in zip(n_p, lens))
    X = torch.zeros(b, n, x1.shape[-1], device=dev)
    COND = torch.zeros_like(X)
    CT = torch.zeros(b, n, ctrl.shape[-1], device=dev)
    M = torch.zeros(b, n, dtype=torch.bool, device=dev)
    LM = torch.zeros_like(M)
    ids = []
    for j in range(b):
        a, L = n_p[j], int(lens[j])
        if a:
            X[j, :a] = proms[j][0].to(dev)
            COND[j, :a] = proms[j][0].to(dev)
        X[j, a:a + L] = x1[j, :L]
        CT[j, a:a + L] = ctrl[j, :L]
        M[j, :a + L] = True
        LM[j, a:a + L] = True
        own = [int(v) for v in text[j].tolist() if v >= 0]
        ids.append((proms[j][1] if a else []) + own)
    T = torch.full((b, max(len(i) for i in ids)), -1, dtype=torch.long, device=dev)
    for j, i in enumerate(ids):
        T[j, :len(i)] = torch.tensor(i, device=dev)
    drop = torch.tensor([p is None for p in proms], device=dev)
    return X, M, T, CT, {"cond": COND, "drop_cond": drop, "loss_mask": LM}
