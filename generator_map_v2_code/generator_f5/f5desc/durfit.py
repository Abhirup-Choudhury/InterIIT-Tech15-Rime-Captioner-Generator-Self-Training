"""Stage duration (F5 env, GPU, ~1 min): fit the duration predictor (duration.DurNet) on the prepared train split and
report its error on the validation split next to two simple rules:
  rule_chars    characters x the language's median seconds per character (what Phase 0's no-reference mode uses)
  rule_stated   the clip length the description states when it does, else rule_chars (what inference uses: the
                stated length when there is one, else the predictor, which also trained with the length hidden)
-> checkpoints/<name>/duration.pt, runs/<name>/duration.json."""
import argparse
import json

import numpy as np
import torch

from . import duration as D
from . import paths
from .data import out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    C = cfg["duration"]
    od = out_dir(cfg)
    rows = [json.loads(l) for l in open(od / "rows.jsonl", encoding="utf-8")]
    pooled = torch.from_numpy(np.load(od / "pooled.npy").astype(np.float32))
    # every train_25k description states its clip length, but other teams' may not: each clip is seen twice, with
    # the stated length / rate visible and hidden, so the predictor also learns the case without them
    num, num_hidden, y, stated_l = [], [], [], []
    for r in rows:
        L, R = D.stated(r["description"])
        stated_l.append(L)
        num.append(D.features(r["n_chars"], r["n_syll"], r["lang"], L, R))
        num_hidden.append(D.features(r["n_chars"], r["n_syll"], r["lang"], None, None))
        y.append(np.log(r["seconds"]))
    num, num_hidden = torch.tensor(num, dtype=torch.float32), torch.tensor(num_hidden, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    val = torch.tensor([r["split"] == "val" for r in rows])
    net, ev = D.train(torch.cat([pooled, pooled]), torch.cat([num, num_hidden]), torch.cat([y, y]), torch.cat([val, val]),
                      int(C["steps"]), float(C["lr"]), int(C.get("seed", 0)), "cuda")
    with torch.no_grad():
        dev_ = next(net.parameters()).device
        ph = net(pooled.to(dev_), num_hidden.to(dev_)).exp().cpu().numpy()
        pv = net(pooled.to(dev_), num.to(dev_)).exp().cpu().numpy()
    spc = {}
    for lang in ("hi", "ta"):
        v = [r["seconds"] / r["n_chars"] for r, isv in zip(rows, val.tolist()) if not isv and r["lang"] == lang]
        spc[lang] = float(np.median(v)) if v else 0.075
    true = np.array([r["seconds"] for r in rows])
    rc = np.array([r["n_chars"] * spc[r["lang"]] for r in rows])
    rs = np.array([L if L else c for L, c in zip(stated_l, rc)])
    vm = val.numpy()

    def err(p):
        e = np.abs(p[vm] - true[vm])
        return {"mae_s": round(float(e.mean()), 3), "median_abs_s": round(float(np.median(e)), 3),
                "mean_rel": round(float((e / true[vm]).mean()), 3)}
    report = {"predictor_length_visible": err(pv), "predictor_length_hidden": err(ph),
              "rule_chars": err(rc), "rule_stated": err(rs), "seconds_per_char": spc,
              "used_at_inference": "the stated clip length when the description gives one, else the predictor",
              "stated_length_share": round(float(np.mean([L is not None for L in stated_l])), 3),
              "rows": len(rows), "val": int(vm.sum())}
    ck = paths.CKPT / cfg["name"]
    ck.mkdir(parents=True, exist_ok=True)
    D.save(net, ck / "duration.pt", {"config": C, "report": report})
    rd = paths.RUNS / cfg["name"]
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "duration.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[duration] {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
