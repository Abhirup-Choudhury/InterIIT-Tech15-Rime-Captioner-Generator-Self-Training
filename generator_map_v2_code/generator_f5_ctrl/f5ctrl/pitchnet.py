"""Stage pitchnet (F5 env, GPU, ~10-20 min): a small network that reads pitch from F5's log-mel, so the consistency
loss can measure the pitch of the model's own (predicted) mel and pass gradients through it.

    generator_benchmark/envs/f5/bin/python -m f5ctrl.pitchnet --config configs/ctrl_v1.json

Input (b, n, 100) log-mel -> per frame: pitch in semitones re 100 Hz and a voicing logit. Targets: Praat's pitch
track of the real clip at the mel frame times (prepare.py, the same track the map verification uses). Trained on the
train split of the prepared clips, scored on the validation split (median absolute error in semitones on frames voiced
in both, voicing accuracy) -> checkpoints/<name>/pitchnet.pt, runs/<name>/pitchnet.json. Training input is the real
mel blended with noise at a random flow time t in [t_min, 1] (x_t = (1 - t) noise + t mel), so the network also reads
the half-formed mels the consistency loss shows it. Frozen afterwards."""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn

from . import paths


class PitchNet(nn.Module):
    def __init__(self, n_mels: int = 100, ch: int = 256, layers: int = 6):
        super().__init__()
        mods, c = [], n_mels
        for i in range(layers):
            mods += [nn.Conv1d(c, ch, 5, padding=2), nn.GroupNorm(8, ch), nn.GELU()]
            c = ch
        self.body = nn.Sequential(*mods)
        self.head = nn.Conv1d(ch, 2, 1)

    def forward(self, mel):                      # (b, n, 100) -> f0 st (b, n), voicing logit (b, n)
        y = self.head(self.body(mel.transpose(1, 2))).transpose(1, 2)
        return y[..., 0] * 12 + 12, y[..., 1]    # centre ~ 200 Hz, scaled so the head starts in range


def load(path, device) -> PitchNet:
    st = torch.load(path, map_location="cpu", weights_only=True)
    net = PitchNet(**st["arch"]).to(device)
    net.load_state_dict(st["state"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def _batch(rows, mel_dir, f0_dir, n_max, device):
    mels, f0s = [], []
    for r in rows:
        m = np.load(mel_dir / f"{r['id']}.npy").astype(np.float32)
        f = np.load(f0_dir / f"{r['id']}.npy").astype(np.float32)
        k = min(len(m), len(f))
        if k > n_max:
            o = random.randrange(k - n_max)
            m, f = m[o:o + n_max], f[o:o + n_max]
        else:
            m, f = m[:k], f[:k]
        mels.append(m)
        f0s.append(f)
    n = max(len(m) for m in mels)
    X = np.zeros((len(rows), n, mels[0].shape[1]), np.float32)
    F = np.full((len(rows), n), np.nan, np.float32)
    M = np.zeros((len(rows), n), bool)
    for i, (m, f) in enumerate(zip(mels, f0s)):
        X[i, :len(m)], F[i, :len(f)], M[i, :len(m)] = m, f, True
    return torch.from_numpy(X).to(device), torch.from_numpy(F).to(device), torch.from_numpy(M).to(device)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(open(a.config, encoding="utf-8").read())
    P = cfg["pitchnet"]
    paths.setup()
    from f5desc import paths as FP
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    od = FP.CACHE / cfg["f5_run"]
    mel_dir, f0_dir = od / "mel", paths.data_dir(cfg) / "f0"
    rows = [json.loads(l) for l in open(paths.data_dir(cfg) / "rows.jsonl", encoding="utf-8")]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"][: int(P.get("n_val", 200))]
    net = PitchNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=float(P["lr"]), weight_decay=0.01)
    steps, bs, n_max, tmin = int(P["steps"]), int(P["batch"]), int(P["frames"]), float(P["t_min"])
    t0 = time.time()

    def loss_of(X, F, M, t):
        Xt = (1 - t)[:, None, None] * torch.randn_like(X) + t[:, None, None] * X
        f, v = net(Xt)
        voiced = ~torch.isnan(F)
        lv = nn.functional.binary_cross_entropy_with_logits(v[M], voiced[M].float())
        lf = nn.functional.huber_loss(f[voiced & M], F[voiced & M], delta=1.0) if bool((voiced & M).any()) else f.sum() * 0
        return lv + lf, f, v, voiced

    for step in range(1, steps + 1):
        X, F, M = _batch(random.sample(tr, min(bs, len(tr))), mel_dir, f0_dir, n_max, dev)
        t = tmin + (1 - tmin) * torch.rand(X.shape[0], device=dev)
        loss, *_ = loss_of(X, F, M, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps:
            print(f"[pitchnet] step {step}/{steps} loss {float(loss):.4f} ({time.time() - t0:.0f} s)", flush=True)
    net.eval()
    rep = {}
    with torch.no_grad():
        for tt in (1.0, tmin):
            errs, acc, n = [], 0.0, 0
            for i in range(0, len(va), bs):
                X, F, M = _batch(va[i:i + bs], mel_dir, f0_dir, 10 ** 6, dev)
                g = torch.Generator(device=dev).manual_seed(i)
                Xt = (1 - tt) * torch.randn(X.shape, device=dev, generator=g) + tt * X
                f, v = net(Xt)
                voiced = ~torch.isnan(F)
                both = voiced & (v > 0) & M
                errs.append((f[both] - F[both]).abs().cpu().numpy())
                acc += float(((v > 0) == voiced)[M].float().sum())
                n += int(M.sum())
            e = np.concatenate(errs) if errs else np.zeros(0)
            rep[f"t={tt:g}"] = {"median_abs_err_st": round(float(np.median(e)), 3) if len(e) else None,
                                "p90_abs_err_st": round(float(np.percentile(e, 90)), 3) if len(e) else None,
                                "voicing_acc": round(acc / max(n, 1), 3)}
    rep.update(steps=steps, train_clips=len(tr), val_clips=len(va), seconds=round(time.time() - t0))
    ck = paths.CKPT / cfg["name"]
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": {}, "state": net.state_dict(), "report": rep}, ck / "pitchnet.pt")
    rd = paths.RUNS / cfg["name"]
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "pitchnet.json").write_text(json.dumps(rep, indent=1))
    print(f"[pitchnet] {rep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
