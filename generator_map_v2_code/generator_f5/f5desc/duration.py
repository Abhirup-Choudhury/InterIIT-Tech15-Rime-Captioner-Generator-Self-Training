"""The duration predictor (F5 env). Parler decides a clip's length by itself (it stops); F5 generates a fixed number
of frames, so the length must be chosen first.

Inputs (all from what the generator is given: text + description):
  - characters and orthographic syllables of the text (after numbers -> words, F5's own text path)
  - the clip length the description states, if it does ("Read sentence, Hindi, 5.0 s." / "lasting 11.9 s"; the rule
    parser v3's clip_length, header or prose only, never the "latest time" fallback)
  - the overall speaking rate it states ("about 5.2 syllables a second"), if it does
  - the language; Parler's Flan-T5 pooled description (projected to 32 numbers)
Target: log(seconds) of the real clip (train_25k). Model: a 2-layer MLP. The report gives its error on held-out clips
next to the rule Phase 0 uses (characters x the language's median seconds per character).
predict() clamps to [min_s, max_s] (config); every clamp is counted by the caller."""
import json
import math
import re
import sys

import torch
from torch import nn

from . import paths

VOWELS_DEV = set(chr(c) for c in range(0x0904, 0x0915)) | set(chr(c) for c in range(0x093E, 0x094D)) | {"ॠ", "ॡ", "ॢ", "ॣ"}
VOWELS_TA = set(chr(c) for c in range(0x0B85, 0x0B95)) | set(chr(c) for c in range(0x0BBE, 0x0BCD))
CONS = set(chr(c) for c in range(0x0915, 0x093A)) | set(chr(c) for c in range(0x0B95, 0x0BBA)) | {"क़", "ख़", "ग़", "ज़", "ड़", "ढ़", "फ़", "य़"}
VIRAMA = {"्", "்"}


def syllables(text: str) -> int:
    """Orthographic syllables (aksharas) of Devanagari / Tamil text: each consonant not followed by a virama, plus each
    independent vowel. A count, not phonetics; Latin letters count one per vowel group."""
    n = 0
    for i, ch in enumerate(text):
        if ch in CONS:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt not in VIRAMA:
                n += 1
        elif ch in VOWELS_DEV or ch in VOWELS_TA:
            if 0x0904 <= ord(ch) <= 0x0914 or 0x0B85 <= ord(ch) <= 0x0B94:
                n += 1
    n += len(re.findall(r"[aeiouAEIOU]+", text))
    return max(n, 1)


def _p3():
    p = str(paths.REPO / "generator_parser3")
    if p not in sys.path:
        sys.path.insert(0, p)
    from p3 import text as T
    return T


def stated(description: str) -> tuple[float | None, float | None]:
    """(clip length stated, overall rate stated) or None each."""
    T = _p3()
    t = T.normalise(description).lower()
    L = None
    if m := re.match(r"[^.;]{0,80}?(\d+(?:\.\d+)?)\s*s\s*[.;]", t):
        L = float(m.group(1))
    elif m := re.search(r"\b(?:lasting|lasts|duration of|runs? for|total of|in total)\s+(?:about |around |roughly )?(\d+(?:\.\d+)?)\s*s\b"
                        r"|\b(\d+(?:\.\d+)?)[- ]?s(?:econd)? (?:clip|recording|utterance)\b", t):
        L = float(m.group(1) or m.group(2))
    R = None
    if m := re.search(r"(?:pace|rate|speed|tempo|averag\w*|overall)[^.;\d]{0,30}?(\d+(?:\.\d+)?)\s*syllables per second", t):
        R = float(m.group(1))
    return L, R


def features(n_chars: int, n_syll: int, lang: str, L, R) -> list[float]:
    return [math.log1p(n_chars), math.log1p(n_syll), 1.0 if lang.startswith("hi") else 0.0,
            1.0 if L else 0.0, math.log(L) if L else 0.0, 1.0 if R else 0.0, math.log(R) if R else 0.0,
            (math.log(n_syll / R) if R else 0.0)]


class DurNet(nn.Module):
    def __init__(self, d_desc: int = 1024, n_num: int = 8, hidden: int = 128):
        super().__init__()
        self.proj = nn.Linear(d_desc, 32)
        self.net = nn.Sequential(nn.Linear(32 + n_num, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, pooled, num):
        return self.net(torch.cat([self.proj(pooled), num], dim=-1)).squeeze(-1)


def train(pooled, num, y, val_mask, steps: int, lr: float, seed: int, device) -> tuple[DurNet, dict]:
    torch.manual_seed(seed)
    net = DurNet(pooled.shape[1], num.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    P, N, Y = pooled.to(device).float(), num.to(device).float(), y.to(device).float()
    tr = ~val_mask.to(device)
    for s in range(steps):
        idx = torch.nonzero(tr).squeeze(1)
        b = idx[torch.randint(len(idx), (min(1024, len(idx)),), device=device)]
        loss = nn.functional.smooth_l1_loss(net(P[b], N[b]), Y[b], beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(P, N)
    va = val_mask.to(device)
    err = (pred[va].exp() - Y[va].exp()).abs()
    rel = err / Y[va].exp()
    return net, {"val_mae_s": float(err.mean()), "val_median_abs_s": float(err.median()), "val_mean_rel": float(rel.mean()),
                 "val_n": int(va.sum())}


def save(net: DurNet, path, meta: dict):
    torch.save({"state": net.state_dict(), "meta": meta}, path)


def load(path, device) -> tuple[DurNet, dict]:
    st = torch.load(path, map_location="cpu", weights_only=False)
    net = DurNet()
    net.load_state_dict(st["state"])
    return net.to(device).eval(), st["meta"]


def predict_seconds(net: DurNet, pooled, rows: list[dict]) -> list[tuple[float, str]]:
    """rows: {n_chars, n_syll, lang, description} -> [(seconds, "stated" | "predicted")]: the clip length the
    description states when it gives one (within 1-30 s), else the predictor."""
    num, st = [], []
    for r in rows:
        L, R = stated(r["description"])
        st.append(L if L and 1.0 <= L <= 30.0 else None)
        num.append(features(r["n_chars"], r["n_syll"], r["lang"], L, R))
    dev = next(net.parameters()).device
    with torch.no_grad():
        y = net(pooled.to(dev).float(), torch.tensor(num, device=dev, dtype=torch.float32)).exp()
    return [(L, "stated") if L else (float(v), "predicted") for L, v in zip(st, y)]


def dumps(x) -> str:
    return json.dumps(x, indent=1, ensure_ascii=False)
