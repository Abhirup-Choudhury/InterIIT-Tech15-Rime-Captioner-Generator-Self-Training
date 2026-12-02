"""Standalone inference for the map-v2 generator (F5 env): text + description -> K waveforms at 24 kHz.

The same computation as the benchmark adapter `f5-ctrl` (generator_benchmark/bench/adapters/f5.py, class F5Ctrl) with
the v2 model's shipped sampling, without the benchmark framework:
  1. description -> Flan-T5-large states (Indic Parler-TTS's own text encoder weights, frozen)
  2. clip length = the length the description states (1-30 s), else the MLP duration predictor
  3. control map (19 channels x frames: pauses / speech / phrase position / pitch level / range / moves / rate /
     loudness / onsets / breaths) drawn from the description by the rule parser (f5ctrl.maps.from_description)
  4. 32 Euler steps of the flow-matching DiT (SPRING_F5 + cross-attention + map FiLM) with classifier-free guidance
     w = 2, the map kept in the unconditional branch, guidance rescale 0.7
  5. Vocos -> 24 kHz; a peak above 0.99 is scaled to 0.99
Samples of one description are generated in one batch (same length); seed + k per sample.
The shipped system then applies the DSP recording groups (onset, loudness, room, noise, channel) to each sample:
generator_raft_dsp/rdsp + generator_claims/conv + generator_dsp (README: "Recording DSP").

    generator_benchmark/envs/f5/bin/python infer.py --text "..." --description "..." --lang hi --k 4 --out out_dir
    from infer import MapV2Generator; g = MapV2Generator(); wavs = g.generate(text, description, "hi", k=10)"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "generator_f5", ROOT / "generator_f5_ctrl", ROOT / "generator_parser3"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CKPT = "generator_f5_ctrl/checkpoints/ctrl_v2/b/final"
DUR = "generator_f5/checkpoints/f5_v1/duration.pt"


class MapV2Generator:
    def __init__(self, ckpt: str = CKPT, duration: str = DUR, device: str = "cuda", nfe: int = 32, w: float = 2.0,
                 uncond_map: bool = True, rescale: float = 0.7, max_s: float = 30.0):
        import torch
        from f5desc import duration as Dur
        from f5desc import f5base
        from f5desc import sampler as S
        from f5desc.desc_encoder import DescEncoder
        from f5ctrl import maps
        from f5ctrl import sampler as CS
        from f5ctrl.model import load_trained
        self.torch, self.B, self.S, self.CS, self.maps, self.Dur = torch, f5base, S, CS, maps, Dur
        self.dev = device
        self.model, self.meta = load_trained(ROOT / ckpt, device, "ema")
        self.enc = DescEncoder(device)
        self.dur, _ = Dur.load(ROOT / duration, device)
        self.vmap, _ = f5base.vocab()
        self.voc = f5base.load_vocos(device)
        self.opts = dict(nfe=nfe, w=w, uncond_map=uncond_map, rescale=rescale)
        self.max_frames = int(max_s * f5base.FPS)
        self.counts = {"duration_stated": 0, "duration_predicted": 0, "duration_clamped": 0, "peak_scaled": 0}

    def generate(self, text: str, description: str, lang: str, k: int = 10, seed: int = 0) -> list[np.ndarray]:
        """lang: "hi" / "ta" (or "hindi" / "tamil"). -> k float32 waveforms at 24 kHz."""
        torch = self.torch
        ch = self.B.prep_text(text, lang)
        states, mask = self.enc.encode([description])
        pooled = self.enc.pooled(states, mask)
        sec, how = self.Dur.predict_seconds(self.dur, pooled, [{"n_chars": len(ch), "n_syll": self.Dur.syllables(text),
                                                                "lang": self.B.LANG[lang], "description": description}])[0]
        self.counts[f"duration_{how}"] += 1
        d = int(round(sec * self.B.FPS))
        d2 = int(min(max(d, len(ch) + 1), self.max_frames))       # F5's rule: more frames than characters
        self.counts["duration_clamped"] += int(d2 != d)
        ver = int(self.meta.get("map_version", 1))
        m = self.maps.from_description(description, d2, ver, self.meta.get("map_opts"))
        ctrl = torch.from_numpy(m)[None].expand(k, -1, -1)
        mels = self.CS.sample(self.model, [ch] * k, self.vmap, [d2] * k, states.expand(k, -1, -1).float(),
                              mask.expand(k, -1), ctrl, [seed + i for i in range(k)], **self.opts)
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return wavs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--text", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--lang", required=True, choices=["hi", "ta", "hindi", "tamil"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    import soundfile as sf
    g = MapV2Generator(ckpt=a.ckpt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, w in enumerate(g.generate(a.text, a.description, a.lang, a.k, a.seed)):
        sf.write(str(out / f"{i}.wav"), w, 24000)
    print(f"[infer] {a.k} samples -> {out}; counts {g.counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
