"""SPRING_F5 (F5-TTS v1 Base, flow matching on 24 kHz mel, Vocos) and the description model built on it
(generator_f5). F5 environment (setup_envs.py f5). Not part of "all".

  spring-f5-noref   zero-shot, NO reference audio: text only (the audio-dropped state SPRING_F5 was trained with);
                    duration = characters x the language's median seconds per character (train_25k). Ignores the
                    description entirely.
  spring-f5-clone   zero-shot voice cloning: a train_25k reference clip of the description's language and gender
                    (a different speaker per sample k), duration by F5's own ratio rule. Uses the description for the
                    gender only.
  f5-desc           generator_f5's trained model: text + description (Parler's Flan-T5 through cross-attention),
                    no reference audio, length from the duration predictor.
  f5-desc-ref       the same trained model WITH a reference clip per sample (generator_f5_ref): the voice from the
                    reference (the same speaker spring-f5-clone picks for that item and k), everything else from the
                    description; the new speech's length from the duration predictor, as f5-desc.

Reference clips (clone, desc-ref; F5's own inference rules, utils_infer): the clip of sample k = the k-th of the
language x gender pool shuffled per item (f5desc.refs.pick: K different speakers per item; a description naming no
gender uses both pools, counted); a clip
quieter than RMS 0.1 is raised to it and the output lowered back by the same factor (counted); the transcript gets
F5's ". " ending.

Environment: F5_REFS = the reference pool / statistics file (refs.py; required by the zero-shot modes and
f5-desc-ref), F5_CKPT = the trained checkpoint dir (f5-desc*), F5_DUR = the duration predictor (f5-desc*), F5_W (CFG
strength, default 2.0), F5_WD (extra guidance on the description, default 0), F5_NFE (default 32), F5_WEIGHTS
(zero-shot: "model" = SPRING_F5's own choice, or "ema"), F5_MAX_S (longest generated clip, default 30). SPRING_F5's
own post-processing (silence removal over 1 s, loudness to -20 dBFS) is NOT applied: it would break pause and loudness
claims. Every clamped duration and peak-scaled sample is counted and printed at close() (and appended as one json
line to F5_COUNTS when that is set)."""
import os
import sys
from pathlib import Path

import numpy as np

from ..textutil import _FEM, _MAL
from .base import Adapter

_F5 = Path(__file__).resolve().parents[3] / "generator_f5"


def stated_gender(description: str) -> str | None:
    """'female' / 'male' from the first gender word in the description (guess_gender's words), None if there is none."""
    f, m = _FEM.search(description), _MAL.search(description)
    if f and m:
        return "female" if f.start() < m.start() else "male"
    return "male" if m else "female" if f else None


_ONE_AT_A_TIME = """With reference clips the K samples of an item have different lengths, and F5 is not batch-invariant
under padding: its text encoder's ConvNeXt-V2 blocks normalise over the whole (padded) time axis (GRN), so a padded
sample changes with its batch-mates (measured, generator_f5_ref check: SPRING_F5's own batch of two vs one sample,
same noise / reference / text: mean abs 0.58 on log-mel). spring-f5-clone and f5-desc-ref therefore generate one
sample per forward pass, as F5's own inference does; the no-reference arms give all K samples the same length (no
padding) and stay batched."""


class _F5Base(Adapter):
    uses_description = False
    batched = True

    def load(self):
        if str(_F5) not in sys.path:
            sys.path.insert(0, str(_F5))
        import torch
        from f5desc import f5base, sampler
        self.torch, self.B, self.S = torch, f5base, sampler
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.nfe = int(os.environ.get("F5_NFE", "32"))
        self.w = float(os.environ.get("F5_W", "2.0"))
        self.max_frames = int(float(os.environ.get("F5_MAX_S", "30")) * f5base.FPS)
        self.vmap, _ = f5base.vocab()
        self.voc = f5base.load_vocos(self.dev)
        self.counts = {"samples": 0, "duration_clamped": 0, "peak_scaled": 0, "oov_chars": 0}
        self._load()

    def _count(self, key, n=1):
        self.counts[key] = self.counts.get(key, 0) + n

    def _chars(self, text, lang):
        ch = self.B.prep_text(text, lang)
        self.counts["oov_chars"] += len(self.B.oov(ch, self.vmap))
        return ch

    def _clamp(self, d, n_chars):
        lo = n_chars + 1
        d2 = int(min(max(d, lo), self.max_frames))
        if d2 != d:
            self.counts["duration_clamped"] += 1
        return d2

    # ---- reference clips (spring-f5-clone, f5-desc-ref)
    def _load_refs(self):
        import soundfile as sf
        from f5desc import refs as R
        self.R, self.sf = R, sf
        self.refs = R.load(os.environ["F5_REFS"])
        self.match = None
        if os.environ.get("F5_REF_MATCH"):                                 # references matched to the described pitch
            import json
            self.match = json.loads(open(os.environ["F5_REF_MATCH"], encoding="utf-8").read())

    def _targets(self, description):
        """(median pitch in semitones re 100 Hz, pitch range in semitones) the description states, None if not."""
        if not hasattr(self, "_parse"):
            p3 = _F5.parent / "generator_parser3"
            if str(p3) not in sys.path:
                sys.path.insert(0, str(p3))
            from p3.parser import parse
            self._parse = parse
        f0s, rng = [], None
        for c in self._parse(description)["claims"]:
            try:
                v = float(str(c.get("value")).split("-")[0])
            except (TypeError, ValueError):
                continue
            if c["id"] == "median_f0" and c.get("unit") == "Hz":
                f0s = [v]
                break
            if c["id"] == "pitch_level" and c.get("unit") == "Hz":
                f0s.append(v)
            if c["id"] == "pitch_range" and c.get("unit") == "st" and "start" not in c:
                rng = v
        f0 = 12 * float(np.log2(np.median(f0s) / 100.0)) if f0s else None
        return f0, rng

    def _pick(self, description, lang, g, item_id, k):
        """F5_REF_MATCH: the k-th closest pool clip to the described pitch (|pitch difference| + 0.25 x |range
        difference|, in semitones; ties by the item hash), so every sample is a different real speaker whose pitch
        matches; a description stating no pitch falls back to the shuffled pool (counted)."""
        if self.match is None:
            return self.R.pick(self.refs, lang, g, item_id, k)
        f0, rng = self._targets(description)
        pool = self.refs["pool"][f"{lang}_{g}"] if g in ("female", "male") else \
            self.refs["pool"][f"{lang}_female"] + self.refs["pool"][f"{lang}_male"]
        pool = [r for r in pool if r["clip_id"] in self.match]
        if f0 is None or not pool:
            self._count("ref_match_no_target")
            return self.R.pick(self.refs, lang, g, item_id, k)
        import hashlib

        def dist(r):
            m = self.match[r["clip_id"]]
            d = abs(m["f0_st"] - f0) + (0.25 * abs(m["range_st"] - rng) if rng is not None and m.get("range_st") is not None else 0)
            return d, hashlib.sha256(f"{item_id}|{r['clip_id']}".encode()).hexdigest()
        r = sorted(pool, key=dist)[k % len(pool)]
        self._count("ref_matched")
        self._count("ref_match_abs_st_x100", int(round(100 * abs(self.match[r["clip_id"]]["f0_st"] - f0))))
        return r

    def _reference(self, description, lang, item_id, k, cfm):
        """-> (mel (n_ref, 100), n_ref, transcript in F5's form ending ". ", the clip's RMS before raising)."""
        torch = self.torch
        g = stated_gender(description)
        if g is None:
            self._count("gender_unstated")
        r = self._pick(description, lang, g, item_id, k)
        y, sr = self.sf.read(r["path"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        assert sr == self.B.SR, f"reference {r['path']} is {sr} Hz"
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms < self.B.DEFAULTS["target_rms"]:
            y = y * self.B.DEFAULTS["target_rms"] / max(rms, 1e-8)
            self._count("ref_rms_raised")
        mel = self.B.mel_of(cfm, torch.from_numpy(y))
        t = self.B.numbers_to_words(r["text"], lang).strip()
        t = t + " " if t.endswith(".") else t + ". "                        # utils_infer: the transcript ends ". "
        return mel, mel.shape[0], t, rms

    def _restore_level(self, wavs, rms_l):
        out = []
        for w, rms in zip(wavs, rms_l):
            if rms < self.B.DEFAULTS["target_rms"]:
                w = w * rms / self.B.DEFAULTS["target_rms"]                  # utils_infer: back to the reference level
            out.append((w.astype(np.float32), self.B.SR))
        return out

    def synth(self, text, description, lang, k, seed, item_id):
        return self.synth_batch(text, description, lang, [k], seed, item_id)[0]

    def close(self):
        print(f"[{self.name}] counts: {self.counts}", flush=True)
        if os.environ.get("F5_COUNTS"):                                     # generator_f5_ref's report reads these
            import json
            with open(os.environ["F5_COUNTS"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"adapter": self.name, "counts": self.counts}) + "\n")


class SpringF5NoRef(_F5Base):
    name = "spring-f5-noref"
    note = "SPRING_F5 zero-shot without reference audio; the description is not used"

    def _load(self):
        from f5desc import refs as R
        self.refs = R.load(os.environ["F5_REFS"])
        self.cfm = self.B.load_cfm(self.dev, os.environ.get("F5_WEIGHTS", "model"))

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        ch = self._chars(text, lang)
        spc = self.refs["seconds_per_char"]["hindi" if lang == "hi" else "tamil"]
        d = self._clamp(int(round(len(ch) * spc * self.B.FPS)), len(ch))
        mels = self.S.zero_shot(self.cfm, [ch] * len(ks), [d] * len(ks), [seed + k for k in ks], nfe=self.nfe, cfg=self.w)
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["samples"] += len(ks)
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return [(w, self.B.SR) for w in wavs]


class SpringF5Clone(_F5Base):
    name = "spring-f5-clone"
    note = "SPRING_F5 zero-shot cloning a train_25k reference of the description's language and gender"

    def _load(self):
        self._load_refs()
        self.cfm = self.B.load_cfm(self.dev, os.environ.get("F5_WEIGHTS", "model"))

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        gen = self.B.numbers_to_words(text, lang)
        chars, durs, conds, rms_l = [], [], [], []
        for k in ks:
            mel, n_ref, ref_text, rms = self._reference(description, lang, item_id, k, self.cfm)
            ch = self.B.prep_text(ref_text + gen, lang)
            self.counts["oov_chars"] += len(self.B.oov(ch, self.vmap))
            speed = 0.3 if len(gen) < 10 else 1.0                          # utils_infer's rule for short texts
            d = n_ref + int(n_ref / len(ref_text) * len(gen) / speed)
            if d - n_ref > self.max_frames:
                d = n_ref + self.max_frames
                self.counts["duration_clamped"] += 1
            elif d < len(ch) + 1:
                d = len(ch) + 1
                self.counts["duration_clamped"] += 1
            chars.append(ch)
            durs.append(d)
            conds.append((mel, n_ref))
            rms_l.append(rms)
        mels = [self.S.zero_shot(self.cfm, [c], [d], [seed + k], refs=[r], nfe=self.nfe, cfg=self.w)[0]
                for c, d, r, k in zip(chars, durs, conds, ks)]                 # one per pass: see _ONE_AT_A_TIME
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["samples"] += len(ks)
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return self._restore_level(wavs, rms_l)


class F5Desc(_F5Base):
    name = "f5-desc"
    uses_description = True
    note = "generator_f5: SPRING_F5 + Parler's Flan-T5 description through cross-attention, no reference audio"

    def _load(self):
        from f5desc import duration as Dur
        from f5desc.desc_encoder import DescEncoder
        from f5desc.model import load_trained
        self.Dur = Dur
        self.model, self.cfm, self.meta = load_trained(os.environ["F5_CKPT"], self.dev, os.environ.get("F5_CKPT_WEIGHTS", "ema"))
        self.enc = DescEncoder(self.dev)
        self.dur, self.dur_meta = Dur.load(os.environ["F5_DUR"], self.dev)
        self.wd = float(os.environ.get("F5_WD", "0"))
        self.note = f"{self.note}; ckpt {os.environ['F5_CKPT']}, w {self.w}, w_desc {self.wd}"

    def _desc_and_length(self, text, description, lang, n_chars):
        """-> (description states, mask, frames of new speech) from the duration predictor (stated length if given)."""
        states, mask = self.enc.encode([description])
        pooled = self.enc.pooled(states, mask)
        sec, how = self.Dur.predict_seconds(self.dur, pooled, [{"n_chars": n_chars, "n_syll": self.Dur.syllables(text),
                                                                "lang": lang, "description": description}])[0]
        self._count(f"duration_{how}")
        return states, mask, self._clamp(int(round(sec * self.B.FPS)), n_chars)

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        ch = self._chars(text, lang)
        states, mask, d = self._desc_and_length(text, description, lang, len(ch))
        n = len(ks)
        mels = self.S.desc(self.model, [ch] * n, self.vmap, [d] * n, states.expand(n, -1, -1).float(),
                           mask.expand(n, -1), [seed + k for k in ks], nfe=self.nfe, w=self.w, w_desc=self.wd)
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["samples"] += n
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return [(w, self.B.SR) for w in wavs]


class F5DescRef(F5Desc):
    name = "f5-desc-ref"
    note = ("generator_f5's trained model + a reference clip per sample (a different train_25k speaker of the "
            "description's language and gender): voice from the reference, the rest from the description")

    def _load(self):
        super()._load()
        self._load_refs()
        self.note = self.note.replace("no reference audio", "a reference clip per sample (f5-desc-ref)")

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        ch_gen = self._chars(text, lang)
        states, mask, d_new = self._desc_and_length(text, description, lang, len(ch_gen))
        gen = self.B.numbers_to_words(text, lang)
        chars, durs, conds, rms_l = [], [], [], []
        for k in ks:
            mel, n_ref, ref_text, rms = self._reference(description, lang, item_id, k, self.cfm)
            ch = self.B.prep_text(ref_text + gen, lang)
            self._count("oov_chars_reference", len(self.B.oov(self.B.prep_text(ref_text, lang), self.vmap)))
            total = n_ref + d_new
            if total < len(ch) + 1:                                         # F5's rule: frames > characters
                total = len(ch) + 1
                self._count("duration_raised_for_text")
            chars.append(ch)
            durs.append(total)
            conds.append((mel, n_ref))
            rms_l.append(rms)
        n = len(ks)
        mels = [self.S.desc(self.model, [c], self.vmap, [d], states.float(), mask, [seed + k], nfe=self.nfe, w=self.w,
                            w_desc=self.wd, refs=[r])[0]
                for c, d, r, k in zip(chars, durs, conds, ks)]                 # one per pass: see _ONE_AT_A_TIME
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["samples"] += n
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return self._restore_level(wavs, rms_l)


class F5SDEdit(F5Desc):
    """generator_f5_ctrl part 1: SDEdit. The template of (item, k) = F5_TEMPLATES/<item>/<k>.wav (a DSP-edited clip:
    timeline + pitch groups), converted to F5's mel (resampled to 24 kHz if needed), noised to flow time F5_T0
    (0 = pure noise ... 1 = the template itself) and redrawn by the trained description model with the transcript and
    description; its length is the template's. One sample per pass (templates differ in length: see _ONE_AT_A_TIME).
    A template shorter than F5's frames > characters rule is padded with its quietest frame (counted)."""
    name = "f5-sdedit"
    note = "generator_f5's trained model redrawing a DSP-edited template from a partly noised start (SDEdit)"

    def _load(self):
        super()._load()
        import soundfile as sf
        self.sf = sf
        self.tdir = Path(os.environ["F5_TEMPLATES"])
        self.t0 = float(os.environ["F5_T0"])
        self.note = f"{self.note}; templates {self.tdir}, t0 {self.t0}"

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        torch = self.torch
        ch = self._chars(text, lang)
        states, mask = self.enc.encode([description])
        mels = []
        for k in ks:
            p = self.tdir / item_id / f"{k}.wav"
            if not p.exists():
                raise FileNotFoundError(f"no template {p}")
            y, sr = self.sf.read(str(p), dtype="float32")
            y = y.mean(axis=1) if y.ndim > 1 else y
            if sr != self.B.SR:
                import torchaudio
                y = torchaudio.functional.resample(torch.from_numpy(y), sr, self.B.SR).numpy()
                self._count("template_resampled")
            tm = self.B.mel_of(self.cfm, torch.from_numpy(y))
            if tm.shape[0] < len(ch) + 1:
                pad = tm[tm.sum(1).argmin()].expand(len(ch) + 1 - tm.shape[0], -1)
                tm = torch.cat([tm, pad])
                self._count("template_padded")
            if tm.shape[0] > self.max_frames:
                tm = tm[: self.max_frames]
                self.counts["duration_clamped"] += 1
            d = tm.shape[0]
            mels.append(self.S.desc(self.model, [ch], self.vmap, [d], states.float(), mask, [seed + k], nfe=self.nfe,
                                    w=self.w, w_desc=self.wd, start=([tm], self.t0))[0])
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["samples"] += len(ks)
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return [(w, self.B.SR) for w in wavs]


class F5Ctrl(_F5Base):
    """generator_f5_ctrl part 2: the map model. The map is drawn from the description (f5ctrl.maps: the same function
    that built the training maps) at the clip length from generator_f5's duration predictor (the stated length when
    the description gives one). F5_CTRL_CKPT = the checkpoint dir, F5_DUR, F5_W, F5_WMAP (guidance on the map),
    F5_UNCOND_MAP=1 / F5_RESCALE (guidance over-shoot remedies, f5ctrl.sampler)."""
    name = "f5-ctrl"
    uses_description = True
    note = "generator_f5_ctrl: the description model + the control map (pauses, pitch, rate, loudness, onsets on the time axis)"

    def _load(self):
        ctrl = _F5.parent / "generator_f5_ctrl"
        for p in (ctrl, _F5.parent / "generator_parser3"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from f5ctrl import maps
        from f5ctrl import sampler as CS
        from f5ctrl.model import load_trained
        from f5desc import duration as Dur
        from f5desc.desc_encoder import DescEncoder
        self.maps, self.CS, self.Dur = maps, CS, Dur
        self.model, self.meta = load_trained(os.environ["F5_CTRL_CKPT"], self.dev, os.environ.get("F5_CKPT_WEIGHTS", "ema"))
        self.enc = DescEncoder(self.dev)
        self.dur, _ = Dur.load(os.environ["F5_DUR"], self.dev)
        self.wmap = float(os.environ.get("F5_WMAP", "0"))
        self.uncond_map = os.environ.get("F5_UNCOND_MAP", "0") == "1"      # f5ctrl.sampler: guidance over-shoot remedies
        self.rescale = float(os.environ.get("F5_RESCALE", "0"))
        # generator_ablations sampler options (f5ctrl.sampler; unset = off = the computation above)
        gi = os.environ.get("F5_GI")                                        # "t_lo,w_lo": guidance interval
        self.gi = tuple(float(x) for x in gi.split(",")) if gi else None
        self.apg = float(os.environ["F5_APG"]) if os.environ.get("F5_APG") else None
        self.cfg_zero = int(os.environ.get("F5_CFGZ", "0"))
        self.use_refs = os.environ.get("F5_CTRL_REFS", "0") == "1"          # matched reference clip per sample
        if self.use_refs:
            self._load_refs()
            self.cfm = self.model.cfm                                         # its mel front end (f5base.mel_of)
        self.note = (f"{self.note}; ckpt {os.environ['F5_CTRL_CKPT']}, w {self.w}, w_map {self.wmap}, gi {self.gi}, "
                     f"apg {self.apg}, cfg_zero {self.cfg_zero}, refs {self.use_refs}")

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        torch = self.torch
        ch = self._chars(text, lang)
        states, mask = self.enc.encode([description])
        pooled = self.enc.pooled(states, mask)
        sec, how = self.Dur.predict_seconds(self.dur, pooled, [{"n_chars": len(ch), "n_syll": self.Dur.syllables(text),
                                                                "lang": lang, "description": description}])[0]
        self._count(f"duration_{how}")
        d = self._clamp(int(round(sec * self.B.FPS)), len(ch))
        ver = int(self.meta.get("map_version", 1))                         # the map the checkpoint was trained with
        m = self.maps.from_description(description, d, ver, self.meta.get("map_opts"))
        for g, ix in self.maps.groups(ver).items():
            if np.any(m[:, ix] != 0):
                self._count(f"map_{g}")
        n = len(ks)
        opts = dict(nfe=self.nfe, w=self.w, w_map=self.wmap, uncond_map=self.uncond_map, rescale=self.rescale,
                    gi=self.gi, apg=self.apg, cfg_zero=self.cfg_zero)
        if self.use_refs:                       # one sample per pass: every reference has its own length (F5 is not
            gen = self.B.numbers_to_words(text, lang)    # padding-invariant, see _ONE_AT_A_TIME)
            mels, rms_l = [], []
            for k in ks:
                rmel, n_ref, ref_text, rms = self._reference(description, lang, item_id, k, self.cfm)
                chk = self.B.prep_text(ref_text + gen, lang)
                total = max(n_ref + d, len(chk) + 1)
                if total != n_ref + d:
                    self._count("duration_raised_for_text")
                mk = np.zeros((total, m.shape[1]), dtype=m.dtype)              # prompt frames: nothing known
                mk[n_ref:n_ref + min(d, total - n_ref)] = m[:total - n_ref]
                mels += self.CS.sample(self.model, [chk], self.vmap, [total], states.float(), mask,
                                       torch.from_numpy(mk)[None], [seed + k], refs=[(rmel, n_ref)], **opts)
                rms_l.append(rms)
            st = {}
            wavs = self.S.finish(self.voc, mels, st)
            self.counts["samples"] += n
            self.counts["peak_scaled"] += st.get("peak_scaled", 0)
            return self._restore_level(wavs, rms_l)
        ctrl = torch.from_numpy(m)[None].expand(n, -1, -1)
        mels = self.CS.sample(self.model, [ch] * n, self.vmap, [d] * n, states.expand(n, -1, -1).float(), mask.expand(n, -1),
                              ctrl, [seed + k for k in ks], **opts)
        st = {}
        wavs = self.S.finish(self.voc, mels, st)
        self.counts["samples"] += n
        self.counts["peak_scaled"] += st.get("peak_scaled", 0)
        return [(w, self.B.SR) for w in wavs]
