"""The loop's rewards. Every comparison goes through the rubric's own truth builder (`scoring.truth.build_clip`) and
scorer (`scoring.rubric.score_clip`), so tolerances, timing windows (+-0.25 s), credits (stated +1, near/unplaced +0.5,
missed 0, contradicted -1) and type weights are exactly the benchmark's.

Facts of an audio (measured)  = build_clip of a canonical clip whose measurements A come from describe_clip.analyse of
                                that audio (no metadata, no teacher): the rubric's DSP-derived facts.
Facts of a request            = build_clip of a canonical clip with NO measurements and the description's claims as the
                                (single) teacher run; its A2 metadata claims (gender, age_group) become metadata.
Facts as claims               = scoring.rubric.golden_claims (the rubric's own facts -> claims writer).

PHASE 1, captioner (one caption c of real clip x):   R_C = 0.6 S_claim + 0.4 S_audio + 0.2 L(words)
  S_claim  rubric raw score of c's claims against x's benchmark truth (all 13 types, planted items, NOT floored)
  S_audio  rubric raw score of facts(G(c)) as claims against facts(x), both measured with the same code: an omitted or
           wrong renderable fact makes the rendered audio disagree with x (missed / contradicted)
  L        1 up to 260 words, linear to 0 at 300, then negative with the same slope, floored at -1 (340 words)
PHASE 2, generator (one rollout y of request (text, description d)):
  S_rel_dsp  rubric raw score of facts(y) as claims against facts(d) restricted to code-measured atoms
             (audio facts d did not ask for are never penalised: unmatched claims cost nothing)
  S_rel_cap  rubric per-type scores of the frozen captioner's claims on y against facts(d) restricted to heard atoms,
             averaged with type weight x captioner reliability r_t (its per-type score on REAL audio in phase 1)
  CER gate, voice spread (ECAPA), dead-pause penalty: GROW-RL's group rule (generator_r2/r2/grow/train.py)
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "loop"))
from rubric_scorer import RubricScorer, _setup  # noqa: E402

_setup()
from configs import rubric_config as RC  # noqa: E402
from data.sources import adapt_team_rows  # noqa: E402
from scoring import rubric as RB  # noqa: E402
from scoring.judge import LexicalJudge  # noqa: E402
from scoring.truth import build_clip, facts_for_policy  # noqa: E402

REAL_CER = {"hindi": 0.042, "tamil": 0.091}          # GROW reward_worker: real eval recordings' CER per language
LANG = {"hindi": "hi", "tamil": "ta", "hi": "hi", "ta": "ta"}
AGE_RANGE = {"18-30": [18, 30], "30-45": [30, 45], "45-60": [45, 60], "60+": [60, 120]}
JUDGE = LexicalJudge()


def _code_atoms() -> set:
    import json
    from configs import paths
    reg = json.loads(Path(paths.ATOMS_FILE).read_text())
    atoms = reg.get("atoms", reg)
    return {a for a, s in atoms.items() if isinstance(s, dict) and s.get("filled_by") == "code"}


CODE_ATOMS = _code_atoms()


# ---- facts ------------------------------------------------------------------------------------------------------------
def measured_facts(cid: str, m: dict, language: str, transcript: str = "") -> dict:
    """Rubric truth (DSP facts only) of one audio from its describe_clip.analyse dict."""
    dsp = dict(m)
    segs = [dict(s) for s in (m.get("segments") or [])]
    paus = [{"start_s": a, "end_s": b, "duration_ms": int(round((b - a) * 1000))} for a, b in (m.get("pauses_s") or [])]
    man = [{"clip_id": cid, "language": language, "duration_s": float(m.get("duration_s") or 0.0),
            "transcript": transcript, "audio_path": ""}]
    clip = adapt_team_rows(man, [dict(dsp, clip_id=cid)], [{"clip_id": cid, "segments": segs}],
                           [{"clip_id": cid, "pauses": paus}] if m.get("pauses_s") is not None else [], [])[0]
    clip["metadata"] = {}
    return build_clip(clip)[0]


def request_facts(cid: str, claims: list, language: str, duration: float) -> dict:
    """Rubric truth of a REQUEST: the description's claims as the only teacher run, its metadata claims as metadata."""
    md = {}
    for c in claims:
        if c.get("polarity", "present") != "present" or c.get("hedged"):
            continue
        if c["atom"] == "gender" and c.get("value") in ("male", "female"):
            md["gender"] = c["value"]
        elif c["atom"] == "age_group" and c.get("value") in AGE_RANGE:
            md["age_range"] = AGE_RANGE[c["value"]]
    clip = {"clip_id": cid, "duration": float(duration), "language": LANG.get(language, language), "metadata": md,
            "measurements": {}, "transcript": "", "teacher": {"description": "", "runs": [claims], "second_model": None}}
    return build_clip(clip)[0]


def restrict(truth: dict, keep) -> dict:
    return {**truth, "facts": [f for f in truth["facts"] if keep(f)]}


def as_claims(truth: dict) -> list:
    return RB.golden_claims(truth)


def score(truth: dict, claims: list) -> dict | None:
    """score_clip without audio context, planted items or calibration (pure fact matching). None = no facts."""
    if not any(f["c"]["default"] > 0 for f in truth["facts"]):
        return None
    return RB.score_clip(truth, claims, JUDGE, policy="default", strict=False, ctx={}, planted=None,
                         calibration={}, tagger=None, description="")


# ---- phase 1 ----------------------------------------------------------------------------------------------------------
def length_term(words: int) -> float:
    if words <= 260:
        return 1.0
    return max(-1.0, (300.0 - words) / 40.0)


class CaptionerReward:
    W = {"claim": 0.6, "audio": 0.4, "length": 0.2}

    def __init__(self, scorer: RubricScorer, w_claim: float = 0.6, w_audio: float = 0.4, w_length: float = 0.2):
        self.W = {"claim": w_claim, "audio": w_audio, "length": w_length}
        self.rs = scorer
        self._gt_facts: dict[str, dict] = {}
        self.reliability = Reliability()

    def gt_facts(self, cid: str, m: dict, language: str) -> dict:
        if cid not in self._gt_facts:
            self._gt_facts[cid] = measured_facts(cid, m, language)
        return self._gt_facts[cid]

    def __call__(self, cid: str, claims: list | None, words: int, gen_measure: dict | None, gt_measure: dict,
                 language: str) -> dict:
        out = {"words": words, "length": length_term(words)}
        if claims is None:                                    # conversion failed: no reward (group handled upstream)
            return {**out, "failed": True}
        r = self.rs.score(cid, claims)
        out["claim"] = float(r["raw"]) if r["raw"] is not None else 0.0
        out["claim_score"] = float(r["score"]) if r["score"] is not None else 0.0
        out["per_type"] = r["per_type"]
        out["n_claims"] = len(claims)
        if gen_measure is not None:
            gt = self.gt_facts(cid, gt_measure, language)
            gen = measured_facts(cid + "#gen", gen_measure, language)
            s = score(gt, as_claims(gen))
            out["audio"] = float(s["raw"]) if s and s["raw"] is not None else 0.0
            out["audio_per_type"] = s["per_type"] if s else {}
        else:
            out["audio"] = None
        a = out["audio"] if out["audio"] is not None else 0.0
        wa = self.W["audio"] if out["audio"] is not None else 0.0
        out["reward"] = self.W["claim"] * out["claim"] + wa * a + self.W["length"] * out["length"]
        return out


class Reliability:
    """Rolling per-type score of the captioner on REAL audio (phase 1), clipped to [floor, 1]: r_t.
    The trainer adds every GPU's results (exchanged), so all processes hold the same table; it is checkpointed."""

    def __init__(self, window: int = 512, floor: float = 0.3):
        self.h = defaultdict(lambda: deque(maxlen=window))
        self.floor = floor

    def add(self, per_type: dict) -> None:
        for t, v in (per_type or {}).items():
            if v is not None:
                self.h[t].append(float(v))

    def r(self, t: str) -> float:
        v = self.h.get(t)
        if not v:
            return 0.5
        return float(min(1.0, max(self.floor, np.mean(v))))

    def table(self) -> dict:
        return {t: round(self.r(t), 3) for t in sorted(self.h)}

    def state(self) -> dict:
        return {t: list(v) for t, v in self.h.items()}

    def load_state(self, st: dict) -> None:
        self.h.clear()
        for t, v in (st or {}).items():
            self.h[t].extend(v)


# ---- phase 2 ----------------------------------------------------------------------------------------------------------
class GeneratorReward:
    W = {"dsp": 0.5, "cap": 0.2, "div": 0.2}

    def __init__(self, reliability: Reliability, div_gate: float = 0.5, dead_db: float = -55.0,
                 dead_pen: float = 1.0, cer_margin: float = 0.05, w_dsp: float = 0.5, w_cap: float = 0.2,
                 w_div: float = 0.2):
        self.W = {"dsp": w_dsp, "cap": w_cap, "div": w_div}
        self.rel = reliability
        self.div_gate, self.dead_db, self.dead_pen, self.cer_margin = div_gate, dead_db, dead_pen, cer_margin

    def sample(self, cid: str, req_claims: list, language: str, gen: dict, cap_claims: list | None) -> dict:
        """One rollout: gen = audio_worker.generated(...) result (measure, cer, broken, emb, pause_db)."""
        m = gen["measure"]
        dur = float(m.get("duration_s") or 0.0)
        req = request_facts(cid, req_claims, language, dur)
        audio = measured_facts(cid + "#gen", m, language)
        rd = score(restrict(req, lambda f: f["atom"] in CODE_ATOMS), as_claims(audio))
        out = {"dsp": float(rd["raw"]) if rd and rd["raw"] is not None else None,
               "dsp_per_type": rd["per_type"] if rd else {}, "cer": gen["cer"], "broken": gen["broken"],
               "pause_db": gen.get("pause_db"), "emb": gen["emb"], "language": language}
        heard = restrict(req, lambda f: f["atom"] not in CODE_ATOMS)
        if cap_claims is not None:
            rc = score(heard, cap_claims)
            if rc and rc["per_type"]:
                num = den = 0.0
                for t, v in rc["per_type"].items():
                    w = RC.TYPE_WEIGHTS[t] * self.rel.r(t)
                    num += w * v
                    den += w
                out["cap"] = num / den if den else None
                out["cap_per_type"] = rc["per_type"]
            else:
                out["cap"] = None
        else:
            out["cap"] = None
        return out

    def group(self, ss: list[dict]) -> tuple[np.ndarray, bool, dict]:
        """GROW-RL's group rule with our streams: z-score each stream in the group, weighted sum; a broken / high-CER
        rollout takes the group minimum on every stream; dead pauses cost a fixed penalty. -> (weights, kept, info)."""
        G = len(ss)

        def col(k):
            v = np.array([s[k] if s.get(k) is not None else np.nan for s in ss], dtype=np.float64)
            return np.where(np.isnan(v), np.nanmean(v) if np.isfinite(v).any() else 0.0, v)

        dsp, cap = col("dsp"), col("cap")
        e = np.array([s["emb"] for s in ss], dtype=np.float64)
        e /= np.linalg.norm(e, axis=1, keepdims=True).clip(1e-8)
        cos = e @ e.T
        thr = float(np.median(dsp)) if getattr(self, "div_relative", False) else self.div_gate
        gate = 1 / (1 + np.exp(-(dsp - thr) / 0.03))
        div = np.zeros(G)
        for i in range(G):
            others = [gate[j] * cos[i, j] for j in range(G) if j != i]
            div[i] = gate[i] * (1 - max(others)) if others else 0.0
        caps = [REAL_CER.get(s["language"], 0.1) + self.cer_margin for s in ss]
        bad = np.array([bool(s["broken"]) or (s["cer"] is not None and s["cer"] > c) for s, c in zip(ss, caps)])
        streams = {"dsp": dsp, "cap": cap, "div": div}
        if bad.any() and not bad.all():
            for k, v in streams.items():
                streams[k] = np.where(bad, v[~bad].min(), v)

        def z(v):
            sd = v.std()
            return (v - v.mean()) / sd if sd > getattr(self, "z_floor", 1e-6) else np.zeros_like(v)

        w = sum(self.W[k] * z(v) for k, v in streams.items())
        dead = np.array([s.get("pause_db") is not None and s["pause_db"] < self.dead_db for s in ss])
        w = w - self.dead_pen * dead                               # fixed penalty (GROW dead_penalty)
        kept = bool(np.abs(w).max() > 1e-6)
        if kept and getattr(self, "weighting", "z") == "softmax":
            # positive weights, mean 1: the fixed point is pi* ~ pi_ref * exp(R / tau) and the loss is bounded below
            e_ = np.exp((w - w.max()) / self.tau)
            w = G * e_ / e_.sum()
        off = ~np.eye(G, dtype=bool)
        return w, kept, {"dsp": float(dsp.mean()), "cap": float(cap.mean()), "div": float(div.mean()),
                         "cos": float(cos[off].mean()), "bad": int(bad.sum()), "dead": int(dead.sum()),
                         "cer": float(np.nanmean([s["cer"] if s["cer"] is not None else np.nan for s in ss]))}


def group_advantages(rewards: list[float], eps: float = 1e-4, std_floor: float = 0.0, clip: float = 0.0) -> tuple[list[float], bool]:
    """GRPO advantages within one clip's G captions; (advantages, has_spread).
    std_floor: a group whose rewards spread less than this is not stretched to a full-strength advantage."""
    r = np.asarray(rewards, dtype=np.float64)
    sd = r.std()
    if sd < 1e-9:
        return [0.0] * len(r), False
    a = (r - r.mean()) / (max(sd, std_floor) + eps)
    if clip > 0:
        a = np.clip(a, -clip, clip)
    return list(a), True
