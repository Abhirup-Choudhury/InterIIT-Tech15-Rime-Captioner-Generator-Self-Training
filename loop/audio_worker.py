"""CPU audio work of the loop, run in a process pool whose workers import the GENERATOR side only.

Why a separate pool: the generator's DSP package is called `dsp`, and so is the rubric's (rime_rubric_v3/dsp); they
cannot share one process. Everything here is CPU (Praat / numpy / ONNX), so a pool also gives the parallelism.

Tasks (each takes and returns plain picklable data):
  measure(y, sr, transcript)                 describe_clip.analyse -> the measurement dict (features.sqlite format)
  dsp_stage(y, sr, description, text, seed)  the shipped "safe" recording DSP (rule converter cp -> grounded atomics
                                             -> generator_dsp render: onset, loudness, room, noise, channel)
  asr(y, sr, language, text)                 IndicConformer transcript + CER against the native-script text
  embed(y, sr)                               ECAPA speaker embedding (192,)
  generated(y, sr, description, text, lang, seed, dsp=True)   all of the above for one generated sample, in order:
                                             DSP stage -> measure -> ASR/CER -> ECAPA; returns the processed audio too

    pool = make_pool(n);  fut = pool.submit(generated, y, 24000, desc, text, "hindi", seed)
"""
from __future__ import annotations

import functools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "generator_map_v2_code"
SR16 = 16000


def _init_worker() -> None:
    """Worker start-up: the generator side's import roots, single-threaded numeric libraries, CPU-only torch."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                       # ASR / ECAPA on CPU: the GPUs belong to the trainer
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for p in (GEN / "generator_eval", GEN / "generator_claims", GEN / "generator_dsp", ROOT / "loop" / ".deps"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p)) if p.name != ".deps" else sys.path.append(str(p))
    import torch
    torch.set_num_threads(1)
    _limit_onnx()


def _limit_onnx(threads: int = 1) -> None:
    """IndicConformer builds 28 ONNX sessions, each with its own pool of 64 threads (1,800 threads per worker, and ASR
    went from 0.3 s to 9 s per clip under load). Greedy CTC needs only the encoder and the CTC decoder: sessions are
    created on first use (the 26 unused ones never), each with one thread and no spinning. 3.4x the throughput of the
    CPU stage with identical transcripts."""
    import onnxruntime as ort
    if getattr(ort.InferenceSession, "_loop_lazy", False):
        return
    real = ort.InferenceSession

    class LazySession:
        _loop_lazy = True

        def __init__(self, path, providers=None, **kw):
            self.path, self.session = path, None

        def run(self, *a, **k):
            if self.session is None:
                so = ort.SessionOptions()
                so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
                self.session = real(self.path, sess_options=so, providers=["CPUExecutionProvider"])
            return self.session.run(*a, **k)

    ort.InferenceSession = LazySession


def make_pool(n: int) -> ProcessPoolExecutor:
    import multiprocessing as mp
    return ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"), initializer=_init_worker)


def _to16k(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR16:
        return np.asarray(y, dtype=np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr, SR16)
    return resample_poly(np.asarray(y, dtype=np.float64), SR16 // g, sr // g).astype(np.float32)


# ---- measurement ---------------------------------------------------------------------------------------------------
def measure(y: np.ndarray, sr: int, transcript: str) -> dict:
    import json
    from vendors import describe_clip as dc                       # == rime_grpo/results/round1/zs_code/describe_clip.py
    m = dc.analyse(np.asarray(y, dtype=np.float32), sr, transcript)
    # plain JSON types (as the reward worker of GROW-RL stores it): the prompt builder and the rubric adapter re-read it
    return json.loads(json.dumps(m, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ---- the shipped recording DSP stage ---------------------------------------------------------------------------------
@functools.lru_cache(maxsize=4096)
def _atomics(description: str, text: str, language: str) -> tuple:
    """The shipped system's claims for the DSP stage: rule converter cp (generator_claims/conv/rules.py) ->
    structure() (describe_clip.to_structured, gender unknown) -> number-grounded atomics (rdsp.system.atomics)."""
    from conv import rules
    from conv.dsp_io import atomics_for_render
    from conv.schema import structure
    claims_json, _problems = structure(description, rules.parse(description), text, language)
    at, _removed = atomics_for_render(claims_json, description, ground=True)
    return tuple(at)


@functools.lru_cache(maxsize=1)
def _caps() -> dict:
    from conv.dsp_io import caps
    return caps("default")


def dsp_stage(y: np.ndarray, sr: int, description: str, text: str, seed: int, language: str = "hindi"
              ) -> tuple[np.ndarray, dict]:
    from conv.dsp_io import VARIANTS
    from core import data
    from dsp.render import render
    out, log = render(np.asarray(y, dtype=np.float64), sr, list(_atomics(description, text or "", language)),
                      data.reference_text(text or ""),
                      VARIANTS["safe"], _caps(), int(seed) & 0xFFFFFFFF)
    return np.asarray(out, dtype=np.float32), {"before": sum(v[0] for v in log["before"].values()),
                                                "after": sum(v[0] for v in log["after"].values())}


# ---- intelligibility / speaker -----------------------------------------------------------------------------------------
def asr(y: np.ndarray, sr: int, language: str, text: str) -> dict:
    from core import data
    from metrics import cer as C
    hyp = C.transcribe(_to16k(y, sr), language)
    return {"hyp": hyp, "cer": C.cer(data.reference_text(text or ""), hyp)}


def embed(y: np.ndarray, sr: int) -> np.ndarray:
    from metrics import diversity as D
    return D.embed(_to16k(y, sr))


def generated(y: np.ndarray, sr: int, description: str, text: str, language: str, seed: int, dsp: bool = True,
              speaker: bool = False) -> dict:
    """One generated sample: (DSP stage) -> measurement -> CER -> embedding. language: 'hindi' / 'tamil'."""
    from metrics import cer as C
    info = {}
    if dsp:
        y, info["dsp"] = dsp_stage(y, sr, description, text, seed, language)
    m = measure(y, sr, text)
    a = asr(y, sr, language, text)
    out = {"y16": _to16k(y, sr), "measure": m, "cer": a["cer"], "hyp": a["hyp"], "broken": bool(C.is_broken(a["cer"], m)),
           "pause_db": pause_db(y, sr, m.get("speech_segments_s")), **info}
    if speaker:                       # the loop embeds on the GPU instead (loop/speaker.py)
        out["emb"] = embed(y, sr)
    return out


def rendered(y: np.ndarray, sr: int, description: str, text: str, language: str, seed: int, dsp: bool = True) -> dict:
    """Phase 1 round trip: a rendering of a caption -> (DSP stage) -> measurement only."""
    info = {}
    if dsp:
        y, info["dsp"] = dsp_stage(y, sr, description, text, seed, language)
    return {"measure": measure(y, sr, text), **info}


def measure_file(path: str, transcript: str) -> dict:
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return measure(y.mean(axis=1), sr, transcript)


def pause_db(y: np.ndarray, sr: int, segs) -> float | None:
    """Median level of the pauses >= 0.25 s relative to loud speech (GROW reward_worker._pause_db, at 16 kHz)."""
    from dsp.audio import frames_db
    if not segs or len(segs) < 2:
        return None
    y16 = _to16k(y, sr)
    t, db = frames_db(y16, SR16)
    loud = np.percentile(db, 95)
    lev = []
    for (_a0, a1), (b0, _b1) in zip(segs[:-1], segs[1:]):
        if b0 - a1 < 0.25:
            continue
        msk = (t >= a1 + 0.03) & (t < b0 - 0.03)
        if msk.sum() >= 5:
            lev.append(float(np.median(db[msk] - loud)))
    return float(np.median(lev)) if lev else None
