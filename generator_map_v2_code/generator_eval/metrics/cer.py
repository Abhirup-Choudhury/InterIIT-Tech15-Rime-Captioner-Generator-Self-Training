"""Intelligibility (SPEC 8): IndicConformer transcript, text normalisation, CER, broken samples."""
import functools
import hashlib
import importlib.util
import unicodedata

import jiwer
import numpy as np

from core import settings


def normalise(text: str) -> str:
    """NFC, remove every Unicode punctuation (P*) character, collapse whitespace, lowercase Latin."""
    t = unicodedata.normalize("NFC", text)
    t = "".join(c for c in t if not unicodedata.category(c).startswith("P"))
    return " ".join(t.split()).lower()


def cer(ref: str, hyp: str) -> float | None:
    """Character error rate of the normalised texts; None when the reference is empty after normalising."""
    r, h = normalise(ref), normalise(hyp)
    if not r:
        return None
    return float(jiwer.cer(r, h)) if h else 1.0


def speech_seconds(analysed: dict) -> float:
    return sum(e - s for s, e in analysed.get("speech_segments_s") or [])


def is_broken(cer_value: float | None, analysed: dict) -> bool:
    """CER above CER_BROKEN, or less than MIN_SPEECH_S of speech in analyse()."""
    return (cer_value is not None and cer_value > settings.CER_BROKEN) or speech_seconds(analysed) < settings.MIN_SPEECH_S


@functools.cache
def load_asr():
    """IndicConformer from MODELS_DIR, built from its own pinned model_onnx.py (CUDA if available, else CPU)."""
    d = settings.INDICCONFORMER_DIR
    code = d / "model_onnx.py"
    if not code.is_file():
        raise FileNotFoundError(f"{d} has no model; run: python -m scripts.fetch_models --only indicconformer")
    if hashlib.sha256(code.read_bytes()).hexdigest() != settings.INDICCONFORMER_CODE_SHA256:
        raise RuntimeError(f"{code} differs from the pinned INDICCONFORMER_CODE_SHA256")
    spec = importlib.util.spec_from_file_location("indicconformer_model_onnx", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IndicASRModel(mod.IndicASRConfig(ts_folder=str(d)))


def transcribe(y16k: np.ndarray, language: str) -> str:
    """CTC transcript of a 16 kHz mono clip, with the language given."""
    import torch
    wav = torch.from_numpy(np.ascontiguousarray(y16k, dtype=np.float32))[None]
    with torch.inference_mode():
        return load_asr()(wav, settings.ASR_LANG[language], settings.ASR_DECODING)
