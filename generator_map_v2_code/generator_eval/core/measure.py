"""Pin checks and the per-wav caches: analyse() measurements, ASR transcripts, ECAPA embeddings."""
import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

from core import settings
from metrics import cer, diversity
from vendors import describe_clip


class PinError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_pins(pins: dict[Path, str] = settings.PINS) -> None:
    """Raise PinError if any pinned file is missing or its SHA-256 differs."""
    bad = []
    for path, want in pins.items():
        if not Path(path).is_file():
            bad.append(f"{path}: missing")
        elif (got := sha256_file(path)) != want:
            bad.append(f"{path}: sha256 {got} != pinned {want}")
    if bad:
        raise PinError("pinned files changed:\n" + "\n".join(bad))


def _jsonable(x):
    """numpy scalars from analyse() -> plain Python."""
    return x.item() if hasattr(x, "item") else str(x)


def cache_path(kind: str, y16k: np.ndarray, *parts, ext: str = "json") -> Path:
    """CACHE_DIR/<kind>/<sha256 of the audio and parts>.<ext>"""
    h = hashlib.sha256(np.ascontiguousarray(y16k, dtype=np.float32).tobytes())
    h.update("|".join(map(str, parts)).encode())
    path = settings.CACHE_DIR / kind / f"{h.hexdigest()}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file and rename, so a parallel reader never sees half a file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def measure_clip(y16k: np.ndarray, native_sr: int, text: str) -> dict:
    """describe_clip.analyse on the 16 kHz copy, cached by audio, rate, text and the describe_clip pin."""
    path = cache_path("measure", y16k, native_sr, text, settings.PINS[settings.ROOT / "vendors/describe_clip.py"])
    if path.is_file():
        return json.loads(path.read_text())
    m = json.loads(json.dumps(describe_clip.analyse(y16k, native_sr, text), default=_jsonable))
    write_atomic(path, json.dumps(m))
    return m


def transcribe_clip(y16k: np.ndarray, language: str) -> str:
    """IndicConformer transcript, cached by audio, language, model revision and decoding."""
    path = cache_path("asr", y16k, language, settings.INDICCONFORMER_REVISION, settings.ASR_DECODING)
    if path.is_file():
        return json.loads(path.read_text())["text"]
    # A runaway generation (a TTS that never stops, up to minutes long) crashes the ONNX encoder. Only the first MAX_DURATION_S are
    # transcribed: against the short reference text that is still a huge CER (the sample is broken either way). A crash gives an empty transcript.
    y_asr = y16k[: int(settings.MAX_DURATION_S * 16000)]
    try:
        text = cer.transcribe(y_asr, language)
    except Exception as e:
        print(f"[eval] ASR failed on a {len(y16k) / 16000:.0f} s clip ({type(e).__name__}); transcript left empty", file=__import__("sys").stderr, flush=True)
        text = ""
    path.write_text(json.dumps({"text": text}, ensure_ascii=False))
    return text


def embed_clip(y16k: np.ndarray) -> np.ndarray:
    """ECAPA embedding, cached by audio and model revision."""
    path = cache_path("ecapa", y16k, settings.ECAPA_REVISION, ext="npy")
    if path.is_file():
        return np.load(path)
    e = diversity.embed(y16k)
    np.save(path, e)
    return e
