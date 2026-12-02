import numpy as np
import pytest

from core import measure, settings
from metrics import cer


def test_danda_spacing_nfc_cer_zero():
    ref = "ज़रूर, आप कैसे हैं।"                                  # precomposed ज़ (U+095B)
    hyp = "ज़रूर  आप   कैसे हैं ॥"                     # decomposed ज + nukta, extra spaces, double danda
    assert ref != hyp
    assert cer.cer(ref, hyp) == 0.0


def test_normalise_keeps_scripts_removes_punct():
    text = '"नमस्ते," बोलो। ॥ “வணக்கம்”, நண்பா.'
    assert cer.normalise(text) == "नमस्ते बोलो வணக்கம் நண்பா"


def test_normalise_lowercases_latin():
    assert cer.normalise("OK  Google") == "ok google"


def test_cer_counts_errors():
    assert cer.cer("abcd", "abed") == pytest.approx(0.25)


def test_empty_reference_is_none_and_empty_hypothesis_is_one():
    assert cer.cer("। ,", "कुछ") is None
    assert cer.cer("नमस्ते", "") == 1.0


def test_is_broken():
    speech = {"speech_segments_s": [[0.0, 1.2]]}
    assert cer.is_broken(0.61, speech)
    assert not cer.is_broken(0.6, speech)
    assert cer.is_broken(0.1, {"speech_segments_s": [[0.0, 0.2]]})
    assert cer.is_broken(None, {"speech_segments_s": []})
    assert not cer.is_broken(None, speech)


def test_transcribe_clip_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(cer, "transcribe", lambda y, lang: calls.append(lang) or f"text-{lang}")
    y = np.zeros(1600, np.float32)
    assert measure.transcribe_clip(y, "hindi") == "text-hindi"
    assert measure.transcribe_clip(y, "hindi") == "text-hindi"
    assert measure.transcribe_clip(y, "tamil") == "text-tamil"
    assert calls == ["hindi", "tamil"]


def test_load_asr_without_model_says_how_to_fetch(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "INDICCONFORMER_DIR", tmp_path / "none")
    cer.load_asr.cache_clear()
    with pytest.raises(FileNotFoundError, match="fetch_models"):
        cer.load_asr()
    cer.load_asr.cache_clear()
