import sqlite3
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core import data
from tests.conftest import ROWS


def test_load_fixture_rows(db):
    con = data.connect(db)
    for r in ROWS:
        item = data.load_item(con, r["clip_id"])
        assert item["transcript"] == r["transcript"]
        assert isinstance(item["measure_json"], dict)
        assert isinstance(item["claims_json"]["claims"], list)
        assert isinstance(item["problems"], list)


def test_clip_ids_only_done(db):
    ids = data.clip_ids(data.connect(db))
    assert ids == sorted(r["clip_id"] for r in ROWS)
    assert "ta_pending_0001" not in ids


def test_clip_ids_language_filter(db):
    con = data.connect(db)
    assert data.clip_ids(con, "hindi") == sorted(r["clip_id"] for r in ROWS if r["language"] == "hindi")
    assert data.clip_ids(con, "tamil") == sorted(r["clip_id"] for r in ROWS if r["language"] == "tamil")
    assert "ta_pending_0001" not in data.clip_ids(con, "tamil")


def test_connect_is_read_only(db):
    with pytest.raises(sqlite3.OperationalError):
        data.connect(db).execute("DELETE FROM training_clips")


def test_connect_requires_path(monkeypatch):
    monkeypatch.setattr(data.settings, "DB_PATH", "")
    with pytest.raises(RuntimeError):
        data.connect()


def test_reference_text_removes_unintelligible():
    ref = data.reference_text(ROWS[0]["transcript"])
    assert "<" not in ref and "unintelligible" not in ref
    assert "गुफा नुमा बनाया हुआ" in ref


def test_reference_text_keeps_paired_tag_words():
    assert data.reference_text("हाँ <laugh>बहुत अच्छा</laugh> [breathing] ठीक") == "हाँ बहुत अच्छा ठीक"


def test_truncate_words():
    assert data.truncate_words("a  b\nc d", 3) == "a b c"
    assert len(data.truncate_words(" ".join(["w"] * 400)).split()) == 300


def _write_wavs(root: Path, clip_id: str, rates: list[int]) -> None:
    d = root / clip_id
    d.mkdir(parents=True)
    for k, sr in enumerate(rates):
        t = np.arange(int(0.5 * sr)) / sr
        sf.write(d / f"{k}.wav", 0.3 * np.sin(2 * np.pi * 220 * t), sr)


def test_load_generated_k1(tmp_path):
    _write_wavs(tmp_path, "c1", [24000])
    [(path, y, sr)] = data.load_generated(tmp_path, "c1")
    assert path.name == "0.wav" and sr == 24000
    assert y.dtype == np.float32 and len(y) == 8000


def test_load_generated_k3_native_rates(tmp_path):
    _write_wavs(tmp_path, "c3", [24000, 44100, 48000])
    out = data.load_generated(tmp_path, "c3")
    assert [p.name for p, _, _ in out] == ["0.wav", "1.wav", "2.wav"]
    assert [sr for _, _, sr in out] == [24000, 44100, 48000]
    assert all(len(y) == 8000 for _, y, _ in out)


def test_load_generated_gap_raises(tmp_path):
    _write_wavs(tmp_path, "c2", [24000, 24000])
    (tmp_path / "c2" / "0.wav").unlink()
    with pytest.raises(FileNotFoundError):
        data.load_generated(tmp_path, "c2")
