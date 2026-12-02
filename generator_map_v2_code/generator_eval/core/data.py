"""Database rows, ground-truth audio and generated wavs."""
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf

from vendors import describe_clip
from core import settings

JSON_COLUMNS = ("measure_json", "claims_json", "problems", "describe_flags")
_TAG = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")


def connect(db: str | Path | None = None) -> sqlite3.Connection:
    """Open the dataset database read-only."""
    db = db or settings.DB_PATH
    if not db:
        raise RuntimeError("DB_PATH is not set (env GENEVAL_DB)")
    con = sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def clip_ids(con: sqlite3.Connection, language: str | None = None) -> list[str]:
    sql = "SELECT clip_id FROM training_clips WHERE status = 'done'"
    args: tuple = ()
    if language:
        sql, args = sql + " AND language = ?", (language,)
    return [r[0] for r in con.execute(sql + " ORDER BY clip_id", args)]


def load_item(con: sqlite3.Connection, clip_id: str) -> dict:
    """One training_clips row with its JSON columns parsed (empty -> None)."""
    row = con.execute("SELECT * FROM training_clips WHERE clip_id = ?", (clip_id,)).fetchone()
    if row is None:
        raise KeyError(clip_id)
    item = dict(row)
    for col in JSON_COLUMNS:
        item[col] = json.loads(item[col]) if item.get(col) else None
    return item


def reference_text(transcript: str) -> str:
    """The transcript with bracket tags removed and words between paired tags kept (SPEC 3.5)."""
    return " ".join(_TAG.sub(" ", transcript).split())


def truncate_words(text: str, n: int = settings.MAX_WORDS) -> str:
    """Keep the first n whitespace-separated words."""
    return " ".join(text.split()[:n])


def load_gt_audio(item: dict) -> tuple[np.ndarray, int]:
    """Ground-truth audio: 16 kHz mono float32 and the original sample rate."""
    if not settings.DATASET_DIR:
        raise RuntimeError("DATASET_DIR is not set (env GENEVAL_DATASET_DIR)")
    return describe_clip.load_db_audio(settings.DATASET_DIR, item["part"], item["clip_id"])


def count_generated(run_dir: str | Path, clip_id: str) -> int:
    """How many <k>.wav files a clip has in the run folder (0 if none), without reading audio."""
    return sum(1 for p in (Path(run_dir) / clip_id).glob("*.wav") if p.stem.isdigit())


def items_from_jsonl(path: str | Path) -> list[dict]:
    """Items without a database row (SPEC 3.4): one {"item_id", "language", "text", "description"} per line."""
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            item = json.loads(line)
            missing = {"item_id", "language", "text", "description"} - set(item)
            if missing:
                raise ValueError(f"{path}:{n}: missing {sorted(missing)}")
            items.append(item)
    return items


def generated_paths(run_dir: str | Path, clip_id: str) -> list[Path]:
    """`<run_dir>/<clip_id>/<k>.wav` for k = 0..K-1, in k order; raises if one is missing."""
    wavs = sorted((p for p in (Path(run_dir) / clip_id).glob("*.wav") if p.stem.isdigit()),
                  key=lambda p: int(p.stem))
    if [int(p.stem) for p in wavs] != list(range(len(wavs))) or not wavs:
        raise FileNotFoundError(f"{Path(run_dir) / clip_id}: expected 0.wav .. K-1.wav, got {[p.name for p in wavs]}")
    return wavs


def load_generated(run_dir: str | Path, clip_id: str) -> list[tuple[Path, np.ndarray, int]]:
    """`<run_dir>/<clip_id>/<k>.wav` for k = 0..K-1 as (path, 16 kHz mono float32, native rate)."""
    return [(p, *load_wav(p)) for p in generated_paths(run_dir, clip_id)]


def wav_info(path: str | Path) -> tuple[int, float]:
    """(native sample rate, duration in s) from the file header, without decoding."""
    info = sf.info(str(path))
    return int(info.samplerate), info.frames / info.samplerate


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """A wav as (16 kHz mono float32 via describe_clip._resample, native sample rate)."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return describe_clip._resample(y.mean(axis=1), int(sr)), int(sr)
