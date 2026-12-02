"""Clip index (clip_id -> parquet file and row) and audio loading.

The dataset keeps audio as 24 kHz FLAC bytes inside parquet files of ~450 rows with a single row group, so reading
one clip means reading that file's whole audio column (~80 MB). `ClipStore.load_audio` therefore caches the most
recently used files; for training, extract the pool once with `extract_audio` instead of reading parquets per step.
The parquets have since been removed (22,028 clips extracted to data/audio/ first); `load_audio` reads those files.

Audio is returned as the round-1 pipeline produced it: mono float32 at 16 kHz, polyphase resampling
(results/round1/zs_code/describe_clip.py: load / _resample).
"""
from __future__ import annotations

import io
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

SR = 16000
ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
INDEX_PATH = ROOT / "data" / "index" / "clip_index.tsv"
AUDIO_DIR = ROOT / "data" / "audio"


def build_index(dataset_dir: Path = DATASET, out: Path = INDEX_PATH) -> int:
    """Scan every parquet's clip_id column (no audio is read) and write `clip_id<TAB>relative path<TAB>row`."""
    import pyarrow.parquet as pq
    files = sorted(dataset_dir.glob("part*/rime_nb*/parts/*.parquet"))
    out.parent.mkdir(parents=True, exist_ok=True)
    n, seen = 0, set()
    with open(out, "w", encoding="utf-8") as f:
        for p in files:
            ids = pq.read_table(p, columns=["clip_id"]).column("clip_id").to_pylist()
            rel = p.relative_to(dataset_dir).as_posix()
            for row, cid in enumerate(ids):
                if cid in seen:
                    raise ValueError(f"duplicate clip_id {cid} in {rel}")
                seen.add(cid)
                f.write(f"{cid}\t{rel}\t{row}\n")
                n += 1
    return n


def load_index(path: Path = INDEX_PATH) -> dict[str, tuple[str, int]]:
    idx = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            cid, rel, row = line.rstrip("\n").split("\t")
            idx[cid] = (rel, int(row))
    return idx


def resample(y: np.ndarray, sr: int, to: int = SR) -> np.ndarray:
    if sr == to:
        return y.astype(np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), to)
    return resample_poly(y, to // g, int(sr) // g).astype(np.float32)


def decode(audio_bytes: bytes, to: int = SR) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    return resample(y.mean(axis=1), sr, to)


class ClipStore:
    def __init__(self, dataset_dir: Path = DATASET, index_path: Path = INDEX_PATH, cache_files: int = 2):
        self.dataset_dir = Path(dataset_dir)
        self.index = load_index(index_path)
        self._cache: OrderedDict[str, list] = OrderedDict()
        self._cache_files = cache_files

    def __contains__(self, clip_id: str) -> bool:
        return clip_id in self.index

    def _column(self, rel: str) -> list:
        if rel in self._cache:
            self._cache.move_to_end(rel)
            return self._cache[rel]
        import pyarrow.parquet as pq
        col = pq.read_table(self.dataset_dir / rel, columns=["audio_flac"]).column("audio_flac").to_pylist()
        self._cache[rel] = col
        while len(self._cache) > self._cache_files:
            self._cache.popitem(last=False)
        return col

    def load_audio(self, clip_id: str, sr: int = SR) -> np.ndarray:
        wav = AUDIO_DIR / f"{clip_id}.flac"           # extracted 16 kHz copy (the parquets were removed)
        if wav.is_file():
            import soundfile as sf
            y, file_sr = sf.read(str(wav), dtype="float32", always_2d=True)
            return resample(y.mean(axis=1), file_sr, sr)
        rel, row = self.index[clip_id]
        return decode(self._column(rel)[row], sr)

    def extract_audio(self, clip_ids: list[str], out_dir: Path, sr: int = SR) -> int:
        """Write `<out_dir>/<clip_id>.flac` (16-bit, `sr` Hz mono) for each clip, grouped by parquet file."""
        import soundfile as sf
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        by_file: dict[str, list[tuple[str, int]]] = {}
        for cid in clip_ids:
            rel, row = self.index[cid]
            by_file.setdefault(rel, []).append((cid, row))
        n = 0
        for rel in sorted(by_file):
            col = self._column(rel)
            for cid, row in by_file[rel]:
                dst = out_dir / f"{cid}.flac"
                if not dst.exists():
                    sf.write(dst, decode(col[row], sr), sr, subtype="PCM_16")
                n += 1
        return n
