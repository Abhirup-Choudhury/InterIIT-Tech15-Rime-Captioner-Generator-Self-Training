"""
describe_clip.py — describe ONE speech clip: DSP measurements + Qwen3.8-Omni-Flash (via OpenRouter)
=====================================================================================================

Ported from the Kaggle notebook `new-benchmark-task-77e2e (1).ipynb` (cell 2, "nb10" variant), restructured into a
single runnable script. Nothing is written to disk: everything is printed to the terminal.

HOW THE PIPELINE WORKS
----------------------
    clip_id (dataset/features.sqlite)                 audio file (audio/ + manifest.csv, legacy route)
       │                                                 │
       ▼                                                 ▼
  [1] DATA LOADING      metadata + measurements from   load → mono, 16 kHz, float32; DSP (measure, channel_room)
       │                the DB, audio from the parquet  recomputed
       ▼
  [3] PREPROCESSING     measurements → short bullet lines ("MEASURED" block of the user message)
       │
       ▼
  [4] LLM CALL #1       Qwen hears the audio + reads MEASURED → writes a free-text description in the style
       │ "describe"     of the reference ("PS") descriptions: voice quality, events, background, intent.
       │                Static system prompt (rules + references, cacheable) + per-clip user message + audio.
       ▼
  [5] POST-PROCESS      tidy typography; lint (hedges, banned jargon, wrong pitch numbers, native script)
       │
       ▼
  [6] LLM CALL #2       description + raw transcript (text only) → flat atomic "claims" JSON (readable keys),
       │ "convert"      Qwen3.7-Flash (JSON mode, explicit cache on the static system prompt); `expand` adds the
       │                language / gender claims from the metadata; validated with Claim / Description (section 7)
       ▼
  [7] OUTPUT            raw replies, description, JSON, API-call and credit tables printed to the terminal

METADATA: language, gender and age come from dataset/features.sqlite (`clips` row of the clip_id; read-only) or, for an
audio file, from audio/manifest.csv (row with clip_id == file name stem). A field that is present is stated in the
prompt as given; a missing one is left to Qwen to judge by listening. The transcript is transcript_raw, passed
unmodified; Qwen never transcribes. Exactly 2 API calls per run, both routed to Alibaba only (no fallbacks); request
settings per call are in REQUEST (section 1).

Torch / transformers are NOT needed. The notebook optionally used an AudioSet tagger (a ~350 MB download) to add
timed "laugh / cough / music" hints; Qwen hears those itself, so it is left out here.

USAGE (Git Bash)
----------------
    # put OPENROUTER_API_KEY=sk-or-v1-... in .env (or export it)
    PYTHONIOENCODING=utf-8 uv run python describe_clip.py hi_indicvoices_r_d4ce52d161f00642   # clip_id in the DB
    uv run python describe_clip.py <clip_id> -v                 # + MEASURED, full prompts (system + user)
    uv run python describe_clip.py <clip_id> --no-json          # describe call only
    uv run python describe_clip.py <clip_id> --no-credit-wait
    uv run python describe_clip.py audio/hi_vaa_000003.flac     # legacy: an audio file + audio/manifest.csv
    uv run python describe_clip.py                              # legacy: first file in ./audio

LOGGING: every step (0-13) prints a timestamped start line, what it found or did, and an "OK <step> (seconds)" line.
The raw model replies are always printed. API calls log the request, connection time, time to the first answer token,
tokens (cached / cache-write / audio / reasoning), the provider that served it, cost and the generation id (all read
from the response; header X-OpenRouter-Metadata). At the end: the outputs, a TIMING table, an API CALLS table and
CREDITS (per-call usage.cost + OpenRouter key / account state before and after; the account counter lags, so the script
waits up to 60 s for it unless --no-credit-wait).
"""

# =====================================================================================================================
# 1. IMPORTS & CONFIG
# =====================================================================================================================
from __future__ import annotations

import argparse
import base64
import csv
import glob
import io
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import openai
from pydantic import BaseModel, ValidationError

try:                                    # audio decoding (falls back to ffmpeg if missing)
    import soundfile as sf
except ImportError:
    sf = None
try:                                    # Praat pitch / HNR / jitter (falls back to a numpy pitch tracker if missing)
    import parselmouth
except ImportError:
    parselmouth = None

# ---- model / API
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "qwen/qwen3.8-omni-flash"                     # describe model (OpenRouter id): hears the audio
CONVERT_MODEL = "qwen/qwen3.7-flash"                  # convert model: text only, description -> claims JSON
API_KEY_ENV = "OPENROUTER_API_KEY"

# ---- behaviour
MAX_WORDS = 280                     # length cap given to the model for the description
TEMPERATURE = None                  # None = the model's default
CALL_TIMEOUT_S = 240                # a describe call that takes longer is stopped and retried once
# USD per million input / output tokens per model (used only when OpenRouter reports no usage.cost)
PRICE_PER_M = {MODEL: (0.15, 0.47), CONVERT_MODEL: (0.15, 0.47)}

# ---- request settings per call kind (see change.md). A retry after finish_reason "length" doubles max_tokens.
#  Both calls send a static system prompt (identical bytes for every clip) and a per-clip user message.
#  describe: implicit cache (no marker), streamed (Omni answers only when streamed), thinking capped at 1000 tokens.
#  convert:  no thinking, JSON mode (json_object: Qwen 3.7 Flash lists response_format, not structured_outputs).
#            Routed to Alibaba's explicit-cache endpoints (us-east-1 is implicit-cache only); the system block carries
#            a cache_control marker ("cache_control": True below). The first call shows cache_write_tokens, later
#            calls within 5 minutes show the same number as cached_tokens. A batch runner should send ONE convert
#            call alone before starting concurrent calls (the cache is written only after a response completes).
REQUEST = {
    "describe": {"model": MODEL, "max_tokens": 2000, "stream": True, "timeout": CALL_TIMEOUT_S,
                 "reasoning": {"effort": "none"},             # thinking capped at 800 tokens (was {"effort": "none"} as a speed test)
                 "provider": {"only": ["alibaba"], "allow_fallbacks": False}},
    "convert": {"model": CONVERT_MODEL, "max_tokens": 3000, "stream": False, "timeout": 60,
                "reasoning": {"effort": "none"},
                "response_format": {"type": "json_object"},
                "cache_control": True,
                "provider": {"only": ["alibaba"], "ignore": ["alibaba/us-east-1"], "allow_fallbacks": False}},
}
REASONING_CAP = {}   # describe thinking cap (was {} while reasoning was off). Warn when reasoning_tokens exceed this (then use "effort": "low" instead)
# ---- data: the dataset DB is the primary source (read-only); audio/ + manifest.csv is the legacy file route
DATASET_DIR = "dataset"
DB_PATH = os.path.join(DATASET_DIR, "features.sqlite")      # built by build_dataset_features.py; never written here
AUDIO_DIR = "audio"
MANIFEST_PATH = os.path.join(AUDIO_DIR, "manifest.csv")    # transcript + speaker metadata, one row per clip_id
AUDIO_EXT = (".flac", ".wav", ".mp3", ".ogg", ".m4a", ".opus", ".aac", ".webm")
SR = 16000                          # everything is analysed and sent at 16 kHz mono
VERBOSE = False                     # -v: also print the full prompts and the raw model replies
CREDIT_WAIT_S = 60                  # how long to wait for OpenRouter's usage counter to catch up after the calls


# =====================================================================================================================
# 1b. LOGGING (every line timestamped; every step timed)
# =====================================================================================================================
_T0 = time.perf_counter()


def log(msg: str = "", indent: int = 0) -> None:
    """One log line: wall-clock time, seconds since the script started, the message."""
    print(f"[{time.strftime('%H:%M:%S')} +{time.perf_counter() - _T0:7.2f}s] " + "    " * indent + msg, flush=True)


def log_block(title: str, text: str) -> None:
    """A long text (prompt, raw reply) between markers; used with -v."""
    print(f"----- {title} ({len(text):,} chars) " + "-" * 40 + f"\n{text}\n----- end of {title} " + "-" * 40, flush=True)


class Timer:
    """Times named steps: logs '>> step' when it starts and 'OK step  0.123 s' (or 'FAILED') when it ends, and keeps
    [{step, seconds, failed?}] for the timing table at the end."""

    def __init__(self):
        self.steps: list[dict] = []

    @contextmanager
    def step(self, name: str):
        log(f">> {name}")
        t0 = time.perf_counter()
        try:
            yield
        except BaseException as e:
            dt = time.perf_counter() - t0
            self.steps.append({"step": name, "seconds": round(dt, 4), "failed": True})
            log(f"FAILED {name} after {dt:.3f} s: {type(e).__name__}: {str(e)[:200]}")
            raise
        dt = time.perf_counter() - t0
        self.steps.append({"step": name, "seconds": round(dt, 4)})
        log(f"OK {name}  ({dt:.3f} s)")


def _step(timer: "Timer | None", name: str):
    """timer.step(name), or a do-nothing context when no timer is given (functions called from tests)."""
    return timer.step(name) if timer else nullcontext()


# =====================================================================================================================
# 2. DATA LOADING
# =====================================================================================================================
def find_audio(path: str | None) -> str:
    """The clip to describe: the given file, the first audio file in a given folder, or the first one in ./audio."""
    path = (path or AUDIO_DIR).strip().strip('"').strip("'")
    if os.path.isdir(path):
        found = sorted(os.path.join(d, x) for d, _, fs in os.walk(path) for x in fs if x.lower().endswith(AUDIO_EXT))
        if not found:
            sys.exit(f"no audio file ({', '.join(AUDIO_EXT)}) inside the folder {path}")
        path = found[0]
    if not os.path.isfile(path):
        sys.exit(f"audio file not found: {path!r}")
    return path



def _resample(y: np.ndarray, sr: int, to: int = SR) -> np.ndarray:
    """Polyphase resampling to `to` Hz (linear interpolation if scipy is missing)."""
    if sr == to:
        return y.astype(np.float32)
    try:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), to)
        return resample_poly(y, to // g, int(sr) // g).astype(np.float32)
    except Exception:
        t = np.arange(int(len(y) * to / sr)) * sr / to
        return np.interp(t, np.arange(len(y)), y).astype(np.float32)


def load(path: str) -> tuple[np.ndarray | None, int | None]:
    """(mono 16 kHz float32 samples, the file's original sample rate) or (None, None) if it cannot be decoded."""
    if sf is not None:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        return _resample(y.mean(axis=1), sr), int(sr)
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           capture_output=True)
        if r.returncode == 0 and r.stdout:
            return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768, None
    return None, None


# =====================================================================================================================
# 2b. METADATA (from audio/manifest.csv only; nothing is guessed)
# =====================================================================================================================
# nb2 age groups -> (low, high) years; used only when age_raw is empty
AGE_GROUPS = {"child": (4, 12), "teen": (13, 17), "young": (18, 29), "middle": (30, 49), "senior": (50, 90)}


@dataclass
class ClipMeta:
    """What the manifest knows about the clip. None = not in the manifest -> the model decides by listening."""
    clip_id: str
    in_manifest: bool = False
    language: Optional[str] = None            # "Hindi", "Tamil"
    gender: Optional[str] = None              # "female", "male"
    age: Optional[str] = None                 # from age_raw: "about 25" or "18–30"
    age_range: Optional[str] = None           # from age_group: "30–49" (only when age_raw is empty)
    transcript_raw: str = ""                  # the manifest's transcript_raw, unmodified ("" if missing)
    # DB route only, shown in the report (never sent to the model)
    scenario: Optional[str] = None            # "Read", "Conversation", "Extempore"
    source: Optional[str] = None              # "indicvoices", "kathbath", ...
    part: Optional[str] = None                # parquet file name holding the audio


def load_manifest_row(manifest: str, clip_id: str) -> dict:
    """The manifest row whose clip_id equals the file stem, or {} (no file / no row). Matching is on clip_id, not on
    the path column (it says .flac even for the local .ogg files)."""
    if not os.path.isfile(manifest):
        print(f"manifest not found: {manifest} (all metadata left to the model, no transcript)")
        return {}
    with open(manifest, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("clip_id") == clip_id:
                return row
    print(f"{clip_id} is not in {manifest} (all metadata left to the model, no transcript)")
    return {}


def meta_from_row(clip_id: str, row: dict) -> ClipMeta:
    """Manifest row -> ClipMeta. Empty values and 'unknown' become None."""
    def val(col: str) -> Optional[str]:
        v = (row.get(col) or "").strip()
        return None if not v or v.lower() in ("unknown", "na", "nan", "none") else v

    nums = [int(n) for n in re.findall(r"\d+", val("age_raw") or "")][:2]
    age = (f"{min(nums)}–{max(nums)}" if len(nums) == 2 else f"about {nums[0]}") if nums else None
    grp = AGE_GROUPS.get((val("age_group") or "").lower())
    gender = (val("gender") or "").lower()
    return ClipMeta(clip_id=clip_id, in_manifest=bool(row),
                    language=val("language"),
                    gender=gender if gender in ("female", "male") else None,
                    age=age,
                    age_range=f"{grp[0]}–{grp[1]}" if grp and not age else None,
                    transcript_raw=row.get("transcript_raw") or row.get("transcript") or "")


# =====================================================================================================================
# 2b. DATASET DB (dataset/features.sqlite, read-only; audio from the parquet files)
# =====================================================================================================================
DB_CLIP_COLS = ("clip_id", "part", "language", "source", "duration_s", "transcript", "transcript_raw", "gender",
                "age_group", "scenario", "decoded_duration_s")


def db_connect(db: str = DB_PATH) -> sqlite3.Connection:
    """Read-only connection (URI mode=ro): this script never writes the database."""
    if not os.path.isfile(db):
        sys.exit(f"dataset DB not found: {db} (build it with build_dataset_features.py, or pass --db)")
    path = os.path.abspath(db).replace("\\", "/")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def load_db_clip(con: sqlite3.Connection, clip_id: str) -> dict | None:
    """The clip's `clips` row joined with its `measurements` row (facts_text + measure_json), or None."""
    cols = ", ".join(f"c.{k}" for k in DB_CLIP_COLS)
    r = con.execute(f"SELECT {cols}, m.facts_text, m.measure_json FROM clips c "
                    "LEFT JOIN measurements m ON m.clip_id = c.clip_id WHERE c.clip_id = ?", (clip_id,)).fetchone()
    return dict(r) if r is not None else None


def meta_from_db_row(row: dict) -> ClipMeta:
    """DB row -> ClipMeta. language 'hindi' -> 'Hindi'; gender kept only for Female / Male ('Other' and 'Prefer not to
    say' are left to the model); age_group is a range ('18-30', '60+') stated as given; NULL -> None."""
    def val(col: str) -> Optional[str]:
        v = row.get(col)
        v = str(v).strip() if v is not None else ""
        return v or None

    gender = (val("gender") or "").lower()
    age_group = val("age_group")
    return ClipMeta(clip_id=row["clip_id"], in_manifest=True,
                    language=(val("language") or "").title() or None,
                    gender=gender if gender in ("female", "male") else None,
                    age=None,
                    age_range=age_group.replace("-", "–") if age_group else None,
                    transcript_raw=val("transcript_raw") or val("transcript") or "",
                    scenario=val("scenario"), source=val("source"), part=val("part"))


def parquet_path(dataset_dir: str, part: str) -> str:
    """dataset/part*/rime_nb*/parts/<part> (the layout build_dataset_features.parquet_files uses)."""
    hits = glob.glob(os.path.join(dataset_dir, "part*", "rime_nb*", "parts", part))
    if not hits:
        raise RuntimeError(f"parquet file {part} not found under {dataset_dir}/part*/rime_nb*/parts/")
    return hits[0]


def load_db_audio(dataset_dir: str, part: str, clip_id: str) -> tuple[np.ndarray, int]:
    """The clip's audio from its parquet row (`audio_flac` bytes), decoded exactly as build_dataset_features does:
    soundfile -> mono -> 16 kHz float32. Returns (y, original sample rate)."""
    import pyarrow.parquet as pq                                   # lazy: only the DB route needs it
    if sf is None:
        raise RuntimeError("soundfile is required to decode the parquet FLAC bytes (uv add soundfile)")
    path = parquet_path(dataset_dir, part)
    t = pq.read_table(path, columns=["clip_id", "audio_flac", "original_sample_rate"],
                      filters=[("clip_id", "==", clip_id)])
    if t.num_rows == 0:
        raise RuntimeError(f"{clip_id} is not in {path}")
    row = t.to_pylist()[0]
    y, sr = sf.read(io.BytesIO(row["audio_flac"]), dtype="float32", always_2d=True)
    y = _resample(y.mean(axis=1), int(sr))
    sr_file = row.get("original_sample_rate") or sr
    return y, int(sr_file)


# =====================================================================================================================
# 3. AUDIO PROCESSING (encoding the clip for the API)
# =====================================================================================================================
def to_wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    """Float samples -> in-memory 16-bit mono WAV file."""
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    return b.getvalue()


def wav_b64(y: np.ndarray) -> str:
    """The clip as base64 WAV (16 kHz mono 16-bit): what goes into the `input_audio` part of a Qwen call."""
    return base64.b64encode(to_wav_bytes(y)).decode()


# =====================================================================================================================
# 4. DSP TOOLS (what code can calculate)
# =====================================================================================================================
def _frame_db(y: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Level of each frame in dB re full scale."""
    n = max(1, 1 + (len(y) - win) // hop)
    fr = np.stack([y[i * hop: i * hop + win] for i in range(n)]) if len(y) >= win else y[None, :win]
    return 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-10)


def _pitch_numpy(y, sr, db, hop):
    """Fallback pitch tracker: (times, f0) of clearly periodic frames via autocorrelation, 60-500 Hz."""
    f0, tt, w2 = [], [], int(0.04 * sr)
    for k in np.where(db > db.max() - 20)[0]:
        x = y[k * hop: k * hop + w2]
        if len(x) < w2:
            continue
        x = (x - x.mean()) * np.hanning(len(x))
        ac = np.correlate(x, x, "full")[len(x) - 1:]
        lo, hi = sr // 500, sr // 60
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[0] > 0 and ac[lag] / ac[0] > 0.45:
            f0.append(sr / lag)
            tt.append(k * hop / sr + 0.02)
    return np.array(tt), np.array(f0)


def measure(y: np.ndarray, sr_file: int | None, transcript: str, sr: int = SR) -> dict:
    """Prosody numbers: speech segments, pauses, syllable rate, loudness, clipping, pitch (Praat or numpy),
    voice quality numbers (HNR, jitter) and per-phrase pitch / pace / level / onset."""
    win, hop = int(0.025 * sr), int(0.010 * sr)
    db = _frame_db(y, win, hop)
    t = np.arange(len(db)) * hop / sr

    # --- speech segments: frames within 30 dB of the loudest; gaps < 200 ms merged, segments < 120 ms dropped
    on = db > db.max() - 30
    segs, start = [], None
    for k, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = t[k]
        if not v and start is not None:
            end = t[k - 1] + win / sr
            if segs and start - segs[-1][1] < 0.2:
                segs[-1][1] = end
            elif end - start >= 0.12:
                segs.append([start, end])
            start = None
    pauses = [[round(float(a[1]), 2), round(float(b[0]), 2)] for a, b in zip(segs, segs[1:]) if b[0] - a[1] >= 0.2]

    # --- syllable rate: peaks of the smoothed loudness inside speech (rough, ±20 %)
    env = np.convolve(10 ** (db / 20), np.ones(5) / 5, mode="same")
    pk = [k for k in range(1, len(env) - 1) if env[k] > env[k - 1] and env[k] >= env[k + 1]
          and db[k] > db.max() - 25 and on[k]]
    pk = [p for i, p in enumerate(pk) if i == 0 or p - pk[i - 1] >= 8]       # >= 80 ms apart
    speech_s = sum(b - a for a, b in segs) or 1e-6

    out = {"duration_s": round(len(y) / sr, 2), "file_sample_rate_hz": sr_file,
           "speech_segments_s": [[round(float(a), 2), round(float(b), 2)] for a, b in segs[:10]],
           "pauses_s": pauses[:10], "syllables_per_s": round(float(len(pk) / speech_s), 1),
           "voice_to_background_db": int(round(float(np.percentile(db, 95) - np.percentile(db, 10)))),
           "clipped": bool(np.mean(np.abs(y) > 0.99) > 1e-3),
           "loudness_change_db": round(float(np.median(db[on][len(db[on]) // 2:]) - np.median(db[on][:len(db[on]) // 2])), 1)
           if on.sum() > 20 else None,
           "transcript_tags": sorted(set(re.findall(r"<(\w+)", transcript or "")) - {"pause"})}

    # --- pitch: Praat autocorrelation (+ HNR, jitter); numpy fallback
    f0, ft = None, None
    if parselmouth is not None:
        try:
            snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
            p = snd.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
            f0, ft = p.selected_array["frequency"], p.xs()
            ft, f0 = ft[f0 > 0], f0[f0 > 0]
            hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=60.0).values[0]
            hnr = hnr[hnr > -100]
            out["hnr_db"] = round(float(np.median(hnr)), 1) if len(hnr) else None
            pp = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 60, 500)
            out["jitter_pct"] = round(100 * parselmouth.praat.call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3), 2)
        except Exception as e:
            out["praat_error"] = type(e).__name__
    if f0 is None or len(f0) < 10:
        ft, f0 = _pitch_numpy(y, sr, db, hop)
    if len(f0) >= 10:                                   # fold octave jumps of the tracker back towards the median
        med0 = np.median(f0)
        f0 = np.where(f0 > 1.8 * med0, f0 / 2, np.where(f0 < 0.56 * med0, f0 * 2, f0))
        out["octave_jumps_fixed"] = int(np.sum(np.abs(np.log2(f0 / med0)) > 0.8))
        out.update(median_pitch_hz=int(round(np.median(f0))), pitch_p10_hz=int(round(np.percentile(f0, 10))),
                   pitch_p90_hz=int(round(np.percentile(f0, 90))),
                   pitch_range_semitones=round(float(12 * np.log2(np.percentile(f0, 90) / np.percentile(f0, 10))), 1))

    # --- per speech segment: pitch and its movement, pace, level, onset (what the reference descriptions talk about)
    per = []
    for a, b in segs[:10]:
        g = {"start_s": round(float(a), 2), "end_s": round(float(b), 2), "duration_ms": int(round(1000 * (b - a)))}
        sel = (ft >= a) & (ft <= b) if ft is not None and len(ft) else np.array([], bool)
        v = f0[sel] if len(sel) else np.array([])
        if len(v) >= 5:
            g["median_pitch_hz"] = int(round(np.median(v)))
            g["range_semitones"] = round(float(12 * np.log2(np.percentile(v, 90) / max(1.0, np.percentile(v, 10)))), 1)
            tv = ft[sel]
            head, tail = v[tv <= tv[0] + 0.3], v[tv >= tv[-1] - 0.3]
            body = v[(tv > tv[0] + 0.3) & (tv < tv[-1] - 0.3)]
            ref = np.median(body) if len(body) >= 3 else np.median(v)
            g["final_pitch_move_semitones"] = round(float(12 * np.log2(np.median(tail) / ref)), 1)
            g["initial_pitch_move_semitones"] = round(float(12 * np.log2(ref / np.median(head))), 1)
        fr_in = (t >= a) & (t <= b)
        g["level_db_vs_loudest"] = round(float(np.median(db[fr_in]) - np.percentile(db, 95)), 1) if fr_in.any() else None
        npk = sum(1 for k in pk if a <= t[k] <= b)
        g["syllables_per_s"] = round(float(npk / max(0.1, b - a)), 1)
        k0 = int(np.searchsorted(t, a))
        rise = next((j for j in range(k0, min(len(db), k0 + 15)) if db[j] >= np.median(db[fr_in]) - 3), k0 + 15) - k0 \
            if fr_in.any() else None
        g["onset"] = None if rise is None else ("abrupt" if rise <= 3 else "soft")
        per.append(g)
    out["segments"] = per
    return out


def channel_room(y: np.ndarray, segs: list, sr_file: int | None, sr: int = SR) -> dict:
    """Recording-axis numbers: bandwidth of the speech (phone band or wideband), noise floor and its character,
    reverberation estimate (how fast the level falls after each phrase end)."""
    n_fft, hop = 512, 160
    if len(y) < 4 * n_fft:
        return {}
    db = _frame_db(y, int(0.025 * sr), int(0.010 * sr))
    win = np.hanning(n_fft)
    S = np.abs(np.fft.rfft(np.stack([y[i: i + n_fft] * win for i in range(0, len(y) - n_fft, hop)]), axis=1)) ** 2 + 1e-14
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    fdb = 10 * np.log10(S.sum(axis=1))
    loud, quiet = fdb >= np.percentile(fdb, 70), fdb <= np.percentile(fdb, 15)
    smooth = lambda v: np.convolve(v, np.ones(5) / 5, mode="same")
    sp = smooth(10 * np.log10(S[loud].mean(axis=0)))          # speech spectrum (loud frames)
    nz = smooth(10 * np.log10(S[quiet].mean(axis=0)))         # noise spectrum (quiet frames)
    out = {}
    snr = float(np.percentile(db, 95) - np.percentile(db, 10))   # voice level above the noise floor

    # --- channel bandwidth: a phone codec or low-bitrate encoder leaves a sharp cut-off (a cliff of 25+ dB within
    # about a kilohertz, everything above it stays low). Natural speech falls off gradually: no cliff = wideband.
    def band(a, b):
        sel = (freqs >= a) & (freqs < b)
        return float(np.mean(sp[sel])) if sel.any() else -200.0

    best = (0.0, None)
    for fc in np.arange(2500, min(7200, sr / 2 - 600), 62.5):
        drop = band(fc - 600, fc - 100) - band(fc + 300, fc + 1300)
        rest = sp[freqs >= fc + 300]
        if len(rest) and rest.max() < band(fc - 600, fc - 100) - 15 and drop > best[0]:
            best = (drop, float(fc))
    lo_ok = np.where((sp > sp.max() - 25) & (freqs >= 50))[0]
    lo = float(freqs[lo_ok.min()]) if len(lo_ok) else None
    edge = None
    if best[1]:                                       # the cut-off itself: where the level is 10 dB below the passband
        pas = band(best[1] - 600, best[1] - 100)
        below = np.where((freqs >= best[1] - 600) & (freqs <= best[1] + 300) & (sp >= pas - 10))[0]
        edge = float(freqs[below.max()]) if len(below) else best[1]
    if (sr_file and sr_file <= 8000) or (edge and best[0] >= 25 and edge < 4500):
        fc = edge or 3400.0
        out["channel"] = f"narrowband, telephone-like: speech band cut off sharply near {fc / 1000:.1f} kHz"
    elif edge and best[0] >= 25:
        out["channel"] = f"band-limited: a sharp cut-off near {edge / 1000:.1f} kHz (compressed or low-bitrate channel)"
    else:
        ok = (sp > sp.max() - 50) & (freqs >= 100) & ((sp - nz > 6) if snr >= 15 else True)
        hi = float(freqs[np.where(ok)[0].max()]) if ok.any() and snr >= 45 else None   # only on a clean recording
        if hi and hi < 3000:
            out["channel"] = f"muffled: little speech energy above about {hi / 1000:.1f} kHz, no sharp cut-off"
        else:
            out["channel"] = "wideband: no band limit" + (f", speech energy up to about {hi / 1000:.1f} kHz"
                                                          if hi and hi >= 3000 else "")
    if lo and lo >= 250:
        out["channel"] += f"; little energy below about {int(round(lo, -1))} Hz"

    # --- noise floor: level and character (hum / hiss / mixed)
    out["noise_floor_below_voice_db"] = int(round(snr))
    if np.percentile(db, 10) < -75:
        out["background"] = "digital silence between words (no audible noise floor)"
    else:
        pq = S[quiet].mean(axis=0)
        low_share = float(pq[freqs < 200].sum() / pq.sum())
        centroid = float((pq * freqs).sum() / pq.sum())
        flat = float(np.exp(np.mean(np.log(pq[freqs > 100]))) / np.mean(pq[freqs > 100]))
        level = ("well below the voice" if snr >= 35 else "clearly audible under the voice" if snr >= 20
                 else "close to the voice level")
        kind = ("a low hum or rumble" if low_share > 0.5 else "a broadband hiss" if centroid > 2000 and flat > 0.25
                else "mixed background noise")
        out["background"] = f"{kind}, {level}"

    # --- reverberation: after the voice stops, how long the level takes to fall a further 20 dB (from 15 to 35 dB
    # below the phrase's last peak; the first 15 dB is the syllable itself dying away). 10 ms frames, 5 ms hop.
    if snr >= 30 and segs:
        d5 = _frame_db(y, int(0.010 * sr), int(0.005 * sr))
        depth = 20 if snr >= 45 else 10                       # measure 20 dB of decay only when the floor allows it
        falls = []
        for a, b in segs:
            if b > len(y) / sr - 0.25:
                continue
            k1, k0 = min(len(d5) - 1, int(b / 0.005)), max(int(a / 0.005), int(b / 0.005) - 50)
            if k1 - k0 < 6:
                continue
            kp = k0 + int(np.argmax(d5[k0:k1]))
            seg = d5[kp:min(len(d5), kp + 120)]
            t15 = np.where(seg <= d5[kp] - 15)[0]
            t_end = np.where(seg <= d5[kp] - 15 - depth)[0]
            if len(t15) and len(t_end):
                falls.append(5 * (int(t_end[0]) - int(t15[0])) * 20 / depth)   # ms per 20 dB
        if falls:
            t20 = int(round(np.median(falls)))
            out["reverb_decay_ms_per_20db"] = t20
            out["room"] = ("dry: the voice stops cleanly, no audible room tail" if t20 <= 60 else
                           "a short room tail after phrase ends (small room)" if t20 <= 140 else
                           "audible reverberation: the voice lingers after phrase ends")
    return out


def analyse(y: np.ndarray, sr_file: int | None, transcript: str) -> dict:
    """All DSP measurements of one clip in one dict."""
    f = measure(y, sr_file, transcript)
    try:
        f.update(channel_room(y, f["speech_segments_s"], sr_file))
    except Exception as e:
        f["channel_room_error"] = type(e).__name__
    return f


# =====================================================================================================================
# 5. PREPROCESSING: measurements -> prompt text
# =====================================================================================================================
def facts_text(f: dict) -> str:
    """The measurements as short bullet lines the model can turn into the references' wording."""
    L = [f"duration {f['duration_s']:.1f} s"]
    segs = f.get("speech_segments_s") or []
    if segs:
        L.append("speech stretches (breath groups / phrases): " + ", ".join(f"{a:.2f}–{b:.2f} s" for a, b in segs))
    ps = [(a, b) for a, b in f.get("pauses_s", [])]
    L.append("pauses: " + (", ".join(f"{int(round(1000 * (b - a)))} ms at {a:.2f}–{b:.2f} s" for a, b in ps)
                           if ps else "none of 200 ms or more"))
    if f.get("median_pitch_hz"):
        L.append(f"median pitch {f['median_pitch_hz']} Hz; 10th–90th percentile {f['pitch_p10_hz']}–{f['pitch_p90_hz']} Hz, "
                 f"i.e. a range of about {f['pitch_range_semitones']:.1f} semitones")
    for g in f.get("segments", []):
        bits = [f"{g['start_s']:.2f}–{g['end_s']:.2f} s"]
        if g.get("median_pitch_hz"):
            mv = g.get("final_pitch_move_semitones", 0) or 0
            bits.append(f"pitch {g['median_pitch_hz']} Hz, range {g['range_semitones']:.1f} st, phrase end "
                        + ("level" if abs(mv) < 1 else f"{'rises' if mv > 0 else 'falls'} about {abs(mv):.0f} "
                           f"semitone{'' if round(abs(mv)) == 1 else 's'}"))
        bits.append(f"{g['syllables_per_s']:.1f} syllables/s")
        if g.get("onset"):
            bits.append(f"{g['onset']} onset")
        if g.get("level_db_vs_loudest") is not None and g["level_db_vs_loudest"] < -8:
            bits.append("quieter than the rest")
        L.append("phrase " + ", ".join(bits))
    pitched = [g for g in f.get("segments", []) if g.get("median_pitch_hz")]
    if len(pitched) >= 2:      # ready-made wording, so the model does not compare phrase medians itself
        lo = min(pitched, key=lambda g: g["median_pitch_hz"])
        hi = max(pitched, key=lambda g: g["median_pitch_hz"])
        L.append(f"pitch by phrase: highest {hi['median_pitch_hz']} Hz at {hi['start_s']:.2f}–{hi['end_s']:.2f} s, "
                 f"lowest {lo['median_pitch_hz']} Hz at {lo['start_s']:.2f}–{lo['end_s']:.2f} s")
    L.append(f"overall pace about {f['syllables_per_s']:.1f} syllables a second (an estimate, +-20 %)")
    lc = f.get("loudness_change_db")
    if lc is not None:
        L.append("overall loudness " + ("level: no change from the first half to the second" if abs(lc) < 3 else
                                        f"{'rises' if lc > 0 else 'falls'} by about {abs(lc):.0f} dB from the first half to the second")
                 + " (only the phrases marked 'quieter than the rest' are quieter)")
    for k, lab in (("channel", "channel"), ("background", "noise floor"), ("room", "room")):
        if f.get(k):
            L.append(f"{lab}: {f[k]}")
    if f.get("clipped"):
        L.append("the loudest syllables are clipped (distortion)")
    if f.get("transcript_tags"):
        L.append("annotators tagged in the transcript: " + ", ".join(f["transcript_tags"]) + " (so there is background sound)")
    return "\n".join("- " + x for x in L)


# =====================================================================================================================
# 6. LLM PROMPTS
# =====================================================================================================================
# Both calls use a STATIC system prompt (identical bytes for every clip, so the provider can cache it) and a per-clip
# user message. Nothing clip-specific, not even the language, appears in a system prompt (see prompts_plan.md).

# Three reference ("PS") descriptions: the model copies their style, register and layout.
PS_REFERENCES = """Hindi, 9.2 s. Channel and space: a narrowband mobile call, band-limited to about 300–3400 Hz, with a codec that turns sibilants into a diffuse hiss and clips the loudest syllables softly, adding a buzz of odd harmonics on each stressed vowel. Behind the voice, a kitchen: a steady low hum, and from 7.0 s a pressure-cooker whistle. The voice: a woman around sixty, eastern Hindi with Bhojpuri vowel quality (centralised schwa, lengthened final vowels), median pitch near 185 Hz, firm modal phonation with a pressed edge: strong second and third harmonics, almost no breath noise, a dark, chesty resonance with low formants for a female voice.
0.0–3.9 s, enumeration. She reads a grocery list as a repeated cell: clean plosive onset, short continuant, termination with a fall of about two semitones, five cells at a nearly isochronous period of 720 ms. Pitch stays within three semitones and loudness is flat; the voice is smooth and the rhythm repetitive. The intent is purely functional: she is reading to someone who is writing it down.
3.9–4.6 s, rupture. She stops mid-word on an open vowel, which does not terminate but is cut by a glottal closure, followed by a sharp nasal exhalation, a 180 ms noise band centred near 1.5 kHz. The register drops a fourth and the source changes to creaky voice on "arre": a pulse rate near 40 Hz, rough and with no clear pitch. "woh toh bhool hi gayi" is spoken slowly, each syllable about 60% longer than in the list, with a gradual return from creak to modal voice over the phrase; the subtext is self-reproach, aimed at herself rather than at the listener.
5.6–6.4 s, laughter. Three closed-mouth pulses of about 180 ms, nasal and breathy, high (around 320 Hz) and descending across the three, joined by a voiced, breathy hum between them: a self-mocking laugh that releases the tension of the previous gesture.
7.0–9.2 s, speaking up over the whistle. The whistle enters as a quasi-periodic tone rising from about 1.8 to 2.4 kHz over two seconds with a noisy halo; through the phone band it sits among her upper formants. She answers it by raising her level by roughly 6 dB, tensing her vowels (the first formant rises, the voice brightens) and widening her range to about an octave. The last word is lengthened and carries a fall-rise, ending warmer, breathier and slower: a cadence that closes the clip.

Tamil, 8.4 s. Channel and space: a laptop microphone at roughly 40 cm in a small room with tiled walls; early reflections inside 10 ms colour the voice with a boxy band around 200–400 Hz, and a ceiling fan adds a steady rumble near 50 Hz with a faint periodic whoosh every 0.4 s. The voice: a man in his early twenties, Chennai Tamil with English technical vocabulary, median pitch about 150 Hz but a wide range, modal phonation under high subglottal pressure: bright, forward resonance with strong energy from 2 to 4 kHz and slightly nasalised vowels.
0.0–2.8 s, acceleration. A narrative gesture that speeds up: the syllable rate climbs from about 5 to 8 per second, the rhythm is clipped, with abrupt aspirated releases on the stops. The English words ("full toss", "no-ball") sit on higher, longer stressed syllables and stick out of the Tamil as rhythmic accents. Pitch rises in steps of roughly a semitone per phrase, loudness grows, and the energy concentrates in the upper harmonics, so the spectrum brightens as the excitement builds.
3.5–5.9 s, reversal. A dry alveolar click, a broadband transient of about 15 ms, cuts the flow. "enna da idhu" arrives in a new register: low, slow (syllable durations doubled), vowels stretched under a flattened falling contour; the voice darkens, the upper harmonics thin out, and a touch of creak appears on the final vowel. Mock disbelief, performed for the friend.

Read sentence, Hindi, 5.8 s. A woman in her thirties reading a prompt, median pitch about 210 Hz, range five semitones, clear modal voice, relaxed. Two breath groups, 0.0–2.7 s and 3.05–5.8 s, with a 350 ms pause at the comma and one 180 ms inhale in it. Pitch falls gently across each group, 4.5 syllables a second, soft onsets, no emphasis anywhere. Close microphone, about 15 cm, a treated room, no reverberation, noise floor well below the voice. Reading for a corpus, addressed to nobody. Nothing else happens."""

# LLM call #1, system message (static). Slots: __MAX_WORDS__ (a constant) and __REFERENCES__.
_DESCRIBE_SYSTEM_TEMPLATE = """You are an expert phonetician. For each clip you receive the audio, signal measurements (MEASURED) and a transcript, and you write one reference description of what you hear, for a speech-description benchmark. Listen to the whole clip before writing.

# WHAT GOES IN

1. From MEASURED (given in the user message): MEASURED is correct and wins over your hearing. Every number, every time, every pitch movement and every louder or quieter stretch comes from it; nothing measurable comes from anywhere else. Round as the references do: "about 210 Hz", "five semitones", "a 350 ms pause", "4.5 syllables a second", "0.0–2.7 s".

2. From LISTENING, with no numbers: the speaker's gender and age; voice quality (modal, breathy, creaky, pressed, tense) and where it changes; resonance (dark or bright); stressed or lengthened words; vocal events (inhales, laughs, clicks, filled pauses); background sounds and how the voice reacts to them; an accent only from cues you can hear (vowel quality, retroflexion, intonation), named as a variety of the language ("eastern Hindi", "Chennai Tamil"). If SPEAKER METADATA gives a field, state it as given and do not contradict it.

3. From the WORDS and how they are said, the intent: who is addressed (reading a prompt to nobody, describing a picture to the recorder, talking to a friend, thanking a caller ...); the purpose and attitude in a few words; a hidden meaning only when voice and words disagree; and whether intent or delivery changes across the clip, with the time if it does.

# HOW TO COPY MEASURED (write these exact shapes)

- Pause: "a <length> ms pause at <start>–<end> s", both taken from the same entry of the "pauses" line. A pause has its own times; never give a pause the times of the phrase before or after it.
  Wrong: "0.0–0.6 s, a 770 ms pause". Right: "a 770 ms pause at 0.6–1.3 s".
- Breath groups: their times come from the "speech stretches" line. With more than three, give the count and the pauses only: "Six breath groups, with pauses of 770 ms at 0.6–1.3 s, 880 ms at 3.0–3.8 s ...".
- Pitch rise or fall: only where a phrase line says "phrase end rises" or "phrase end falls", at that phrase's time. "phrase end level" everywhere means no rise and no fall: say the contour is level. A higher or lower phrase comes from the "pitch by phrase" line, with its number and time: "highest, about 205 Hz, at 7.3–8.4 s".
- Quieter: only the phrases marked "quieter than the rest", named by their time range, never by their words. "overall loudness level" means no change across the clip; do not contradict it.
- Onsets: "soft onset" or "abrupt onset" exactly as the phrase lines give them, with the phrase's start time.
- Channel, noise floor, room: from those lines, in their words. No microphone distance, room dimensions or other number that MEASURED does not give.
- The numbers inside the REFERENCE DESCRIPTIONS below belong to other clips. Copy their style, never their numbers.

# LAYOUT

Short layout, when nothing changes (one read or spoken stretch, steady delivery). ONE paragraph:
"<what it is>, LANGUAGE, DURATION s." then speaker and voice, breath groups and pauses, contour, pace and onsets, channel, room and noise floor, purpose and addressee, and the final sentence "Nothing else happens."
<what it is> comes from what you hear: Read sentence, Picture description, Spontaneous speech, Conversation, Phone call.

Long layout, when something changes (a vocal event, a register or pace change, a reaction to a background sound):
"LANGUAGE, DURATION s. Channel and space: ... The voice: ..." then one block per gesture, each opening "<start>–<end> s, <name of the gesture>." with what happens in it and, where it changes, the intent.

LANGUAGE and DURATION are given in the user message. Write them exactly as given.

# STYLE

Telegraphic noun phrases joined by commas and colons, as in the references. Committed wording: every sentence states one reading. At most __MAX_WORDS__ words. Match the references' register, sentence shapes, density and layout; do not copy their phrases.

# DO
- Age as ONE decade: "a man in his thirties", "a woman around sixty".
- Name every background sound you hear and say how the voice reacts to it, or that it does not.
- Give a time for every event and every change, taken from MEASURED where it has one.
- End the short layout with exactly "Nothing else happens."
- Quote at most two spoken words or short phrases in the whole description, in Latin letters, in double quotes. Refer to every other phrase by its time.

# DO NOT
- Do not hedge: never "maybe", "likely", "seems", "appears", "possibly", "suggests", or "X or Y" between two readings. Pick the one you hear and drop the other. Wrong: "a hum or rumble", "twenties or thirties", "a superior or client". Right: "a low hum", "a man in his twenties", "a superior".
- Do not invent numbers. A pitch, time, pause length, rate, level, distance or frequency that is not in MEASURED does not appear. Wrong: "a 180 ms inhale" when MEASURED lists no such event; "about 15 cm" when MEASURED gives no distance.
- Do not describe a pitch movement, a louder or quieter stretch, or an onset that MEASURED does not list, and do not move one to another phrase.
- Do not name a city, district or state as the accent. Wrong: "Delhi Hindi". Right: "western Hindi".
- Do not mention sampling rate, HNR, jitter, decibel ratios, "measured", "signal analysis" or the transcript.
- Do not transcribe the clip or write native script.
- Do not restate the transcript's meaning at length; the words matter only for intent.
- Do not add headings, bullet points, a title, or anything before or after the description.

# REFERENCE DESCRIPTIONS (style only; their numbers belong to other clips)
<<<
__REFERENCES__
>>>

# RULES THAT MATTER MOST
1. Numbers, times, pitch movements, quieter stretches and onsets: only from MEASURED, at the times MEASURED gives.
2. A pause is written with its own times from the "pauses" line.
3. One reading per fact: no "or", no "likely".
4. At most two quoted words or phrases.

Reply with the description only."""
DESCRIBE_SYSTEM = _DESCRIBE_SYSTEM_TEMPLATE.replace("__MAX_WORDS__", str(MAX_WORDS)).replace("__REFERENCES__", PS_REFERENCES)

# LLM call #1, user message (per clip). The text comes first, the audio block after it (see _one_call).
DESCRIBE_USER = """LANGUAGE: {language}
DURATION: {duration}

SPEAKER METADATA (state as given, do not contradict):
{metadata}

MEASURED:
{measured}

TRANSCRIPT ({language}; for meaning only, do not transcribe): {transcript}
{unknown_lang}Describe the attached clip. Every number, time, pitch movement and quieter stretch comes from MEASURED; each pause keeps its own times; one reading per fact."""

# Inserted (as its own line) before "Describe the attached clip." when the language is not known.
UNKNOWN_LANG_NOTE = ("The language is not given: identify it by listening and write its name (Hindi, Tamil, English ...) "
                     "in the LANGUAGE slot of the first sentence.")
NO_METADATA_LINE = "- none given; decide by listening"


def metadata_block(meta: ClipMeta) -> str:
    """The SPEAKER METADATA lines: one per known field (gender, age or age range). Language has its own slot, so it is
    not repeated here. Nothing known -> NO_METADATA_LINE."""
    lines = []
    if meta.gender:
        lines.append(f"- gender: {meta.gender}")
    if meta.age:
        lines.append(f"- age: {meta.age} years")
    elif meta.age_range:
        lines.append(f"- age range: {meta.age_range} years")
    return "\n".join(lines) if lines else NO_METADATA_LINE


def speaker_prompt_parts(meta: ClipMeta) -> tuple[str, str, str]:
    """The decision system, kept for helper/dsp_helper.py: (metadata block stated as given, the fields left to the
    model's listening as 'gender, age', the language or 'unknown')."""
    listen = [k for k, v in (("gender", meta.gender), ("age", meta.age or meta.age_range)) if not v]
    return metadata_block(meta), ", ".join(listen), meta.language or "unknown"


# LLM call #2, system message (static; built in section 7 once ATOMIC_REGISTRY and DEFAULT_UNIT exist).
# Slots: __DEFAULT_UNITS__ (rendered from DEFAULT_UNIT) and __REGISTRY__ (rendered from ATOMIC_REGISTRY).
_CONVERT_SYSTEM_TEMPLATE = """You convert a phonetic description of a speech clip into atomic claims: one checkable fact per claim, as JSON. Your output is checked by a program, so follow the format exactly.

# OUTPUT

One JSON object: {"claims": [ ... ]}. Each claim is an object with these keys:

id      (required) exactly one ID from the REGISTRY below. Never invent, rename or pluralise an ID. If no ID fits a fact, leave that fact out.
label   (required) 1-3 lowercase words naming the fact. When the fact has no number, the label carries the answer: "woman", "creaky voice", "no reverberation". Times go in start/end, numbers in value, quoted words in span; none of them go in the label.
        Wrong: "soft start at 1.34 s", "less energy in ji dhanyavaad", "up to 8 khz". Right: "soft onset", "quieter", "band edge".
value   only when the fact has a number. A string with the number as written in the description: "185", "0.7", "50-70". "about 210 Hz" gives "210"; "three semitones" gives "3"; "8 kHz" gives "8" with unit kHz (do not convert units). Ages are a range of years: "twenties" gives "20-29", "around sixty" gives "60", "early forties" gives "40-44".
unit    only together with value, and only when it differs from the DEFAULT UNITS below. One of: st, ms, s, Hz, kHz, dB, syll_per_s, count, years, pct.
start, end   seconds, as numbers: only when the description writes a time for THIS fact ("0.0-3.9 s", "from 7.0 s", "a 230 ms pause at 1.49-1.72 s"). Write both or neither; a single instant ("at 1.34 s") gives the same number for both. A whole-clip fact has no start or end. Never take the times of a neighbouring phrase: in "0.0-0.6 s, a 770 ms pause" the times belong to the phrase, not the pause, so that pause_duration has no start or end.
event   a short lowercase sound name ("laughter", "inhale", "click", "pressure cooker whistle", "low hum"). Required on every event_* and environmental_* / steady_background_sound / acoustic_silence claim. Not on other claims.
span    the spoken words a claim is tied to, copied exactly as the description quotes them (Latin letters, without the quote marks). Only when the description quotes words for that fact.

# KNOWN FIELDS

The user message lists KNOWN fields. Never write a claim for a KNOWN field: "language" means no language claim, "gender" means no speaker_gender claim. The program adds those claims itself from the clip's metadata. When "gender" is not listed, write speaker_gender from the description as usual. The language is never a claim.

# HOW TO SPLIT

- One atomic fact per claim. A sentence stating several facts gives several claims (one phrase may give two claims).
  "A woman around sixty" -> speaker_gender {label: woman} and speaker_age_range {label: around sixty, value: 60}.
  "a 230 ms pause at 1.49-1.72 s" -> pause_location {start, end} and pause_duration {value: 230, start, end}.
- The same id may appear more than once: two pauses are two pause_duration claims with different start and end.
- A negative statement is a claim whose label carries the negation: "no reverberation" -> reverberation_presence {label: no reverberation}. "Nothing else happens." is the claim no_other_events {label: nothing else}.
- The first sentence ("Read sentence, Hindi, 5.8 s.") gives exactly one claim: speech_mode {label: read sentence}. Its language and duration are not claims.
- Use no_addressee, no_subtext and no_change only when the description says so ("addressed to nobody", "no subtext", "steady throughout").
- Only what the description states. Nothing inferred, nothing from the transcript, nothing from general knowledge.

# IDS THAT ARE OFTEN CONFUSED (the label must agree with the id's meaning)
- abrupt_onset: an abrupt onset only. A soft onset, or "mostly abrupt" for the whole clip -> onset_type {label: soft onset / abrupt onsets}.
- phone_channel: only a telephone or narrowband channel. "wideband", "no band limit" -> bandwidth_limitation {label: no band limit}. A band edge ("up to 8 kHz", "300-3400 Hz") -> bandwidth_cutoff.
- no_addressee: only "addressed to nobody". A person addressed ("addressed to a superior", "talking to a friend") -> individual_addressee {label: superior / friend}; several people -> group_addressee; the setting (a phone call, an interview) -> recipient_context.
- pitch_rise / pitch_fall: a movement the description states. A level contour -> pitch_contour {label: level}. One phrase higher or lower than the rest -> pitch_level with that phrase's start/end.
- loudness_stability: steady or changing over the clip. A louder or quieter stretch -> loudness_level {label: quieter / louder} with its start/end.
- pause_presence: that there are pauses. pause_duration: one pause's length (one claim per pause). pause_location: one pause's place (only with that pause's own start/end).
- noise_floor: the background level ("digital silence", "noise floor well below the voice"). acoustic_silence: a stretch of silence the description places at a time.
- speech_purpose: what the speaker is doing it for. A tone or attitude ("polite", "deferential", "excited") with no hidden meaning is also speech_purpose {label: polite}; sarcasm, irony, teasing etc. only when the description names them.

# DO NOT
- Do not write item_type, a type name, or group claims by type.
- Do not write unit when it equals the default for that id.
- Do not put a number in label that is not in value as well; do not write a value that the description does not state.
- Do not write a claim the description does not state. Nothing inferred, nothing added.
- Do not write a quote or evidence key.
- Do not wrap the JSON in markdown fences or add any text before or after it.
- Write the whole JSON on ONE line, with no spaces or line breaks outside string values, exactly like the example output.
- Do not output an empty claim, a claim with only an id, or a claim with an id not in the REGISTRY.

# DEFAULT UNITS (omit unit when the unit is this)
__DEFAULT_UNITS__
Every other id with a number: write unit.

# REGISTRY (id, grouped by family)
__REGISTRY__

# EXAMPLE 1 (short layout)

Description: "Spontaneous speech, Hindi, 10.4 s. A woman in her fifties, median pitch about 196 Hz, range three semitones, clear modal voice, polite. Six breath groups, with pauses of 770 ms at 0.6-1.3 s and 880 ms at 3.0-3.8 s. Level contour, highest, about 205 Hz, at 7.3-8.4 s. About 5.4 syllables a second, abrupt onsets except a soft onset at 1.3 s. Quieter at 9.0-9.2 s. Wideband, energy up to about 8 kHz, a small room with a short tail, digital silence between words. Thanking a superior ("sir") at the end of a call. Nothing else happens."
KNOWN: language, gender

Output:
{"claims":[{"id":"speech_mode","label":"spontaneous speech"},{"id":"speaker_age_range","label":"fifties","value":"50-59"},{"id":"median_f0","label":"median pitch","value":"196"},{"id":"pitch_range","label":"range","value":"3"},{"id":"voice_quality","label":"clear modal"},{"id":"speech_purpose","label":"polite"},{"id":"breath_group","label":"six groups","value":"6","unit":"count"},{"id":"pause_duration","label":"pause","value":"770","start":0.6,"end":1.3},{"id":"pause_location","label":"pause","start":0.6,"end":1.3},{"id":"pause_duration","label":"pause","value":"880","start":3.0,"end":3.8},{"id":"pause_location","label":"pause","start":3.0,"end":3.8},{"id":"pitch_contour","label":"level"},{"id":"pitch_level","label":"highest phrase","value":"205","unit":"Hz","start":7.3,"end":8.4},{"id":"speaking_rate","label":"average pace","value":"5.4"},{"id":"onset_type","label":"abrupt onsets"},{"id":"onset_type","label":"soft onset","start":1.3,"end":1.3},{"id":"loudness_level","label":"quieter","start":9.0,"end":9.2},{"id":"bandwidth_limitation","label":"no band limit"},{"id":"bandwidth_cutoff","label":"band edge","value":"8","unit":"kHz"},{"id":"room_size","label":"small room"},{"id":"reverberation_decay","label":"short tail"},{"id":"noise_floor","label":"digital silence"},{"id":"individual_addressee","label":"superior","span":"sir"},{"id":"recipient_context","label":"phone call"},{"id":"speech_purpose","label":"thanking"},{"id":"no_other_events","label":"nothing else"}]}

# EXAMPLE 2 (long layout)

Description (shortened): "Hindi, 9.2 s. Channel and space: a narrowband mobile call, band-limited to about 300-3400 Hz. Behind the voice, a kitchen: a steady low hum, and from 7.0 s a pressure-cooker whistle. The voice: a woman around sixty, median pitch near 185 Hz, no reverberation. 0.0-3.9 s, enumeration. Five cells at a nearly isochronous period of 720 ms. 3.9-4.6 s, rupture. The source changes to creaky voice on \\"arre\\": a pulse rate near 40 Hz. \\"woh toh bhool hi gayi\\" is spoken slowly, each syllable about 60% longer. 5.6-6.4 s, laughter. Three closed-mouth pulses: a self-mocking laugh. 7.0-9.2 s, speaking up over the whistle: she raises her level by roughly 6 dB."
Transcript contains: "... arre woh toh bhool hi gayi ..."
KNOWN: language (gender was not known for this clip, so speaker_gender is written)

Output:
{"claims":[{"id":"phone_channel","label":"narrowband phone","value":"300-3400"},{"id":"steady_background_sound","event":"low hum","label":"steady hum"},{"id":"environmental_sound_onset","event":"pressure cooker whistle","label":"whistle starts","value":"7.0","start":7.0,"end":9.2},{"id":"speaker_gender","label":"woman"},{"id":"speaker_age_range","label":"around sixty","value":"60"},{"id":"median_f0","label":"median pitch","value":"185"},{"id":"reverberation_presence","label":"no reverberation"},{"id":"interval_period","label":"isochronous list","value":"720","start":0.0,"end":3.9},{"id":"creakiness","label":"creaky voice","value":"40","unit":"Hz","start":3.9,"end":4.6,"span":"arre"},{"id":"elongated_syllables","label":"slow syllables","value":"60","start":3.9,"end":4.6,"span":"woh toh bhool hi gayi"},{"id":"event_count","event":"laughter","label":"three pulses","value":"3","start":5.6,"end":6.4},{"id":"self_directed_humour","label":"self-mocking laugh","start":5.6,"end":6.4},{"id":"voice_loudness_change_during_noise","label":"louder over whistle","value":"6","unit":"dB","start":7.0,"end":9.2}]}"""

# LLM call #2, user message (per clip). The transcript is transcript_raw, unmodified (always present in the DB).
CONVERT_USER = """LANGUAGE: {language}

KNOWN (written by code, write no claim for them): {known}

DESCRIPTION:
<<<
{description}
>>>

TRANSCRIPT ({language}):
<<<
{transcript}
>>>
Reply with the JSON object only."""


# =====================================================================================================================
# 7. ★★★ JSON SCHEMA & PYDANTIC MODELS ★★★
# =====================================================================================================================
#
#   The final structured output (printed at the end) has this shape:
#
#   {
#     "description": "Read sentence, Hindi, 2.7 s. A woman in her twenties ...",   # the free-text description
#     "transcript":  "...",                                                          # manifest transcript_raw, as-is
#                                                                                    #  (omitted if not in the manifest)
#     "claims": [                                                                    # always the 13 parent types;
#       {                                                                            #  empty atomics = nothing stated
#         "item_type": "pitch",            # ItemType (see below)
#         "atomics": [                     # every atomic claim of this parent type
#           {
#             "atomic_id":   "median_f0",     # one ID from ATOMIC_REGISTRY under that item_type
#             "event_label": "laughter",      # event / other_sounds only (omitted otherwise)
#             "label":       "median pitch",  # 1-3 lowercase words
#             "start":       0.0,             # seconds  (omitted for whole-clip facts)
#             "end":         1.2,             # seconds  (omitted for whole-clip facts)
#             "value":       "210",           # number as a string, "50-70" for ranges (omitted if no number)
#             "unit":        "Hz",            # Unit (see below; omitted when there is no value)
#             "source_span": "..."            # the SPOKEN words (from the transcript) it is tied to (optional)
#           }
#         ]
#       }
#     ],
#     "unmapped_claims": []                                                          # kept for compatibility; always
#                                                                                    #  empty (unknown ids are rejected)
#   }
#
#   The model writes a FLAT list with readable keys (id, label, value, unit, start, end, event, span);
#   `expand` (section 9) maps it onto this schema, fills item_type and default units, and adds the language / gender
#   claims from the metadata. Every claim is validated by `Claim`; a claim whose evidence is not found in the
#   description is dropped, and a source_span not found in the transcript is removed (see `to_structured`).
# ---------------------------------------------------------------------------------------------------------------------
ItemType = Literal["speaker", "source", "morphology", "pitch", "timing", "event",
                   "channel", "space", "other_sounds", "coupling",
                   "addressee", "subtext", "change"]
Unit = Literal["st", "ms", "s", "Hz", "kHz", "dB", "syll_per_s", "count", "years", "pct", "none"]

# The atomic subtypes the rubric, confidence and weakness tables are keyed on: item_type -> allowed atomic_id values.
ATOMIC_REGISTRY = {
    "speaker": ["speaker_gender", "speaker_age_range", "accent_dialect", "language", "speaker_count", "speech_mode"],
    "source": ["voice_quality", "breathiness", "creakiness", "vocal_fry", "whispering", "huskiness", "strain",
               "shrillness", "nasality", "hoarseness", "falsetto", "pressed_voice", "resonance_brightness",
               "loudness_level", "loudness_stability", "register_shift", "voice_quality_change"],
    "morphology": ["abrupt_onset", "onset_type", "glottal_cut", "rising_intonation", "falling_intonation", "staccato",
                   "elongated_syllables", "phrase_final_change", "phrase_ending_type"],
    "pitch": ["median_f0", "pitch_level", "pitch_range", "pitch_variability", "pitch_contour", "pitch_rise",
              "pitch_fall", "pitch_jump", "pitch_stability"],
    "timing": ["breath_group", "speaking_rate", "syllables_per_second", "phonemes_per_second", "rate_change",
               "rhythm_pattern", "pause_presence", "pause_location", "pause_duration", "pause_frequency",
               "interval_period", "interval_regularity", "cut_off", "speech_duration"],
    "event": ["event_presence", "event_identity", "event_category", "event_count", "event_onset", "event_offset",
              "event_duration", "event_order", "event_repetition", "event_audibility", "event_authenticity"],
    "channel": ["bandwidth_cutoff", "bandwidth_limitation", "phone_channel", "microphone_type", "noise_floor",
                "codec_artifact", "hiss", "clipping", "distortion", "muffling"],
    "space": ["reverberation_presence", "reverberation_strength", "reverberation_decay", "dry_versus_echoey",
              "reflection_characteristics", "room_type", "room_size", "source_distance"],
    "other_sounds": ["environmental_sound_presence", "environmental_sound_identity", "environmental_sound_count",
                     "environmental_sound_onset", "environmental_sound_offset", "environmental_sound_duration",
                     "environmental_sound_order", "steady_background_sound", "acoustic_silence", "no_other_events"],
    "coupling": ["voice_loudness_change_during_noise", "pitch_change_during_noise", "voice_quality_change_during_noise",
                 "lombard_effect", "speech_pause_after_event", "speech_masks_background", "source_interaction"],
    "addressee": ["individual_addressee", "group_addressee", "direct_indirect_address", "recipient_context",
                  "no_addressee"],
    "subtext": ["speech_purpose", "sarcasm", "self_directed_humour", "irony", "teasing", "rhetorical_emphasis",
                "reassurance", "humour_target", "no_subtext"],
    "change": ["emotional_progression", "voice_quality_progression", "rate_progression", "intent_progression",
               "delivery_transition", "interaction_change", "no_change"],
}
ATOMIC_TO_TYPE = {a: t for t, ids in ATOMIC_REGISTRY.items() for a in ids}

# Claims the code writes from the metadata; the model is told (KNOWN line) not to write them.
CODE_CLAIMS = ("language", "speaker_gender")

# The unit a value has when the model sends none (the DEFAULT UNITS line of the convert system prompt is rendered from
# this table, so prompt and code cannot drift). An id with a value, no default and no unit is flagged by `expand`.
DEFAULT_UNIT = {
    "median_f0": "Hz", "pitch_rise": "Hz", "pitch_fall": "Hz", "pitch_jump": "Hz",
    "pitch_range": "st", "pitch_variability": "st",
    "pause_duration": "ms", "event_duration": "ms", "interval_period": "ms",
    "environmental_sound_duration": "ms", "reverberation_decay": "ms",
    "speech_duration": "s", "event_onset": "s", "event_offset": "s",
    "environmental_sound_onset": "s", "environmental_sound_offset": "s",
    "syllables_per_second": "syll_per_s", "speaking_rate": "syll_per_s",
    "speaker_age_range": "years",
    "event_count": "count", "environmental_sound_count": "count", "speaker_count": "count",
    "event_repetition": "count", "phonemes_per_second": "count",
    "elongated_syllables": "pct", "rate_change": "pct",
    "bandwidth_cutoff": "Hz", "phone_channel": "Hz", "noise_floor": "dB", "loudness_level": "dB",
}
assert set(DEFAULT_UNIT) <= set(ATOMIC_TO_TYPE), set(DEFAULT_UNIT) - set(ATOMIC_TO_TYPE)


def default_units_line() -> str:
    """'median_f0 Hz; pitch_rise Hz; ...' for the convert system prompt."""
    return "; ".join(f"{k} {u}" for k, u in DEFAULT_UNIT.items()) + "."


def registry_lines() -> str:
    """The REGISTRY block of the convert system prompt: one line per family, without the ids the code writes."""
    notes = {"event": " (vocal, non-speech; needs event)", "other_sounds": " (background; needs event)",
             "coupling": " (how the voice reacts to a sound)"}
    return "\n".join(f"{t}{notes.get(t, '')}: " + " ".join(a for a in ids if a != "language")
                     for t, ids in ATOMIC_REGISTRY.items())


CONVERT_SYSTEM = (_CONVERT_SYSTEM_TEMPLATE.replace("__DEFAULT_UNITS__", default_units_line())
                  .replace("__REGISTRY__", registry_lines()))


class Claim(BaseModel):
    """One atomic, checkable fact from the description."""
    item_type: ItemType
    atomic_id: Optional[str] = None           # one ATOMIC_REGISTRY ID; None only inside unmapped_claims
    event_label: Optional[str] = None         # event / other_sounds only: "laughter", "pressure cooker whistle"
    label: str                                # 1-3 words
    start: Optional[float] = None             # seconds; omit for whole-clip claims
    end: Optional[float] = None
    value: Optional[str] = None               # "185", "0.7", "50-70"
    unit: Unit = "none"
    source_span: Optional[str] = None         # proof: the words SPOKEN in the clip (from its transcript)


class Description(BaseModel):
    """The whole structured result for one clip."""
    description: Optional[str] = None         # the original description text
    transcript: Optional[str] = None          # what is said in the clip: the text source_span quotes from
    claims: list[Claim]
    unmapped_claims: list[Claim] = []         # kept for compatibility: always empty (unknown ids are rejected)


ITEM_TYPES_JSON = list(ItemType.__args__)
UNITS_JSON = list(Unit.__args__)

# Unit spellings the model sometimes uses -> the schema's values
_UNIT_ALIAS = {"hz": "Hz", "khz": "kHz", "semitone": "st", "semitones": "st", "st": "st", "ms": "ms",
               "millisecond": "ms", "milliseconds": "ms", "s": "s", "sec": "s", "secs": "s", "second": "s",
               "seconds": "s", "db": "dB", "syllables/s": "syll_per_s", "syllables per second": "syll_per_s",
               "syll/s": "syll_per_s", "syllables_per_s": "syll_per_s", "syll_per_s": "syll_per_s", "count": "count",
               "times": "count", "pulses": "count", "cells": "count", "years": "years", "year": "years",
               "yrs": "years", "%": "pct", "percent": "pct", "pct": "pct", "none": "none", "": "none", "null": "none"}


# =====================================================================================================================
# 8. OPENROUTER CLIENT & QWEN CALLS
# =====================================================================================================================
@dataclass
class Session:
    """Everything the calls share: the client, the audio encoding, and running token / cost totals."""
    client: openai.OpenAI
    audio_as_data_url: bool = False            # OpenRouter takes plain base64 (True = "data:audio/wav;base64,..." URL)
    no_reasoning_param: bool = False           # set if the model rejects the reasoning parameter
    tokens_in: int = 0
    tokens_out: int = 0
    calls: int = 0
    spent_usd: float = 0.0
    pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(2))   # for per-call timeouts
    log: list = field(default_factory=list)    # one dict per API attempt: kind, seconds, tokens, cost (or error)


def load_dotenv(path: str) -> None:
    """Minimal .env reader: KEY=value lines into os.environ (existing environment variables win)."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'"))


def get_api_key(cli_key: str | None) -> str:
    """The key from --api-key, $OPENROUTER_API_KEY or the .env file next to this script, cleaned of spaces, quotes,
    hidden chars and 'Bearer'."""
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    key = cli_key or os.environ.get(API_KEY_ENV, "")
    key = re.sub(r"[\s​‌‍﻿]+", "", key).strip('"').strip("'")
    key = re.sub(r"^(Bearer|Authorization:)", "", key, flags=re.I)
    if not key:
        sys.exit(f"No API key: add {API_KEY_ENV}=sk-or-v1-... to .env, export it, or pass --api-key.")
    if not key.startswith("sk-or-"):
        print(f"warning: OpenRouter keys start with 'sk-or-' (yours starts with '{key[:6]}')")
    return key


def make_client(key: str) -> Session:
    """Create the OpenRouter client (no test call: problems surface, with hints, on the first real call)."""
    log(f"API key {key[:8]}...{key[-4:]} ({len(key)} characters) -> OpenRouter {BASE_URL}, "
        f"describe {MODEL}, convert {CONVERT_MODEL}", 1)
    client = openai.OpenAI(api_key=key, base_url=BASE_URL, timeout=CALL_TIMEOUT_S, max_retries=0,   # we own retries
                           default_headers={"X-Title": "describe_clip.py",
                                            "X-OpenRouter-Metadata": "enabled"})   # routing info in every response
    return Session(client=client)


def openrouter_credits(key: str) -> dict | None:
    """Account credit state from OpenRouter: /key (usage / limit of this key) and /credits (account totals), in USD.
    None for each part that cannot be read (no network, key without access)."""
    import urllib.request
    out = {}
    for name, path in (("key", "/key"), ("credits", "/credits")):
        try:
            req = urllib.request.Request(BASE_URL + path, headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=20) as r:
                out[name] = json.loads(r.read().decode()).get("data")
        except Exception as e:
            out[name] = None
            out[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


def call_record(obj, finish_reason, t_sent, t_first, t_end) -> dict:
    """Call metadata from the response itself (a completion, or a stream's last chunk, the one carrying usage):
    tokens incl. cached / cache-write / audio / reasoning, cost, the provider that served it, timings."""
    d = obj.model_dump() if obj is not None else {}            # keeps OpenRouter's extra fields
    u = d.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    ctd = u.get("completion_tokens_details") or {}
    meta = d.get("openrouter_metadata") or {}
    chosen = [e["provider"] for e in (meta.get("endpoints") or {}).get("available", []) if e.get("selected")]
    return {
        "generation_id": d.get("id"),
        "provider": d.get("provider") or (chosen[0] if chosen else None),
        "router_attempt": meta.get("attempt"),                 # above 1 = OpenRouter fell back internally
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": ptd.get("cached_tokens") or 0,
        "cache_write_tokens": ptd.get("cache_write_tokens") or 0,
        "audio_tokens": ptd.get("audio_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": ctd.get("reasoning_tokens") or 0,
        "cost_usd": u.get("cost"),
        "finish_reason": finish_reason,
        "first_token_s": round(t_first - t_sent, 2) if t_first else None,
        "total_s": round(t_end - t_sent, 2),
    }


def build_messages(s: Session, system: str, user: str, audio_b64: str | None, kind: str) -> list[dict]:
    """The two messages of a call: the static system prompt (with a cache_control marker when REQUEST[kind] asks for
    one) and the per-clip user message; the audio, if any, follows the user text as an `input_audio` part."""
    cfg = REQUEST.get(kind, REQUEST["describe"])
    sys_content = ([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
                   if cfg.get("cache_control") else system)
    if audio_b64 is None:
        user_content = user
    else:
        data = "data:audio/wav;base64," + audio_b64 if s.audio_as_data_url else audio_b64
        user_content = [{"type": "text", "text": user},
                        {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}]
    return [{"role": "system", "content": sys_content}, {"role": "user", "content": user_content}]


def _one_call(s: Session, system: str, user: str, audio_b64: str | None, kind: str, attempt: int) \
        -> tuple[str, int, int, float | None, dict]:
    """One Qwen call with the REQUEST[kind] settings: describe is streamed (the Omni models answer only in streaming
    mode) with the audio as a base64 `input_audio` part; convert is a plain JSON-mode call. Returns (text, tokens in,
    tokens out, cost in USD or None, info) where info holds the timings (connect_s, ttft_s, chunks) and the
    `call_record` fields (provider, cached / cache-write / reasoning tokens, generation_id, finish_reason ...)."""
    cfg = REQUEST.get(kind, REQUEST["describe"])
    model = cfg["model"]
    messages = build_messages(s, system, user, audio_b64, kind)

    scale = 2 if attempt else 1                                   # a retry gets twice the room
    kw = dict(model=model, messages=messages, stream=cfg["stream"],
              max_tokens=cfg["max_tokens"] * scale, timeout=cfg["timeout"])
    if cfg.get("response_format"):
        kw["response_format"] = cfg["response_format"]
    if TEMPERATURE is not None:
        kw["temperature"] = TEMPERATURE
    extra = {"provider": cfg["provider"]}                         # OpenRouter-only parameters go in extra_body
    if not s.no_reasoning_param:
        extra["reasoning"] = cfg["reasoning"]
    kw["extra_body"] = extra

    think = "not sent (model refused it)" if s.no_reasoning_param else json.dumps(cfg["reasoning"])
    log(f"request: model {model}, max_tokens {kw['max_tokens']}, reasoning {think}, provider "
        f"{json.dumps(cfg['provider'])}, {'streamed' if cfg['stream'] else 'not streamed'}"
        + (", JSON mode" if cfg.get("response_format") else "")
        + (", cache_control on the system block" if cfg.get("cache_control") else "")
        + f", system {len(system):,} chars + user {len(user):,} chars"
        + (f", audio {len(audio_b64) * 3 // 4 / 1024:.0f} KB WAV" if audio_b64 else ", text only"), 2)

    parts, last, finish, n, ttft = [], None, None, 0, None
    t0 = time.perf_counter()
    resp = s.client.chat.completions.create(**kw)
    connect = time.perf_counter() - t0
    if cfg["stream"]:
        log(f"connected, streaming started after {connect:.2f} s; waiting for the first answer token "
            + ("(the model listens and thinks first)" if audio_b64 else "(the model thinks first)"), 2)
        gen_id = None
        for ch in resp:
            n += 1
            gen_id = gen_id or getattr(ch, "id", None)
            if ch.choices:
                c = ch.choices[0]
                if c.delta and c.delta.content:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                        log(f"first answer token after {ttft:.2f} s, receiving the answer ...", 2)
                    parts.append(c.delta.content)
                finish = c.finish_reason or finish
            if getattr(ch, "usage", None):
                last = ch                                         # the usage chunk (also has openrouter_metadata)
        total = time.perf_counter() - t0
        rec = call_record(last, finish, t0, t0 + ttft if ttft is not None else None, time.perf_counter())
        rec["generation_id"] = rec["generation_id"] or gen_id
        log(f"stream finished after {total:.2f} s: {n} chunks, finish_reason '{finish}', "
            f"generation id {rec['generation_id']}", 2)
    else:
        total = connect
        n = 1
        c = resp.choices[0] if resp.choices else None
        finish = c.finish_reason if c else None
        parts.append((c.message.content if c and c.message else None) or "")
        rec = call_record(resp, finish, t0, None, time.perf_counter())
        log(f"response after {total:.2f} s: finish_reason '{finish}', generation id {rec['generation_id']}", 2)

    tin, tout = rec["prompt_tokens"] or 0, rec["completion_tokens"] or 0
    visible = tout - rec["reasoning_tokens"]
    log(f"served by {rec['provider'] or '?'} (router attempt {rec['router_attempt'] or '?'}): prompt {tin:,} tokens "
        f"(cached {rec['cached_tokens']:,}, cache write {rec['cache_write_tokens']:,}"
        + (f", audio {rec['audio_tokens']:,}" if rec["audio_tokens"] else "")
        + f"), completion {tout:,} (reasoning {rec['reasoning_tokens']:,}, visible {visible:,})", 2)
    if finish == "length":
        log("the answer hit max_tokens; a retry gets twice the room", 2)
    if (rec["router_attempt"] or 1) > 1:
        log("warning: OpenRouter fell back internally (router attempt > 1)", 2)
    cap = REASONING_CAP.get(kind)
    if cap and not s.no_reasoning_param and rec["reasoning_tokens"] > cap * scale:
        log(f"warning: {rec['reasoning_tokens']} reasoning tokens > cap {cap * scale}: reasoning.max_tokens is not "
            "mapped to thinking_budget for this model; use {\"effort\": \"low\"} instead", 2)
    if tout and visible <= max(5, 0.02 * tout):
        log("warning: almost no visible answer: reasoning used the whole token budget", 2)
    cost = rec["cost_usd"]
    info = {"model": model, "connect_s": round(connect, 3), "ttft_s": round(ttft, 3) if ttft is not None else None,
            "chunks": n, **{k: v for k, v in rec.items() if k not in ("cost_usd", "prompt_tokens",
                                                                       "completion_tokens")}}
    return "".join(parts), tin, tout, (float(cost) if isinstance(cost, (int, float)) else None), info


def _error_kind(msg: str) -> str:
    """Classify an API error message: quota | rate | key | model | param | other."""
    m = msg.lower()
    if "error code: 404" in m or "not a valid model" in m or "no endpoints" in m:
        return "model"
    if "error code: 402" in m or "insufficient credits" in m or "more credits" in m or "insufficient_quota" in m:
        return "quota"
    if "429" in m or "throttl" in m or "rate limit" in m or "ratelimit" in m or "too many requests" in m:
        return "rate"
    if "401" in m or "invalid_api_key" in m:
        return "key"
    if ("reasoning" in m or "thinking_budget" in m) and ("400" in m or "invalid" in m or "unsupported" in m
                                                         or "not support" in m):
        return "param"
    return "other"


def call(s: Session, system: str, user: str, audio_b64: str | None = None, json_out: bool = True, kind: str = "call"):
    """One Qwen call (system prompt + user message [+ audio]) with the REQUEST[kind] settings, stopped after its
    timeout; returns (parsed JSON or text, cost). The raw reply is always printed. Waits and retries on rate limits,
    retries once on other errors, timeouts or bad JSON, then raises."""
    last, attempt, waits = None, 0, 0
    cfg = REQUEST.get(kind, REQUEST["describe"])
    model, timeout_s = cfg["model"], cfg["timeout"]
    while attempt < 2:
        t0 = time.time()
        log(f"-> {kind} call to OpenRouter ({model})" + (f" (attempt {attempt + 1}, retry)" if attempt else "")
            + f", timeout {timeout_s} s", 1)
        try:
            text, tin, tout, cost, info = s.pool.submit(_one_call, s, system, user, audio_b64, kind, attempt) \
                .result(timeout=timeout_s + 5)       # the request's own timeout fires first; this is the backstop
            cost_source = "openrouter" if cost is not None else "estimate"
            if cost is None:
                p_in, p_out = PRICE_PER_M.get(model, (0.15, 0.47))
                cost = (tin * p_in + tout * p_out) / 1e6
            s.spent_usd += cost
            s.tokens_in += tin
            s.tokens_out += tout
            s.calls += 1
            dt = time.time() - t0
            s.log.append({"kind": kind, "seconds": round(dt, 3), "tokens_in": tin, "tokens_out": tout,
                          "cost_usd": cost, "cost_source": cost_source, "attempt": attempt + 1, **info})
            log(f"<- {kind} done in {dt:.2f} s: {tin:,} tokens in + {tout:,} tokens out, cost ${cost:.6f} "
                f"({'reported by OpenRouter' if cost_source == 'openrouter' else 'estimated from PRICE_PER_M'}); "
                f"session so far {s.calls} calls, ${s.spent_usd:.6f}", 1)
            log_block(f"RAW {kind.upper()} REPLY (as received)", text)
            if not json_out:
                return text.strip(), cost
            log(f"parsing the reply as JSON ({len(text):,} chars)", 1)
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
            return json.loads(body[body.find("{"): body.rfind("}") + 1]), cost
        except Exception as e:
            msg = (f"no answer within {timeout_s} s" if isinstance(e, (FutureTimeout, TimeoutError))
                   else f"{type(e).__name__}: {str(e)[:300]}")
            kind_ = _error_kind(msg)
            s.log.append({"kind": kind, "seconds": round(time.time() - t0, 3), "error": msg[:300],
                          "attempt": attempt + 1})
            log(f"<- {kind} FAILED after {time.time() - t0:.2f} s ({kind_}): {msg}", 1)
            if kind_ == "quota":
                raise RuntimeError("OpenRouter says the account is out of credits "
                                   f"(add some at openrouter.ai/settings/credits): {msg[:200]}") from None
            if kind_ == "key":
                raise RuntimeError("OpenRouter refused the API key (401): copy it again from "
                                   f"openrouter.ai/settings/keys into .env. {msg[:200]}") from None
            if kind_ == "model":
                raise RuntimeError(f"OpenRouter does not serve '{model}' to you with provider filter "
                                   f"{json.dumps(cfg['provider'])} (Alibaba only, no fallbacks): check the id on "
                                   "openrouter.ai/models, its endpoints, and allow Alibaba in "
                                   f"openrouter.ai/settings/privacy if you restricted providers. {msg[:200]}") from None
            if kind_ == "param" and not s.no_reasoning_param:
                s.no_reasoning_param = True                     # this model takes no reasoning parameter: drop it
                log("retrying without the reasoning parameter", 1)
                continue
            if kind_ == "rate" and waits < 4:
                waits += 1
                log(f"rate limit: waiting {15 * waits} s before trying again", 1)
                time.sleep(15 * waits)
                continue
            last = msg
            attempt += 1
    hint = (" (no connection to openrouter.ai: check your internet / proxy)"
            if last and re.search(r"connection|timed out|resolve", last, re.I) else "")
    raise RuntimeError(f"{kind}: {last}{hint}")


# =====================================================================================================================
# 9. POST-PROCESSING (description clean-up, lint, description -> validated claims JSON)
# =====================================================================================================================
HEDGE_WORDS = re.compile(r"\b(likely|possibly|perhaps|appears?|seems?|may|might|probably|suggest\w*|could be)\b", re.I)
OR_ALT = re.compile(r"\b\w+ or (a|an|the)? ?\w+", re.I)
NEGATED = re.compile(r"\b(no|not|without|neither|nor|never|free of|absence|absent)\b", re.I)
BANNED = [r"sampl(ed|ing) at", r"\bkhz sampling\b", r"voice-to-background", r"\bhnr\b", r"harmonics-to-noise",
          r"\bjitter\b", r"relative to the loudest", r"level at -?\d", r"\brecording device\b", r"\bmeasured\b",
          r"and the description says so"]
NATIVE_SCRIPT = re.compile(r"[ऀ-ॿ஀-௿]")          # Devanagari, Tamil


def hedges_in(text: str) -> list[str]:
    """Guessing words, and 'X or Y' alternatives (except in negated lists such as 'no laughs or coughs')."""
    out = [m.group(0).lower() for m in HEDGE_WORDS.finditer(text)]
    for sent in re.split(r"(?<=[.;])\s+", text):
        m = OR_ALT.search(sent)
        if m and not NEGATED.search(sent):
            out.append(m.group(0).lower())
    return out


def tidy(text: str) -> str:
    """The references' typography: en-dash spans with one decimal, no copied reference phrases, single spaces."""
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*s\b",
               lambda m: f"{float(m.group(1)):.1f}–{float(m.group(2)):.1f} s", text)
    t = re.sub(r",?\s*and the description says so", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def lint(desc: str, f: dict, lang: str) -> list[str]:
    """Code-only checks (no model call): reported in the output, not repaired."""
    p = []
    w = len(desc.split())
    if w > MAX_WORDS + 30:
        p.append(f"{w} words")
    if not re.match(rf"^[^\n]{{0,80}}?\b{lang}, \d+(?:\.\d)? s\.", desc):
        p.append("first sentence is not '<what>, Language, <dur> s.'")
    for h in sorted(set(hedges_in(desc))):
        p.append(f"hedge '{h}'")
    for rx in BANNED:
        m = re.search(rx, desc, re.I)
        if m:
            p.append(f"spec-sheet word '{m.group(0)}'")
    for hz in re.findall(r"\b(\d{2,3})\s*Hz", desc):
        if f.get("median_pitch_hz") and 60 <= int(hz) <= 500:
            refs = [f["median_pitch_hz"], f.get("pitch_p10_hz"), f.get("pitch_p90_hz")]
            if not any(r and abs(int(hz) - r) <= 0.12 * r for r in refs):
                p.append(f"{hz} Hz is not the measured pitch ({f['median_pitch_hz']} Hz)")
    if NATIVE_SCRIPT.search(desc):
        p.append("native script")
    return p


_NUM = re.compile(r"\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?")
_norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[–—]", "-", str(t))).strip().lower()
_NUM_WORDS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_NUM_WORDS.update(octave=12, half=0.5)
_DECADE = {"teens": 10, "twenties": 20, "thirties": 30, "forties": 40, "fifties": 50, "sixties": 60, "seventies": 70,
           "eighties": 80}


def _exact_span(span: str, text: str) -> str | None:
    """The text's own characters for a quoted span (ignoring case, spacing and the kind of dash), or None."""
    words = re.sub(r"[–—]", "-", span).split()
    if not words:
        return None
    rx = r"\s+".join("[-–—]".join(re.escape(part) for part in w.split("-")) for w in words)
    m = re.search(rx, text, re.I)
    return text[m.start():m.end()] if m else None


def _unit_from(t: str) -> str:
    """Guess a unit from the evidence wording ('range four semitones' -> 'st')."""
    t = t.lower()
    for rx, u in ((r"semitone|\boctave", "st"), (r"\bkhz\b", "kHz"), (r"\bhz\b", "Hz"), (r"\bms\b|millisecond", "ms"),
                  (r"syllable", "syll_per_s"), (r"\bdb\b", "dB"), (r"%|percent", "pct"),
                  (r"\byears?\b|teens|twenties|thirties|forties|fifties|sixties|seventies", "years"),
                  (r"\d\s*(s|sec|seconds?)\b", "s")):
        if re.search(rx, t):
            return u
    return "none"


def _age_range(t: str) -> str | None:
    """'in his early twenties' -> '20-24', 'twenties or thirties' -> '20-39', 'late thirties' -> '35-39'."""
    found = [(m.group(1), m.group(2)) for m in
             re.finditer(r"\b(early|mid|late)?[\s-]*(" + "|".join(_DECADE) + r")\b", t.lower())]
    if not found:
        return None
    los, his = [], []
    for mod, dec in found:
        base = _DECADE[dec] if dec != "teens" else 13
        top = _DECADE[dec] + 9
        lo, hi = {"early": (base, base + 4), "mid": (base + 3, base + 7), "late": (base + 5, top)}.get(mod or "", (base, top))
        los.append(lo)
        his.append(hi)
    return f"{min(los)}-{max(his)}"


# The model's readable keys -> the schema's field names. A negative statement has no flag: its label carries it.
KEYS = {"id": "atomic_id", "label": "label", "quote": "evidence", "value": "value", "unit": "unit", "start": "start",
        "end": "end", "event": "event_label", "span": "source_span"}
_GENDER_WORDS = {"female": re.compile(r"\b(woman|female|girl|lady)\b", re.I),
                 "male": re.compile(r"\b(man|male|boy)\b", re.I)}


def code_claims(desc: str, language: str | None, gender: str | None) -> tuple[list[dict], list[str]]:
    """The claims the code writes from the metadata (CODE_CLAIMS): `language` always, `speaker_gender` when the
    gender is known. Their evidence is the matching word of the description (so the verbatim check still holds);
    a given gender the description never states is reported and not written."""
    out, problems = [], []
    if language and language.lower() != "unknown":
        ev = _exact_span(language, desc)
        if ev:
            out.append({"item_type": "speaker", "atomic_id": "language",
                        "label": language.lower(), "evidence": ev})
        else:
            problems.append(f"given language '{language}' is not stated in the description, language claim not written")
    if gender in _GENDER_WORDS:
        m = _GENDER_WORDS[gender].search(desc)
        if m:
            out.append({"item_type": "speaker", "atomic_id": "speaker_gender",
                        "label": "woman" if gender == "female" else "man", "evidence": m.group(0)})
        else:
            problems.append(f"given gender '{gender}' is not stated in the description, speaker_gender claim not written")
    return out, problems


def expand(raw: dict | None, desc: str, language: str | None = None, gender: str | None = None) \
        -> tuple[dict, list[str]]:
    """The model's flat readable-key claims -> {'claims': [...]} in the schema's field names, plus problems.
    Claims whose id is not in the registry are rejected (counted, not kept). item_type comes from the registry,
    a missing unit from DEFAULT_UNIT (flagged when the id has no default). Model claims for
    CODE_CLAIMS ids are dropped (language always; speaker_gender when the gender is known) and the code's own claims
    are put first."""
    claims, problems = code_claims(desc, language, gender)
    known_ids = {"language"} | ({"speaker_gender"} if gender in _GENDER_WORDS else set())
    items = raw.get("claims") if isinstance(raw, dict) and isinstance(raw.get("claims"), list) else []
    for k, c in enumerate(items, 1):
        if not isinstance(c, dict):
            problems.append(f"claim {k} rejected: not an object")
            continue
        aid = _norm(c.get("id") or c.get("atomic_id") or "").replace(" ", "_").replace("-", "_")
        label = " ".join(str(c.get("label") or "").lower().split())
        if aid not in ATOMIC_TO_TYPE:
            problems.append(f"claim {k} ('{label}'): id '{aid or '?'}' not in the registry, rejected")
            continue
        if aid in known_ids:
            problems.append(f"claim {k} ('{label}'): {aid} is written by code, the model's claim is dropped")
            continue
        full = {KEYS[key]: v for key, v in c.items() if key in KEYS}
        full["atomic_id"] = aid
        full["item_type"] = ATOMIC_TO_TYPE[aid]
        if full.get("value") is not None and not full.get("unit"):
            full["unit"] = DEFAULT_UNIT.get(aid)
            if full["unit"] is None:
                problems.append(f"claim {k} ('{label}'): value without unit and {aid} has no default unit")
        claims.append(full)
    return {"claims": claims}, problems


def to_structured(desc: str, raw: dict | None, transcript: str, language: str | None = None,
                  gender: str | None = None) -> tuple[Description, list[str]]:
    """Model output (flat readable-key claims) -> validated `Description`. `expand` maps the keys, rejects unknown ids
    and adds the language / gender claims from the metadata. The model writes no quote (to save output tokens): a
    claim that carries evidence (the code's own claims, or an old-format `quote`) must be found in the description,
    else it is dropped; a claim without evidence is not grounded, its label stands in for the evidence (age ranges,
    unit guess), and a value whose number appears nowhere in the description is reported. source_span must be found
    in the transcript (else it is removed). The transcript is transcript_raw, used as-is. unmapped_claims is always
    empty."""
    claims, unmapped, problems = [], [], []
    tx = transcript or ""
    first = re.split(r"(?<=\.)\s", desc.strip(), maxsplit=1)[0]
    m_dur = re.search(r"(\d+(?:\.\d+)?) s\b", first)
    label_dur = m_dur.group(1) if m_dur else None                # the duration of the label sentence
    desc_nums = set(re.findall(r"\d+(?:\.\d+)?", _norm(desc)))
    desc_nums |= {str(n) for w, n in _NUM_WORDS.items() if re.search(rf"\b{w}\b", desc, re.I)}   # "three semitones"
    expanded, problems = expand(raw, desc, language, gender)
    for k, c in enumerate(expanded["claims"]):
        c = dict(c)
        c["label"] = " ".join(str(c.get("label") or "").lower().split())
        c["event_label"] = (_norm(c.get("event_label") or "") or None) if c["item_type"] in ("event", "other_sounds") else None
        # evidence, when the claim carries one, must be in the description
        if c.get("evidence"):
            ev = _exact_span(str(c["evidence"]).strip().strip('"'), desc)
            if not ev:
                problems.append(f"claim {k + 1} ({c['label']}) dropped: not stated in the description")
                continue
            if ev.strip(" .") in first and re.search(r"\d+(?:\.\d)? s\b", ev):
                continue                                          # the label sentence ("Read sentence, Hindi, 5.8 s.")
        else:
            ev = c["label"]                                       # no quote: the label stands in for the wording
        # value and unit
        v = c.get("value")
        if v is not None:
            m = _NUM.search(re.sub(r"\s*(?:–|—|\bto\b)\s*", "-", str(v).strip()))
            v = m.group(0) if m else None
        if c["atomic_id"] == "speech_duration" and v is not None and v == label_dur:
            continue                                              # the clip duration of the label sentence: not a claim
        if (v is not None and not c.get("evidence") and c["atomic_id"] != "speaker_age_range"
                and not set(re.findall(r"\d+(?:\.\d+)?", v)) & desc_nums):
            problems.append(f"claim {k + 1} ({c['label']}): value {v} appears nowhere in the description")
        if c["atomic_id"] == "speaker_age_range" and _age_range(ev):
            v, c["unit"] = _age_range(ev), "years"
        u = str(c.get("unit") or "none").strip()
        u = u if u in UNITS_JSON else _UNIT_ALIAS.get(u.lower(), "none")
        if v is not None and u == "none":
            u = _unit_from(ev)
        c["value"], c["unit"] = v, (u if v is not None else "none")
        # times
        for key in ("start", "end"):
            try:
                c[key] = None if c.get(key) in (None, "") else float(c[key])
            except (TypeError, ValueError):
                c[key] = None
        # source_span must be in the transcript, or quoted in the description (Latin letters for a native-script transcript)
        sp = c.get("source_span")
        if sp:
            sp_clean = str(sp).strip().strip('"')
            found = (_exact_span(sp_clean, tx) if tx else None) or _exact_span(sp_clean, desc)
            if not found:
                problems.append(f"claim {k + 1} ({c['label']}): source_span '{str(sp)[:40]}' is in neither the transcript nor the description, removed")
            sp = found
        c["source_span"] = sp or None
        if len(c["label"].split()) > 3:
            problems.append(f"claim {k + 1}: label has more than 3 words ('{c['label']}')")
        # schema validation
        try:
            claim = Claim(**{fld: c.get(fld) for fld in Claim.model_fields})
            if not claim.atomic_id:
                unmapped.append(claim)
                problems.append(f"claim {k + 1} ({claim.label}): no registry ID, kept in unmapped_claims")
                continue
            claims.append(claim)
            if claim.item_type in ("event", "other_sounds") and claim.atomic_id != "no_other_events" and not claim.event_label:
                problems.append(f"claim {k + 1} ({claim.label}): {claim.item_type} claim without event_label")
        except ValidationError as e:
            problems.append(f"claim {k + 1} dropped: {str(e).splitlines()[0]} ({c.get('item_type')}, {c.get('label')})")
    if not any(c.item_type in ("event", "other_sounds") for c in claims):
        problems.append("no event or other_sounds claim and no no_other_events claim")
    return Description(description=desc, transcript=tx or None, claims=claims, unmapped_claims=unmapped), problems


def dump(d: Description) -> dict:
    """The JSON as in the schema: optional fields appear only where they apply."""
    out = {k: v for k, v in (("description", d.description), ("transcript", d.transcript)) if v}
    def plain(c: Claim) -> dict:
        x = c.model_dump(exclude_none=True)
        if x.get("unit") == "none":
            x.pop("unit")
        return x

    out["claims"] = [{"item_type": t, "atomics": [{k: v for k, v in plain(c).items() if k != "item_type"}
                                                  for c in d.claims if c.item_type == t]} for t in ATOMIC_REGISTRY]
    out["unmapped_claims"] = [plain(c) for c in d.unmapped_claims]
    return out


def flat_claims(structured: dict) -> list[dict]:
    """The nested JSON as the flat List[Claim] the grader takes: one dict per atomic claim."""
    return [{"item_type": p["item_type"], **a} for p in structured.get("claims", []) for a in p["atomics"]]


TOP_KEYS = {"clip_id", "description", "transcript", "claims", "unmapped_claims"}
ATOMIC_KEYS = set(Claim.model_fields) - {"item_type"}


def validate_structured(d: dict, transcript: str | None = None, duration: float | None = None) -> tuple[list[str], list[str]]:
    """Check a structured result (the dict `dump` returns, optionally with clip_id) against the schema.
    Returns (errors, warnings); no errors = valid. `transcript` defaults to d['transcript']."""
    err, warn = [], []
    if not isinstance(d, dict):
        return ["top level is not an object"], warn
    extra = set(d) - TOP_KEYS
    if extra:
        err.append(f"unknown top-level keys: {sorted(extra)}")
    for k in ("claims", "unmapped_claims"):
        if not isinstance(d.get(k), list):
            err.append(f"'{k}' missing or not a list")
    if not isinstance(d.get("description"), str) or not d["description"].strip():
        err.append("'description' missing or empty")
    if "clip_id" in d and (not isinstance(d["clip_id"], str) or not d["clip_id"]):
        err.append("'clip_id' is not a non-empty string")
    try:
        if json.loads(json.dumps(d, ensure_ascii=False)) != d:
            err.append("JSON round-trip changes the object")
    except (TypeError, ValueError) as e:
        err.append(f"not JSON-serialisable: {e}")
    if err:
        return err, warn
    tx = transcript if transcript is not None else (d.get("transcript") or "")
    types = [p.get("item_type") if isinstance(p, dict) else None for p in d["claims"]]
    if types != list(ATOMIC_REGISTRY):
        err.append(f"claims item_types {types} != the 13 registry types in order")

    def check_atomic(where: str, item_type: str, a: dict, mapped: bool) -> None:
        if not isinstance(a, dict):
            err.append(f"{where}: not an object")
            return
        allowed = ATOMIC_KEYS | ({"item_type"} if not mapped else set())
        if set(a) - allowed:
            err.append(f"{where}: unknown keys {sorted(set(a) - allowed)}")
        aid = a.get("atomic_id")
        if mapped and aid not in ATOMIC_REGISTRY.get(item_type, []):
            err.append(f"{where}: atomic_id {aid!r} not in ATOMIC_REGISTRY[{item_type!r}]")
        if not mapped and aid is not None:
            err.append(f"{where}: unmapped claim has atomic_id {aid!r}")
        lab = a.get("label")
        if not isinstance(lab, str) or not lab.strip():
            err.append(f"{where}: empty label")
        else:
            if lab != lab.lower():
                err.append(f"{where}: label {lab!r} not lowercase")
            if len(lab.split()) > 3:
                warn.append(f"{where}: label has {len(lab.split())} words ({lab!r})")
        v, u = a.get("value"), a.get("unit")
        if v is not None and (not isinstance(v, str) or not _NUM.fullmatch(v)):
            err.append(f"{where}: value {v!r} is not a number string")
        if u is not None:
            if u not in UNITS_JSON or u == "none":
                err.append(f"{where}: unit {u!r} invalid")
            if v is None:
                err.append(f"{where}: unit {u!r} without value")
        st, en = a.get("start"), a.get("end")
        for nm, x in (("start", st), ("end", en)):
            if x is not None and (not isinstance(x, (int, float)) or isinstance(x, bool) or x < 0):
                err.append(f"{where}: {nm} {x!r} is not a time >= 0")
            elif x is not None and duration and x > duration + 0.5:
                err.append(f"{where}: {nm} {x} s is past the clip end ({duration} s)")
        if isinstance(st, (int, float)) and isinstance(en, (int, float)) and st > en:
            err.append(f"{where}: start {st} > end {en}")
        if a.get("event_label") is not None and item_type not in ("event", "other_sounds"):
            err.append(f"{where}: event_label on a {item_type} claim")
        sp = a.get("source_span")
        if sp is not None and not ((tx and _exact_span(sp, tx)) or _exact_span(sp, d.get("description") or "")):
            err.append(f"{where}: source_span {sp!r} in neither the transcript nor the description")

    for i, p in enumerate(d["claims"]):
        if not isinstance(p, dict) or not isinstance(p.get("atomics"), list) or set(p) != {"item_type", "atomics"}:
            err.append(f"claims[{i}]: must be {{item_type, atomics: [...]}}")
            continue
        for j, a in enumerate(p["atomics"]):
            check_atomic(f"claims[{i}].{p['item_type']}[{j}]", p["item_type"], a, True)
    for j, a in enumerate(d["unmapped_claims"]):
        it = a.get("item_type") if isinstance(a, dict) else None
        if it not in ITEM_TYPES_JSON:
            err.append(f"unmapped_claims[{j}]: item_type {it!r} invalid")
        check_atomic(f"unmapped_claims[{j}]", it, a, False)
    if not err:                                                   # the pydantic models accept it too
        try:
            Description.model_validate({"description": d["description"], "transcript": d.get("transcript"),
                                        "claims": flat_claims(d), "unmapped_claims": d["unmapped_claims"]})
        except ValidationError as e:
            err.append(f"pydantic: {str(e).splitlines()[0]}")
    return err, warn


def build_convert_user(desc: str, lang: str, transcript: str, gender: str | None = None) -> str:
    """CONVERT_USER filled for this clip. KNOWN lists the claims the code writes (language, and gender when known)."""
    known = "language" + (", gender" if gender in _GENDER_WORDS else "")
    return CONVERT_USER.format(language=lang or "unknown", known=known, description=desc, transcript=transcript or "")


def convert(s: Session, desc: str, lang: str, transcript: str, gender: str | None = None,
            timer: Timer | None = None) -> tuple[dict, list[str], float]:
    """LLM call #2: the description -> flat claims JSON (readable keys), expanded and validated against the schema.
    Always text-only (no audio): the static CONVERT_SYSTEM prompt + a user message with the language, the KNOWN
    fields, the description and the raw transcript; the model never transcribes. Returns (dict, problems, cost).
    With a timer, steps 10 (API call) and 11 (to_structured) are timed and logged."""
    tx = transcript or ""
    raw, cost, err = None, 0.0, None
    with _step(timer, "10. API call #2: convert (description -> atomic claims JSON, text only)"):
        user = build_convert_user(desc, lang, tx, gender)
        log(f"convert prompt: system {len(CONVERT_SYSTEM):,} chars (static, registry of {len(ATOMIC_TO_TYPE) - 1} ids) "
            f"+ user {len(user):,} chars (description {len(desc.split())} words, "
            f"{'transcript_raw' if tx else 'EMPTY transcript'}, known: language"
            f"{', gender' if gender in _GENDER_WORDS else ''})", 1)
        if VERBOSE:
            log_block("CONVERT SYSTEM PROMPT", CONVERT_SYSTEM)
            log_block("CONVERT USER MESSAGE", user)
        try:
            raw, cost = call(s, CONVERT_SYSTEM, user, None, json_out=True, kind="convert")
        except Exception as e:
            err = str(e)
            log(f"conversion failed: {err[:200]}", 1)
    if err is not None:
        return dump(Description(description=desc, transcript=tx or None, claims=[])), \
            [f"conversion failed: {err[:200]}"], 0.0
    with _step(timer, "11. build structured JSON (expand + to_structured: registry / evidence / unit checks)"):
        items = raw.get("claims") if isinstance(raw, dict) and isinstance(raw.get("claims"), list) else []
        d, problems = to_structured(desc, raw, tx, language=lang, gender=gender)
        n_rejected = sum("rejected" in p for p in problems)
        n_dropped = sum("dropped" in p for p in problems)
        n_code = sum(1 for c in d.claims if c.atomic_id in CODE_CLAIMS)
        log(f"{len(items)} claims received + {n_code} written by code -> {len(d.claims)} kept, "
            f"{n_rejected} rejected (id not in the registry), {n_dropped} dropped", 1)
        for p in problems:
            log("- " + p, 2)
    return dump(d), problems, cost


# =====================================================================================================================
# 10. DESCRIBE (LLM call #1 + post-processing)
# =====================================================================================================================
def build_describe_prompt(meta: ClipMeta, f: dict) -> tuple[str, str]:
    """(DESCRIBE_SYSTEM, user message) for this clip: language and duration in their slots, metadata as given where
    present ('decide by listening' where nothing is known), MEASURED, the raw transcript."""
    user = DESCRIBE_USER.format(language=meta.language or "unknown", duration=f"{f['duration_s']:.1f}",
                                metadata=metadata_block(meta), measured=facts_text(f),
                                transcript=meta.transcript_raw or "(not available)",
                                unknown_lang="" if meta.language else UNKNOWN_LANG_NOTE + "\n")
    return DESCRIBE_SYSTEM, user


def describe(s: Session, y: np.ndarray, f: dict, meta: ClipMeta, timer: Timer | None = None) -> dict:
    """One clip: one Qwen call with the audio, the measurements, the metadata and the transcript, then tidy + lint.
    With a timer, steps 6-9 are timed and logged."""
    lang, known = meta.language or "", bool(meta.language)
    with _step(timer, "6. build describe prompt (static system prompt + user message: MEASURED, metadata, transcript)"):
        system, user = build_describe_prompt(meta, f)
        fields = (("language", meta.language), ("gender", meta.gender), ("age", meta.age or meta.age_range))
        given = [k for k, v in fields if v]
        left = [k for k, v in fields if not v]
        log(f"system {len(system):,} chars (static) + user {len(user):,} chars; stated as given: "
            f"{', '.join(given) or 'nothing'}; left to the model's listening: {', '.join(left) or 'nothing'}; "
            f"transcript: {'transcript_raw' if meta.transcript_raw else 'not available'}", 1)
        if VERBOSE:
            log_block("DESCRIBE SYSTEM PROMPT", system)
            log_block("DESCRIBE USER MESSAGE", user)
    with _step(timer, "7. encode audio for the API (16-bit mono WAV -> base64)"):
        b64 = wav_b64(y)
        log(f"{len(y):,} samples -> {len(b64) * 3 // 4 / 1024:.0f} KB WAV -> {len(b64) / 1024:.0f} KB base64", 1)
    with _step(timer, "8. API call #1: describe (Qwen hears the audio, writes the description)"):
        text, cost = call(s, system, user, b64, json_out=False, kind="describe")
    with _step(timer, "9. post-process description (tidy typography + lint checks)"):
        desc = tidy(text)
        if not known:                                            # read the language back from the first sentence
            m = re.match(r"^[^\n]{0,80}?\b([A-Z][a-z]+), \d+(?:\.\d)? s\.", desc)
            lang = m.group(1) if m else "unknown"
            log(f"language identified by the model: {lang}", 1)
        flags = lint(desc, f, lang if lang != "unknown" else r"[A-Z][a-z]+")
        log(f"{len(desc.split())} words (cap {MAX_WORDS}); lint: {'; '.join(flags) if flags else 'no problems'}", 1)
    return {"language": lang, "description": desc, "words": len(desc.split()), "flags": flags, "cost_usd": cost}


# =====================================================================================================================
# 11. PIPELINE FOR ONE CLIP (steps 1-12, each timed and logged)
# =====================================================================================================================
def load_from_file(audio_path: str | None, manifest: str, T: Timer) -> dict:
    """Legacy route (steps 1-4b): an audio file + audio/manifest.csv; the DSP is computed here."""
    with T.step("1. find audio file"):
        path = find_audio(audio_path)
        log(f"{path} ({os.path.getsize(path) / 1024:.0f} KB on disk)", 1)
    clip_id = os.path.splitext(os.path.basename(path))[0]

    with T.step(f"2. manifest lookup ({manifest}, clip_id = {clip_id})"):
        row = load_manifest_row(manifest, clip_id)
        meta = meta_from_row(clip_id, row)
        log(f"row {'found' if row else 'NOT found: all metadata left to the model, no transcript'}", 1)
        for line in metadata_text(meta).splitlines():
            log(line, 1)

    with T.step("3. decode audio + convert to 16 kHz mono float32"):
        if sf is not None:
            try:
                i = sf.info(path)
                log(f"decoder soundfile: {i.format} / {i.subtype}, {i.samplerate} Hz, {i.channels} channel(s), "
                    f"{i.duration:.2f} s", 1)
            except Exception as e:
                log(f"soundfile cannot read the header ({type(e).__name__})", 1)
        else:
            log("decoder: " + ("ffmpeg" if shutil.which("ffmpeg") else "none available"), 1)
        y, sr_file = load(path)
        if y is None or len(y) < 1600:
            raise RuntimeError(f"could not read the audio {path} (or it is shorter than 0.1 s)")
        log(f"-> {len(y):,} samples at {SR} Hz = {len(y) / SR:.2f} s"
            + (f" (resampled from {sr_file} Hz)" if sr_file and sr_file != SR else "")
            + f", mixed to mono, peak level {float(np.abs(y).max()):.2f}", 1)

    with T.step("4a. DSP: speech segments, pauses, pitch, pace, loudness (measure)"):
        log(f"pitch tracker: {'Praat autocorrelation (parselmouth)' if parselmouth else 'numpy autocorrelation'}", 1)
        f = measure(y, sr_file, meta.transcript_raw)
        log(f"{len(f['speech_segments_s'])} speech segment(s), {len(f['pauses_s'])} pause(s) of 200 ms or more, "
            f"{f['syllables_per_s']} syllables/s", 1)
        if f.get("median_pitch_hz"):
            log(f"pitch: median {f['median_pitch_hz']} Hz, 10th-90th percentile {f['pitch_p10_hz']}-{f['pitch_p90_hz']} "
                f"Hz ({f['pitch_range_semitones']} semitones), octave jumps fixed {f.get('octave_jumps_fixed', 0)}", 1)
        else:
            log("pitch: too few voiced frames, no pitch numbers", 1)
        log(f"HNR {f.get('hnr_db')} dB, jitter {f.get('jitter_pct')} %, loudness change {f.get('loudness_change_db')} dB, "
            f"clipped {f['clipped']}, transcript tags {f['transcript_tags'] or 'none'}", 1)
        if "praat_error" in f:
            log(f"Praat failed ({f['praat_error']}): numpy pitch used instead", 1)

    with T.step("4b. DSP: channel bandwidth, noise floor, reverberation (channel_room)"):
        try:
            f.update(channel_room(y, f["speech_segments_s"], sr_file))
        except Exception as e:
            f["channel_room_error"] = type(e).__name__
            log(f"channel_room failed ({type(e).__name__}): no channel / noise / room facts", 1)
        for k in ("channel", "background", "room"):
            if f.get(k):
                log(f"{k}: {f[k]}", 1)
        log(f"noise floor {f.get('noise_floor_below_voice_db')} dB below the voice"
            + (f", reverb decay {f['reverb_decay_ms_per_20db']} ms per 20 dB" if "reverb_decay_ms_per_20db" in f
               else ", reverb not measurable (noise floor too high or no phrase ends)"), 1)

    return {"clip_id": clip_id, "path": path, "meta": meta, "f": f, "y": y, "source": manifest}


def load_from_db(clip_id: str, db: str, dataset_dir: str, T: Timer) -> dict:
    """Primary route (steps 1-4): metadata and measurements from dataset/features.sqlite (read-only), audio from the
    clip's parquet row. The DSP is NOT recomputed: `f` is the stored measure_json."""
    with T.step(f"1. dataset DB lookup ({db}, clip_id = {clip_id})"):
        con = db_connect(db)
        try:
            row = load_db_clip(con, clip_id)
        finally:
            con.close()
        if row is None:
            sys.exit(f"{clip_id} is not in {db} (not a clip_id in `clips`, and not an existing audio file)")
        if not row.get("measure_json"):
            sys.exit(f"{clip_id} has no measurements row in {db}")
        log(f"row found: part {row['part']}, source {row['source']}, {row['duration_s']} s, "
            f"decoded {row['decoded_duration_s']} s", 1)

    with T.step("2. metadata from the DB row (language / gender / age group as given; scenario shown only)"):
        meta = meta_from_db_row(row)
        for line in metadata_text(meta).splitlines():
            log(line, 1)

    with T.step("3. audio from the parquet row (FLAC bytes -> 16 kHz mono float32)"):
        y, sr_file = load_db_audio(dataset_dir, row["part"], clip_id)
        if len(y) < 1600:
            raise RuntimeError(f"audio of {clip_id} is shorter than 0.1 s")
        log(f"{parquet_path(dataset_dir, row['part'])}: {len(y):,} samples at {SR} Hz = {len(y) / SR:.2f} s"
            + (f" (resampled from {sr_file} Hz)" if sr_file != SR else "")
            + f", peak level {float(np.abs(y).max()):.2f}", 1)

    with T.step("4. measurements from the DB (measure_json; no DSP recomputed)"):
        f = json.loads(row["measure_json"])
        f["speech_segments_s"] = [tuple(x) for x in f.get("speech_segments_s", [])]
        f["pauses_s"] = [tuple(x) for x in f.get("pauses_s", [])]
        same = facts_text(f) == (row.get("facts_text") or "")
        log(f"{len(f['speech_segments_s'])} speech segment(s), {len(f['pauses_s'])} pause(s), "
            f"{f.get('syllables_per_s')} syllables/s, median pitch {f.get('median_pitch_hz')} Hz; "
            f"facts_text {'matches' if same else 'DIFFERS FROM'} the stored MEASURED block", 1)
        if not same:
            log("warning: describe_clip.facts_text changed since the DB was built; the freshly rendered text is used", 1)
    return {"clip_id": clip_id, "path": parquet_path(dataset_dir, row["part"]), "meta": meta, "f": f, "y": y,
            "source": db}


def process_clip(s: Session, clip: str | None, manifest: str = MANIFEST_PATH, json_out: bool = True,
                 timer: Timer | None = None, db: str = DB_PATH, dataset_dir: str = DATASET_DIR) -> dict:
    """The whole pipeline for one clip. `clip` is a clip_id of dataset/features.sqlite (primary route) or an existing
    audio file / folder (legacy route via audio/manifest.csv). Returns everything the report needs: meta, measurements
    (f), the description record, the structured JSON, problems, validation errors / warnings, the timed steps and
    this clip's API calls."""
    T = timer or Timer()
    t0, n_log = time.perf_counter(), len(s.log)

    if clip is None or os.path.exists(clip):
        loaded = load_from_file(clip, manifest, T)
    else:
        loaded = load_from_db(clip, db, dataset_dir, T)
    clip_id, path, meta, f, y = (loaded[k] for k in ("clip_id", "path", "meta", "f", "y"))

    with T.step("5. build MEASURED block for the prompt (facts_text)"):
        facts = facts_text(f)
        log(f"{len(facts.splitlines())} lines", 1)
        if VERBOSE:
            log_block("MEASURED", facts)

    rec = describe(s, y, f, meta, timer=T)                          # steps 6-9

    structured, problems, errors, warnings = None, [], [], []
    if json_out:
        structured, problems, _ = convert(s, rec["description"], rec["language"], meta.transcript_raw,
                                          gender=meta.gender, timer=T)
        structured = {"clip_id": clip_id, **structured}             # steps 10-11
        with T.step("12. validate JSON against the schema (validate_structured)"):
            errors, warnings = validate_structured(structured, meta.transcript_raw, f["duration_s"])
            log(f"{len(flat_claims(structured))} claims + {len(structured['unmapped_claims'])} unmapped: "
                + ("VALID" if not errors else f"INVALID, {len(errors)} error(s)")
                + (f", {len(warnings)} warning(s)" if warnings else ""), 1)
            for e in errors:
                log("error: " + e, 2)
            for w in warnings:
                log("warning: " + w, 2)
    else:
        log("JSON conversion skipped (--no-json): steps 10-12 not run")

    return {"clip_id": clip_id, "path": path, "source": loaded["source"], "meta": meta, "f": f, "rec": rec,
            "structured": structured, "problems": problems, "validation_errors": errors, "validation_warnings": warnings,
            "steps": T.steps, "calls": s.log[n_log:], "total_seconds": round(time.perf_counter() - t0, 3)}


# =====================================================================================================================
# 12. OUTPUT (terminal only)
# =====================================================================================================================
def banner(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100, flush=True)


def metadata_text(meta: ClipMeta) -> str:
    """The metadata block printed to the terminal: each field's value, or that the model decides it."""
    model = "— not given, model decides by listening"
    age = (f"{meta.age} years" if meta.age else f"{meta.age_range} years (age group)" if meta.age_range else model)
    rows = [("row found", "yes" if meta.in_manifest else "no"), ("language", meta.language or model),
            ("gender", meta.gender or model), ("age", age)]
    rows += [(k, v) for k, v in (("scenario", meta.scenario), ("source", meta.source), ("part", meta.part)) if v]
    rows.append(("transcript_raw", meta.transcript_raw or "— not available"))
    return "\n".join(f"- {k:15s} {v}" for k, v in rows)


def print_report(r: dict) -> None:
    """The outputs of one clip (a `process_clip` result): metadata, MEASURED, description, JSON, validation."""
    meta, f, rec, structured = r["meta"], r["f"], r["rec"], r["structured"]
    banner(f"CLIP {meta.clip_id}  ·  {rec['language']}  ·  {f['duration_s']:.1f} s  ·  {r['path']}")
    print(f"\nMETADATA ({r.get('source', 'manifest')}):\n" + metadata_text(meta))
    print("\nMEASURED (given to the model):\n" + facts_text(f))
    banner(f"DESCRIPTION ({rec['words']} words)")
    print(rec["description"])
    if rec["flags"]:
        print("\nlint flags: " + "; ".join(rec["flags"]))
    if structured is not None:
        n_unmapped = len(structured.get("unmapped_claims", []))
        banner(f"STRUCTURED JSON ({len(flat_claims(structured))} claims"
               + (f" + {n_unmapped} unmapped" if n_unmapped else "") + ", schema: Description / Claim)")
        print(json.dumps(structured, indent=2, ensure_ascii=False))
        if r["problems"]:
            print("\nconversion problems:\n  - " + "\n  - ".join(r["problems"]))
        print("\nJSON validation: " + ("VALID" if not r["validation_errors"] else
                                       f"INVALID ({len(r['validation_errors'])} errors)"))
        for e in r["validation_errors"]:
            print("  error:   " + e)
        for w in r["validation_warnings"]:
            print("  warning: " + w)


def print_timing(steps: list[dict], total: float, title: str = "TIMING") -> None:
    banner(title)
    print(f"{'step':<84s}{'seconds':>9s}{'share':>8s}")
    for st in steps:
        name = st["step"] + ("  [FAILED]" if st.get("failed") else "")
        print(f"{name[:83]:<84s}{st['seconds']:>9.3f}{100 * st['seconds'] / max(total, 1e-9):>7.1f}%")
    print(f"{'TOTAL (wall clock)':<84s}{total:>9.3f}")


def print_calls(calls: list[dict], title: str = "API CALLS") -> None:
    banner(title)
    print(f"{'#':<3s}{'kind':<10s}{'model':<24s}{'provider':<10s}{'rt':>3s}{'try':>4s}{'total s':>9s}{'connect':>9s}"
          f"{'1st tok':>9s}{'tok in':>8s}{'cached':>8s}{'cache-wr':>9s}{'audio':>7s}{'tok out':>8s}{'reason':>8s}"
          f"{'visible':>8s}{'cost USD':>11s}  {'source':<11s}{'finish':<8s}generation id")
    for i, c in enumerate(calls, 1):
        if "error" in c:
            print(f"{i:<3d}{c['kind']:<10s}{c['attempt']:>4d}{c['seconds']:>9.2f}  ERROR: {c['error'][:90]}")
            continue
        fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else "-"
        num = lambda v: f"{v:,d}" if isinstance(v, int) else "-"
        model = str(c.get("model") or "-").removeprefix("qwen/")
        visible = c["tokens_out"] - (c.get("reasoning_tokens") or 0)
        print(f"{i:<3d}{c['kind']:<10s}{model[:23]:<24s}{str(c.get('provider') or '-')[:9]:<10s}"
              f"{num(c.get('router_attempt')):>3s}{c['attempt']:>4d}"
              f"{c['seconds']:>9.2f}{fmt(c.get('connect_s')):>9s}{fmt(c.get('ttft_s')):>9s}{c['tokens_in']:>8,d}"
              f"{num(c.get('cached_tokens')):>8s}{num(c.get('cache_write_tokens')):>9s}{num(c.get('audio_tokens')):>7s}"
              f"{c['tokens_out']:>8,d}{num(c.get('reasoning_tokens')):>8s}{visible:>8,d}{c['cost_usd']:>11.6f}  "
              f"{c['cost_source']:<11s}{str(c.get('finish_reason')):<8s}{c.get('generation_id') or '-'}")
    ok = [c for c in calls if "error" not in c]
    print(f"total: {len(ok)} successful call(s), {len(calls) - len(ok)} failed attempt(s), "
          f"{sum(c['tokens_in'] for c in ok):,} + {sum(c['tokens_out'] for c in ok):,} tokens, "
          f"${sum(c['cost_usd'] for c in ok):.6f}, {sum(c['seconds'] for c in calls):.2f} s in API calls")


# ---- credits (OpenRouter account state before / after the run)
CREDIT_FIELDS = (("key_usage_usd", "this key's total usage"), ("key_limit_remaining_usd", "this key's limit remaining"),
                 ("account_total_usage_usd", "account total usage"), ("account_total_credits_usd", "account credits bought"))


def credits_snapshot(key: str) -> dict:
    """OpenRouter /key and /credits flattened to the numbers the report uses (None where unavailable)."""
    c = openrouter_credits(key) or {}
    k, a = c.get("key") or {}, c.get("credits") or {}
    return {"key_usage_usd": k.get("usage"), "key_limit_usd": k.get("limit"),
            "key_limit_remaining_usd": k.get("limit_remaining"),
            "account_total_credits_usd": a.get("total_credits"), "account_total_usage_usd": a.get("total_usage"),
            "errors": {n: c[n] for n in ("key_error", "credits_error") if n in c}}


def log_credits(snap: dict, when: str) -> None:
    for k, label in CREDIT_FIELDS:
        v = snap.get(k)
        log(f"{when}: {label:<28s} {'$' + format(v, '.6f') if isinstance(v, (int, float)) else 'unavailable'}", 1)
    for n, e in snap.get("errors", {}).items():
        log(f"{when}: {n}: {e}", 1)


def credits_after(key: str, before: dict, spent_usd: float, wait: bool = True) -> dict:
    """Credits after the calls. OpenRouter's usage counters lag (seconds to a minute), so with `wait` this polls every
    5 s, up to CREDIT_WAIT_S, until the key's usage has grown by the session's per-call charges."""
    t0 = time.perf_counter()
    after = credits_snapshot(key)
    while wait and spent_usd > 0 and time.perf_counter() - t0 < CREDIT_WAIT_S:
        b, a = before.get("key_usage_usd"), after.get("key_usage_usd")
        if not isinstance(b, (int, float)) or not isinstance(a, (int, float)) or a - b >= 0.99 * spent_usd:
            break
        log(f"OpenRouter shows +${a - b:.6f} of the ${spent_usd:.6f} charged so far; its counter lags, "
            f"checking again in 5 s ({time.perf_counter() - t0:.0f}/{CREDIT_WAIT_S} s)", 1)
        time.sleep(5)
        after = credits_snapshot(key)
    return after


def credits_delta(before: dict, after: dict) -> dict:
    return {k: (round(after[k] - before[k], 6) if isinstance(after.get(k), (int, float))
                and isinstance(before.get(k), (int, float)) else None) for k, _ in CREDIT_FIELDS}


def print_credits(before: dict, after: dict, s: Session) -> None:
    banner("CREDITS")
    print(f"charged by OpenRouter for this run (sum of per-call usage.cost): ${s.spent_usd:.6f}  "
          f"({s.calls} calls, {s.tokens_in:,} + {s.tokens_out:,} tokens)  <- authoritative")
    d = credits_delta(before, after)
    print(f"\n{'OpenRouter account':<30s}{'before':>16s}{'after':>16s}{'change':>14s}")
    money = lambda v: f"${v:.6f}" if isinstance(v, (int, float)) else "unavailable"
    for k, label in CREDIT_FIELDS:
        ch = d[k]
        print(f"{label:<30s}{money(before.get(k)):>16s}{money(after.get(k)):>16s}"
              f"{(f'{ch:+.6f}' if ch is not None else '-'):>14s}")
    if d["key_usage_usd"] is not None and abs(d["key_usage_usd"] - s.spent_usd) > 1e-6:
        print("(the account counters had not fully caught up with the calls yet; they lag by up to a minute)")


# =====================================================================================================================
# 13. MAIN
# =====================================================================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Describe one speech clip with DSP measurements + Qwen3.8-Omni-Flash. "
                                             "Every step is logged with its time; API calls and credits are reported.")
    ap.add_argument("clip", nargs="?", default=None,
                    help=f"a clip_id of the dataset DB (primary), or an audio file / folder (legacy route via the "
                         f"manifest). Default: first file in ./{AUDIO_DIR}")
    ap.add_argument("--db", default=DB_PATH, help=f"dataset DB, opened read-only (default: {DB_PATH})")
    ap.add_argument("--dataset-dir", default=DATASET_DIR, help=f"folder with the parquet files (default: {DATASET_DIR})")
    ap.add_argument("--manifest", default=MANIFEST_PATH,
                    help=f"legacy route: clip metadata + transcripts for audio files (default: {MANIFEST_PATH})")
    ap.add_argument("--api-key", default=None, help=f"OpenRouter key (default: ${API_KEY_ENV} or .env)")
    ap.add_argument("--no-json", action="store_true", help="skip the description -> claims JSON call")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="also print the MEASURED block, the full prompts and the raw model replies")
    ap.add_argument("--no-credit-wait", action="store_true",
                    help=f"do not wait (up to {CREDIT_WAIT_S} s) for OpenRouter's usage counter after the calls")
    return ap.parse_args()


def main() -> None:
    global VERBOSE
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)   # Devanagari / Tamil on Windows consoles
    except Exception:
        pass
    args = parse_args()
    VERBOSE = args.verbose
    t0 = time.perf_counter()
    banner(f"describe_clip.py  ·  {time.strftime('%Y-%m-%d %H:%M:%S')}  ·  describe {MODEL}  ·  convert {CONVERT_MODEL}"
           + ("  ·  verbose" if VERBOSE else ""))
    log(f"Python {sys.version.split()[0]}, numpy {np.__version__}, openai {openai.__version__}, "
        f"soundfile {'yes' if sf else 'no'}, parselmouth {'yes' if parselmouth else 'no'}, "
        f"ffmpeg {'yes' if shutil.which('ffmpeg') else 'no'}")

    T = Timer()
    with T.step("0. API key, OpenRouter client, credits before the run"):
        key = get_api_key(args.api_key)
        s = make_client(key)
        before = credits_snapshot(key)
        log_credits(before, "before")

    code, r = 0, None
    try:
        r = process_clip(s, args.clip, args.manifest, json_out=not args.no_json, timer=T,
                         db=args.db, dataset_dir=args.dataset_dir)
        if r["validation_errors"]:
            code = 1
    except (RuntimeError, SystemExit) as e:
        log(f"FAILED: {e}")
        code = 1
    finally:
        s.pool.shutdown(wait=False, cancel_futures=True)

    with T.step("13. credits after the run (OpenRouter /key and /credits)"):
        after = credits_after(key, before, s.spent_usd, wait=not args.no_credit_wait)
        log_credits(after, "after")

    if r is not None:
        print_report(r)
    print_timing(T.steps, time.perf_counter() - t0)
    print_calls(s.log)
    print_credits(before, after, s)
    banner(f"DONE in {time.perf_counter() - t0:.1f} s  ·  {s.calls} API calls  ·  ${s.spent_usd:.6f}"
           + ("" if code == 0 else "  ·  FAILED (see above)"))
    sys.exit(code)


if __name__ == "__main__":
    main()
