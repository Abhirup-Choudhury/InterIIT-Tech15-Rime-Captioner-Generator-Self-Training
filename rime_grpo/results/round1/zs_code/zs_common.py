"""Shared pieces of the zero-shot MOSS pipeline (Kaggle, internet OFF).

- imports describe_clip (the golden pipeline's code) without the openai package: no API is ever called here
- finds the attached inputs under /kaggle/input (folder names do not matter)
- model wrappers: MOSS-Audio-8B-Instruct (describer), Qwen3-8B (converter + judge), DeBERTa NLI (second judge)
- the reporting groups of atomic ids (GIVEN / MEASURED / HEARD / INTENT)
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:                                     # describe_clip imports openai at module level; it is only used for API calls
    import openai  # noqa: F401
except ImportError:
    import importlib.machinery
    _stub = types.ModuleType("openai")
    _stub.__spec__ = importlib.machinery.ModuleSpec("openai", None)   # transformers calls find_spec("openai")
    sys.modules["openai"] = _stub

import describe_clip as dc  # noqa: E402

INPUT_ROOT = os.environ.get("ZS_INPUT_ROOT", "/kaggle/input")

# GPU placement on Kaggle L4 x4 (23 GB each); every model fits on one GPU in bf16 / fp16
DEV_MOSS, DEV_QWEN, DEV_NLI, DEV_ASR = "cuda:0", "cuda:1", "cuda:2", "cuda:3"

# MOSS sampling for runs k >= 1 (same as the teammate's proven run, weakness_script/models.py). Run k = 0 is greedy:
# the single official output per clip (the problem statement: one output per input, no choosing between generations)
MOSS_GEN = dict(temperature=0.8, top_p=0.95, top_k=50, max_new_tokens=1400)

# round 0: what MOSS is given (no dataset metadata in either pass); oracle = the dataset metadata (old behaviour)
MODES = ("audio_only", "asr", "oracle")
LID_QUESTION = "Which language is spoken in this audio, Hindi or Tamil? Answer with one word."


# ---------------------------------------------------------------------------------------------------------- inputs
def find(pattern: str, root: str | None = None) -> str | None:
    """Shortest path under the input root matching **/pattern, or None."""
    hits = sorted(glob.glob(f"{root or INPUT_ROOT}/**/{pattern}", recursive=True), key=len)
    return hits[0] if hits else None


def find_moss_weights(root: str | None = None) -> str | None:
    """The folder whose config.json declares MossAudioModel (works whatever the dataset / folder is called)."""
    for p in sorted(glob.glob(f"{root or INPUT_ROOT}/**/config.json", recursive=True), key=len):
        try:
            if os.path.getsize(p) > 200_000:
                continue
            cfg = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if "MossAudioModel" in (cfg.get("architectures") or []) and glob.glob(os.path.join(os.path.dirname(p), "*.safetensors")):
            return os.path.dirname(p)
    return None


def find_moss_code(root: str | None = None) -> str | None:
    """The MOSS-Audio GitHub repo root (the folder that contains src/modeling_moss_audio.py)."""
    p = find("src/modeling_moss_audio.py", root)
    return str(Path(p).parent.parent) if p else None


def find_model_dir(name_glob: str, root: str | None = None) -> str | None:
    """A Hugging Face model folder by name, e.g. 'Qwen3-8B' -> .../Qwen3-8B (with config.json + weights)."""
    for p in sorted(glob.glob(f"{root or INPUT_ROOT}/**/{name_glob}/config.json", recursive=True), key=len):
        d = os.path.dirname(p)
        if glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin")):
            return d
    return None


def find_by_arch(arch: str, pred=None, root: str | None = None) -> str | None:
    """First model folder (shortest path) whose config.json lists `arch` and passes pred(cfg)."""
    for p in sorted(glob.glob(f"{root or INPUT_ROOT}/**/config.json", recursive=True), key=len):
        try:
            if os.path.getsize(p) > 200_000:
                continue
            cfg = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        d = os.path.dirname(p)
        has_w = glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin"))
        if arch in (cfg.get("architectures") or []) and has_w and (pred is None or pred(cfg)):
            return d
    return None


def find_qwen3_8b(root: str | None = None) -> str | None:
    """Plain (unquantized) Qwen3-8B: by folder name, else any Qwen3ForCausalLM with 36 layers x 4096 and no
    quantization_config (e.g. a Kaggle Models mount like .../qwen-3/transformers/8b/1)."""
    return find_model_dir("Qwen3-8B", root) or find_by_arch(
        "Qwen3ForCausalLM", lambda c: c.get("hidden_size") == 4096 and c.get("num_hidden_layers") == 36
        and "quantization_config" not in c, root)


def find_deberta_nli(root: str | None = None) -> str | None:
    return find_model_dir("DeBERTa-v3-large-mnli-fever-anli-ling-wanli", root) or find_by_arch(
        "DebertaV2ForSequenceClassification", None, root)


def describe_pv() -> str:
    """Prompt version as the golden runner computed it (description_generator/pipeline/prompts.py)."""
    return hashlib.sha256((dc.DESCRIBE_SYSTEM + dc.DESCRIBE_USER).encode("utf-8")).hexdigest()[:12]


def convert_pv() -> str:
    return hashlib.sha256((dc.CONVERT_SYSTEM + dc.CONVERT_USER).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------- round-0 system prompt
# The golden DESCRIBE_SYSTEM with ONE change: its short reference description (the only short-layout example) is
# replaced by a template with no facts. In the round-0 run MOSS copied that example's facts into most descriptions
# ("a woman in her thirties", "close microphone, about 15 cm, a treated room", "reading for a corpus, addressed to
# nobody"). Every rule and the two long references stay byte-identical.
SHORT_TEMPLATE = ("<What it is>, LANGUAGE, DURATION s. A <gender> in <his/her> <age as one decade>, <what the speaker is "
                  "doing>, <voice quality>, <resonance>. <Breath groups and pauses, contour, pace and onsets: from "
                  "MEASURED>. <Channel, room and noise floor: from MEASURED>. <Background sounds you hear, or none>. "
                  "<Purpose and attitude>, addressed to <whom>. Nothing else happens.")
TEMPLATE_NOTE = ("The last entry above is a template, not a clip: fill every <slot> from listening, the words or "
                 "MEASURED, and never reuse a fact (gender, age, voice, distance, room, purpose, addressee) from the "
                 "references.")


def round0_system() -> str:
    refs = dc.PS_REFERENCES.split("\n\n")
    short = refs[-1]
    assert short.startswith("Read sentence, Hindi, 5.8 s. A woman in her thirties") and short.endswith("Nothing else happens."), \
        "the golden short reference changed: update zs_common.round0_system"
    s = dc.DESCRIBE_SYSTEM
    assert s.count(short) == 1 and s.count(">>>\n\n# RULES THAT MATTER MOST") == 1, "golden DESCRIBE_SYSTEM changed"
    s = s.replace(short, SHORT_TEMPLATE)
    return s.replace(">>>\n\n# RULES THAT MATTER MOST", ">>>\n" + TEMPLATE_NOTE + "\n\n# RULES THAT MATTER MOST")


def describe_pv_round0() -> str:
    return hashlib.sha256((round0_system() + dc.DESCRIBE_USER).encode("utf-8")).hexdigest()[:12]


def system_for(prompt_row: dict) -> str:
    """The system prompt a prompts.jsonl row was prepared for: 'improved' -> round0_system(), else the golden one."""
    return round0_system() if prompt_row.get("describe") == "improved" else dc.DESCRIBE_SYSTEM


def f_from_json(measure_json: str | dict) -> dict:
    """The measurement dict exactly as the golden runner rebuilds it (pipeline/features.py Clip.f)."""
    f = json.loads(measure_json) if isinstance(measure_json, str) else json.loads(json.dumps(measure_json))
    f["speech_segments_s"] = [tuple(x) for x in f.get("speech_segments_s", [])]
    f["pauses_s"] = [tuple(x) for x in f.get("pauses_s", [])]
    return f


def meta_dict(meta) -> dict:
    return {k: getattr(meta, k) for k in ("clip_id", "language", "gender", "age", "age_range", "transcript_raw",
                                          "scenario", "source", "part")}


def read_language(desc: str) -> str:
    """The language the model wrote in the first sentence, read back exactly as the golden describe() does when the
    language was not given (describe_clip.py, step 9): 'Read sentence, Hindi, 5.8 s.' -> 'Hindi', else 'unknown'."""
    m = re.match(r"^[^\n]{0,80}?\b([A-Z][a-z]+), \d+(?:\.\d)? s\.", desc or "")
    return m.group(1) if m else "unknown"


_GENDER_READ = re.compile(r"\b(woman|female|girl|lady|man|male|boy)\b", re.I)


def read_gender(desc: str) -> str | None:
    """The speaker's gender in the description's own words, read back like the language (round 29): the first
    woman / man word (after the label sentence, if there is one) -> 'female' / 'male' (ClipMeta spelling), else None. Used
    when the mode gave no gender, so describe_clip.code_claims writes speaker_gender from that word (the converter
    left it out on 13 of 20 official runs although the description stated it)."""
    text = (desc or "").strip()
    label = re.match(r"^[^.\n]{0,80}?\b[A-Z][a-z]+, \d+(?:\.\d)? s\.", text)  # 'Read sentence, Hindi, 5.8 s.'
    m = _GENDER_READ.search(text[label.end():]) if label else None
    m = m or _GENDER_READ.search(text)               # no label sentence, or the gender only in it
    if not m:
        return None
    return "female" if m.group(1).lower() in ("woman", "female", "girl", "lady") else "male"


DEVANAGARI, TAMIL_SCRIPT = re.compile("[\u0900-\u097F]"), re.compile("[\u0B80-\u0BFF]")


def parse_lid(text: str) -> str | None:
    """MOSS's answer to LID_QUESTION -> 'Hindi' / 'Tamil' (the ClipMeta spelling), or None when it names neither or
    both. The English word decides; a reply written only in one script (Devanagari / Tamil letters) counts too."""
    t = (text or "").lower()
    hi, ta = "hindi" in t, "tamil" in t
    if hi != ta:
        return "Hindi" if hi else "Tamil"
    if hi:
        return None
    d, m = bool(DEVANAGARI.search(text or "")), bool(TAMIL_SCRIPT.search(text or ""))
    return "Hindi" if d and not m else "Tamil" if m and not d else None


def given_ids(meta: dict) -> list[str]:
    """Atomic ids whose content the prompt handed to MOSS from the dataset metadata (the 'given' group): language
    (when it came from the metadata), gender, and the age range when an age is given. Round 0 gives none."""
    out = []
    if meta.get("language_from_metadata", True) and meta.get("language"):
        out.append("language")
    if meta.get("gender"):
        out.append("speaker_gender")
    if meta.get("age") or meta.get("age_range"):
        out.append("speaker_age_range")
    return out


def meta_from_dict(d: dict):
    return dc.ClipMeta(clip_id=d["clip_id"], in_manifest=True, language=d.get("language"), gender=d.get("gender"),
                       age=d.get("age"), age_range=d.get("age_range"), transcript_raw=d.get("transcript_raw") or "",
                       scenario=d.get("scenario"), source=d.get("source"), part=d.get("part"))


# ---------------------------------------------------------------------------------------------------------- jsonl
def load_jsonl(p) -> list[dict]:
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def parts_of(p) -> list[Path]:
    """Worker part files of a jsonl (name.w<i>.jsonl), not merged yet."""
    p = Path(p)
    return sorted(p.parent.glob(p.stem + ".w*.jsonl"))


def load_all(p) -> list[dict]:
    """The merged file plus any worker parts not merged yet (a run that stopped)."""
    rows = load_jsonl(p)
    for q in parts_of(p):
        rows += load_jsonl(q)
    return rows


def merge_parts(p, key=lambda r: (r["clip_id"], str(r["k"]))) -> int:
    """Append the worker parts' rows not already in p (by key) to p, delete the parts; returns rows added."""
    p = Path(p)
    have = {key(r) for r in load_jsonl(p)}
    new = []
    for q in parts_of(p):
        for r in load_jsonl(q):
            if key(r) not in have:
                have.add(key(r)); new.append(r)
    append_jsonl(p, new)
    for q in parts_of(p):
        q.unlink()
    return len(new)


def append_jsonl(p, rows) -> None:
    with open(p, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------- parallel workers
def gpu_count() -> int:
    """GPUs visible, without initialising CUDA in the parent (nvidia-smi -L)."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return max(1, sum(l.startswith("GPU ") for l in r.stdout.splitlines()))
    except Exception:
        return 1


def strip_args(argv, names) -> list[str]:
    """argv without the given options (and their values)."""
    out_, skip = [], False
    for t in argv:
        if skip:
            skip = False
            continue
        if t in names:
            skip = True
            continue
        if any(t.startswith(n + "=") for n in names):
            continue
        out_.append(t)
    return out_


@contextlib.contextmanager
def load_lock(lock_file, active=True):
    """Workers load their model one at a time (CPU RAM / disk); generation then runs on all GPUs at once."""
    fcntl = None
    if active:
        try:
            import fcntl
        except ImportError:                        # Windows: no lock needed for the CPU dry runs
            fcntl = None
    if fcntl is None:
        yield
        return
    with open(lock_file, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def spawn_workers(script, base_args, stage, n, mock=False, extra=()):
    """Run `python script <base_args> --stage <stage> --worker i --n-workers n <extra>` as n processes, worker i on
    GPU i (CUDA_VISIBLE_DEVICES=i, so its models load on 'cuda:0'), streaming their output prefixed [gpu i].
    Returns (return codes, last 40 lines of each worker)."""
    procs = []
    for i in range(n):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        if not mock:
            env["CUDA_VISIBLE_DEVICES"] = str(i)
        cmd = [sys.executable, "-u", *(["-B"] if sys.flags.dont_write_bytecode else []), str(script), *base_args,
               "--stage", stage, "--worker", str(i), "--n-workers", str(n), *extra]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      encoding="utf-8", errors="replace", env=env))
    tails, lock = [collections.deque(maxlen=40) for _ in procs], threading.Lock()

    def pump(i, pr):
        for line in pr.stdout:
            tails[i].append(line.rstrip())
            with lock:
                print(f"[gpu {i}] {line.rstrip()}", flush=True)

    th = [threading.Thread(target=pump, args=(i, pr), daemon=True) for i, pr in enumerate(procs)]
    for t in th:
        t.start()
    for pr in procs:
        pr.wait()
    for t in th:
        t.join()
    return [pr.returncode for pr in procs], tails


class _LineFile:
    """tqdm's carriage-return refreshes as whole lines: worker output is streamed line by line (spawn_workers) and the
    notebook shows `!python` output as lines, so a bar never merges with the prints around it."""
    def __init__(self, f):
        self.f = f

    def write(self, s):
        s = str(s).replace("\r", "").strip()
        if s:
            self.f.write(s + "\n")
            self.f.flush()

    def flush(self):
        self.f.flush()


class _NoBar:
    def update(self, n=1):
        pass

    def close(self):
        pass


def progress(total: int, desc: str, unit: str = "item", mininterval: float = 60.0):
    """A tqdm progress bar for an item loop: one line at most every `mininterval` s with done / total, elapsed, the
    estimated time left and the average rate (smoothing 0), e.g. 'caption:  40%|####      | 10/25 [05:12<07:48,
    31.2s/run]'; the last line (close) has the total time. A no-op without tqdm."""
    try:
        from tqdm import tqdm
    except Exception:
        return _NoBar()
    return tqdm(total=total, desc=desc, unit=unit, file=_LineFile(sys.stdout), mininterval=mininterval, ascii=True,
                ncols=90, dynamic_ncols=False, leave=True, smoothing=0)


def time_script(script: str, stage: str, out=None, gpus: int = 1) -> None:
    """Record this script's run time for the run-time / GPU-hours table: at exit (also after a failure, which the
    problem statement counts too) one row goes to $ZS_TIMINGS: script, stage, output folder, GPUs used, seconds,
    gpu_hours = seconds x GPUs / 3600, start, end. Call it once in the parent process, never in a worker. Nothing is
    written when ZS_TIMINGS is not set."""
    path = os.environ.get("ZS_TIMINGS")
    if not path:
        return
    t0, start = time.time(), time.strftime("%Y-%m-%d %H:%M:%S")

    def _write():
        sec = time.time() - t0
        try:
            append_jsonl(path, [{"script": script, "stage": stage, "out": Path(out).name if out else "", "gpus": gpus,
                                 "seconds": round(sec, 1), "gpu_hours": round(sec * gpus / 3600, 4), "start": start,
                                 "end": time.strftime("%Y-%m-%d %H:%M:%S")}])
        except Exception as e:                  # timing must never break a run
            print(f"(timing not recorded: {e})", flush=True)

    atexit.register(_write)


def eval_clip_ids(con, langs=("hindi", "tamil"), per_lang=5, seed=1500, min_s=6.0, max_s=25.0) -> set:
    """The zero-shot evaluation clips, picked with the teammate's rule (as zs_prepare.py does)."""
    out = set()
    for lang in langs:
        ids = [r[0] for r in con.execute(
            "select clip_id from training_clips where status='done' and language=? and duration_s between ? and ? "
            "and claims_json is not null order by clip_id", (lang, min_s, max_s))]
        out |= set(random.Random(seed).sample(ids, min(per_lang, len(ids))))
    return out


def boot_ci(xs, n=1000, seed=1500):
    """95% bootstrap CI of the mean (n resamples, seeded; 2.5% / 97.5% positions, no interpolation)."""
    xs = [float(x) for x in xs if x is not None]
    if len(xs) < 2:
        return None
    r = random.Random(seed)
    reps = sorted(sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(reps[int(0.025 * n) - 1], 3), round(reps[int(0.975 * n) - 1], 3)]


# ---------------------------------------------------------------------------------------------------------- text
def clean_moss(text: str) -> str:
    """MOSS output -> description text: drop any <think> block, code fences and a 'Description:' lead-in."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    t = t.replace("<think>", "").replace("</think>", "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    t = re.sub(r"^(?:description|answer)\s*:\s*", "", t, flags=re.I).strip()
    return t


def parse_json(text: str) -> dict | None:
    """As the golden runner does (pipeline/client.py parse_json), then the teammate's tolerant extract_json."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:] if "\n" in t else t
    i, j = t.find("{"), t.rfind("}")
    if 0 <= i < j:
        try:
            obj = json.loads(t[i:j + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    from models import extract_json
    obj = extract_json(t)
    return obj if isinstance(obj, dict) else None


def moss_chatml(system: str, user: str) -> str:
    """Our own ChatML with the golden DESCRIBE_SYSTEM as the system turn. MossAudioProcessor uses a prompt that
    already contains the audio span as-is (it appends nothing), so the assistant header is written here."""
    return ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>\n" + user + "<|im_end|>\n"
            "<|im_start|>assistant\n")


# ---------------------------------------------------------------------------------------------------------- groups
GIVEN_ALWAYS = set(dc.CODE_CLAIMS)                   # language, speaker_gender: written by code from the metadata
                                                     # (oracle only; round 0 gives none, see given_ids)
# ids whose content comes from a MEASURED line (describe_clip.facts_text): duration, speech stretches, pauses, pitch,
# phrase pitch moves, phrase pace, onsets, quieter phrases / loudness change, overall pace, channel, noise floor,
# room, clipping
MEASURED_IDS = {
    "speech_duration", "breath_group",
    "pause_presence", "pause_location", "pause_duration", "pause_frequency",
    "median_f0", "pitch_level", "pitch_range", "pitch_variability", "pitch_contour", "pitch_rise", "pitch_fall",
    "pitch_jump", "pitch_stability", "rising_intonation", "falling_intonation", "phrase_ending_type",
    "phrase_final_change",
    "speaking_rate", "syllables_per_second", "rate_change", "rate_progression",
    "onset_type", "abrupt_onset",
    "loudness_level", "loudness_stability",
    "bandwidth_cutoff", "bandwidth_limitation", "phone_channel", "noise_floor", "hiss", "clipping", "distortion",
    "reverberation_presence", "reverberation_strength", "reverberation_decay", "dry_versus_echoey", "room_type",
    "room_size",
}
INTENT_ITEMS = {"addressee", "subtext", "change"}
GROUPS = ("given", "measured", "heard", "intent")


def group_of(atomic_id: str, item: str, given=()) -> str:
    """given = handed to MOSS from the metadata (the ids in `given`, see given_ids; empty in round 0);
    measured = copied from MEASURED; intent = addressee/subtext/change;
    heard = everything else MOSS must get by listening (language, gender, voice quality, accent, events ...)."""
    if atomic_id in set(given or ()):
        return "given"
    if atomic_id in MEASURED_IDS:
        return "measured"
    if item in INTENT_ITEMS:
        return "intent"
    return "heard"


# ---------------------------------------------------------------------------------------------------------- models
def _bf16(torch):
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def load_wav_mono(path, sr: int):
    """16 kHz mono float32 numpy, the same array MOSS's load_audio returns (torchaudio.load is not needed)."""
    import numpy as np
    import soundfile as sf
    y, s = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if s != sr:
        y = dc._resample(y, int(s), int(sr)).astype(np.float32)
    return y


class Moss:
    """OpenMOSS-Team/MOSS-Audio-8B-Instruct through the repo's own classes (as in the repo's infer.py and the
    teammate's models.MossCaptioner), with the golden describe prompt as a real system turn."""

    def __init__(self, repo_dir, weights_dir, device=DEV_MOSS):
        import torch
        sys.path.insert(0, str(repo_dir))
        from src.modeling_moss_audio import MossAudioModel
        from src.processing_moss_audio import MossAudioProcessor
        self.torch = torch
        self.model = MossAudioModel.from_pretrained(str(weights_dir), trust_remote_code=True, dtype="auto",
                                                    device_map=device).eval()
        self.proc = MossAudioProcessor.from_pretrained(str(weights_dir), trust_remote_code=True,
                                                       enable_time_marker=True)
        self.sr = int(self.proc.config.mel_sr)

    def generate(self, wav_path, chatml: str, temperature=0.8, top_p=0.95, top_k=50, max_new_tokens=1400,
                 seed: int | None = None) -> str:
        """One output. temperature=None -> greedy (do_sample=False); else sampled, seeded per call (reproducible)."""
        torch = self.torch
        raw = load_wav_mono(wav_path, self.sr)
        inp = self.proc(text=chatml, audios=[raw], return_tensors="pt").to(self.model.device)
        if inp.get("audio_data") is not None:
            inp["audio_data"] = inp["audio_data"].to(self.model.dtype)
        inp["audio_input_mask"] = inp["input_ids"] == self.proc.audio_token_id
        if temperature is None:              # greedy; only do_sample is passed (MOSS has its own model class)
            kw = dict(do_sample=False)
        else:
            if seed is not None:
                torch.manual_seed(seed)
            kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
        with torch.no_grad():
            g = self.model.generate(**inp, max_new_tokens=max_new_tokens, num_beams=1, use_cache=True, **kw)
        return self.proc.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    def caption(self, wav_path, chatml: str, n: int = 5, temperature=0.8, top_p=0.95, top_k=50,
                max_new_tokens=1400, seed: int | None = None) -> list[str]:
        """n sampled outputs (kept for compatibility; zs_run calls generate() once per run)."""
        return [self.generate(wav_path, chatml, temperature, top_p, top_k, max_new_tokens,
                              None if seed is None else seed + i) for i in range(n)]

    def ask(self, wav_path, question: str, max_new_tokens: int = 5) -> str:
        """A short question about the audio, greedy, plain assistant system turn (the language ID)."""
        return self.generate(wav_path, moss_chatml("You are a helpful assistant.", question), temperature=None,
                             max_new_tokens=max_new_tokens).strip()


def is_fp8_checkpoint(path) -> bool:
    """True for a checkpoint quantized with fine-grained FP8 (e.g. Qwen/Qwen3-14B-FP8)."""
    try:
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return str((cfg.get("quantization_config") or {}).get("quant_method", "")).lower() == "fp8"


def fp8_patch(M, torch) -> None:
    """Fix transformers' fine-grained FP8 layers (transformers/integrations/finegrained_fp8.py, 4.57.1).

    1. act_quant divides every block of 128 activations by max|x| / 448 with no guard. An all-zero block (the left
       padding of a batch) gives 0/0 = NaN, and attention spreads the NaN through the whole padded sequence. That
       sequence then turns into garbage that never ends (Kaggle convbench: the shorter prompt of every batch of 2
       failed, 8/8). Here a zero block keeps scale 1, so it quantizes to 0; every other block is quantized as before
       (same math, float32, same shapes and dtypes).
    2. FP8Linear.forward synchronizes the GPU after every layer, which only slows decoding; dropped.
    M is the finegrained_fp8 module (or a stand-in with the same names, for tests)."""
    F = torch.nn.functional

    def act_quant(x, block_size=128):
        assert x.shape[-1] % block_size == 0
        xb = x.reshape(*x.shape[:-1], x.shape[-1] // block_size, block_size).float()
        s = xb.abs().amax(dim=-1) / 448.0
        s = torch.where(s == 0, torch.ones_like(s), s)
        y = (xb / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(x.shape)
        return y, s

    def forward(self, input):
        if self.weight.element_size() > 1:
            return F.linear(input, self.weight, self.bias)
        ctx = torch.cuda.device(input.device) if input.device.type == "cuda" else contextlib.nullcontext()
        with ctx:
            qinput, scale = M.act_quant(input, self.block_size[1])
            output = M.w8a8_block_fp8_matmul_triton(qinput, self.weight, scale, self.weight_scale_inv,
                                                    self.block_size, output_dtype=input.dtype)
        if self.bias is not None:
            output = output + self.bias
        return output.to(dtype=input.dtype)

    M.act_quant = act_quant
    M.FP8Linear.forward = forward


class Qwen3:
    """Qwen3 causal LM, thinking off, greedy: Qwen/Qwen3-8B (bf16) or Qwen/Qwen3-14B-FP8 (fine-grained FP8, patched
    by fp8_patch and checked by fp8_check after loading). Converter (golden CONVERT prompt) and judge (verdict() is
    the teammate's models.QwenLLM.verdict, unchanged)."""

    def __init__(self, path, device=DEV_QWEN):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.max_batch = 1 << 30
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        fp8 = is_fp8_checkpoint(path)
        if fp8:
            try:
                from transformers.integrations import finegrained_fp8
                fp8_patch(finegrained_fp8, torch)
                print("FP8: patched transformers' act_quant (zero blocks) and FP8Linear.forward (no per-layer sync)",
                      flush=True)
            except Exception as e:
                print(f"FP8: patch NOT applied ({type(e).__name__}: {e}); fp8_check decides the batch size", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(path), device_map=device, dtype=_bf16(torch)).eval()
        if fp8:
            self.fp8_check()

    def fp8_check(self) -> None:
        """A left-padded batch must give the same next token as the prompt alone. If it does not, convert one prompt
        at a time (no padding: correct, but slower); if even a single prompt gives NaN, stop."""
        torch = self.torch
        sysm = "You are a careful assistant."
        long_p = self._prompt(sysm, "List the numbers from one to twenty in English words, separated by commas.")
        short_p = self._prompt(sysm, "Say hello.")
        enc = self.tok([long_p, short_p], return_tensors="pt", padding=True).to(self.model.device)
        pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
        one = self.tok([short_p], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            lb = self.model(**enc, position_ids=pos).logits[1, -1].float()
            l1 = self.model(**one).logits[0, -1].float()
        n_pad = int((enc["attention_mask"][1] == 0).sum())
        if not bool(torch.isfinite(l1).all()):
            raise RuntimeError("FP8 check: a single prompt gives non-finite logits; this FP8 model cannot be used")
        finite = bool(torch.isfinite(lb).all())
        top1 = int(l1.argmax())
        ok = finite and top1 in lb.topk(3).indices.tolist()
        if ok:
            print(f"FP8 check: OK (a batch with {n_pad} padding tokens gives finite logits and the same next token "
                  f"as the prompt alone)", flush=True)
        else:
            self.max_batch = 1
            print(f"FP8 check: FAILED (padded batch: finite={finite}, top-1 agrees={finite and top1 == int(lb.argmax())})"
                  f" -> converting one prompt at a time (correct, slower)", flush=True)

    def _prompt(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def chat_batch(self, system: str, users: list[str], max_new_tokens: int = 3000, batch_size: int = 4) -> list[str]:
        outs = []
        batch_size = max(1, min(batch_size, self.max_batch))
        for i in range(0, len(users), batch_size):
            enc = self.tok([self._prompt(system, u) for u in users[i:i + batch_size]], return_tensors="pt",
                           padding=True).to(self.model.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                        top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
            n_in = enc["input_ids"].shape[1]
            outs += [self.tok.decode(row[n_in:], skip_special_tokens=True).strip() for row in g]
            print(f"  convert batch {i // batch_size + 1}/{(len(users) + batch_size - 1) // batch_size} done", flush=True)
        return outs

    def chat(self, system, user, max_new_tokens=400):
        """One prompt, greedy (used by the judge's verdict(), 40 new tokens)."""
        enc = self.tok(self._prompt(system, user), return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                    top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def verdict(self, field, gt_text, cap_text):
        from models import QwenLLM
        return QwenLLM.verdict(self, field, gt_text, cap_text)        # the teammate's judge prompt, unchanged


# ---------------------------------------------------------------------------------------------------------- mocks
class MockMossProse:
    """--mock: returns the golden description for every run (the scoring chain must then give ~1.0)."""
    def __init__(self, gts):
        self.by = {g["clip_id"]: g for g in gts}

    def caption(self, wav_path, chatml, n=5, **kw):
        return [self.by[Path(wav_path).stem]["description"] for _ in range(n)]

    def generate(self, wav_path, chatml, **kw):
        return self.by[Path(wav_path).stem]["description"]


class MockConverter:
    """--mock: returns the golden claims (flat readable-key form) for a golden description."""
    def __init__(self, gts):
        self.flat, self.full, self.short = {}, {}, {}
        for g in gts:
            items = []
            for p in g["claims"]:
                for a in p["atomics"]:
                    if a["atomic_id"] == "language":       # always written by code; speaker_gender is dropped by
                        continue                            # describe_clip.expand only when the gender is given
                    c = {"id": a["atomic_id"], "label": a.get("label")}
                    for src, dst in (("value", "value"), ("unit", "unit"), ("start", "start"), ("end", "end"),
                                     ("event_label", "event"), ("source_span", "span")):
                        if a.get(src) is not None:
                            c[dst] = a[src]
                    items.append(c)
            first = re.match(r"^[^.]*?\d+(?:\.\d)? s\.", g["description"] or "")
            js = json.dumps({"claims": items}, ensure_ascii=False)
            self.full[g["description"]] = js
            self.flat[first.group(0) if first else g["description"]] = js
            short = re.search(r"\b[A-Z][a-z]+, \d+(?:\.\d)? s\.", first.group(0) if first else "")
            if short:                                    # 'Hindi, 6.5 s.': survives a changed speech-mode label
                self.short[short.group(0)] = js

    def chat_batch(self, system, users, max_new_tokens=3000, batch_size=4):
        """The golden claims of the clip whose golden description, first sentence ('Read sentence, Hindi, 6.5 s.')
        or language + duration ('Hindi, 6.5 s.') is in the description."""
        out = []
        for u in users:
            hit = next((v for d, v in self.full.items() if d and d in u), None) or \
                next((v for d, v in self.flat.items() if d and d in u), None) or \
                next((v for d, v in self.short.items() if d and d in u), '{"claims": []}')
            out.append(hit)
        return out
