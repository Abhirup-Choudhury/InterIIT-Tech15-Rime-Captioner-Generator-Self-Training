"""Local audio-LLM backend: replaces the OpenRouter calls of describe_clip.call with a model that runs on this machine.

Same signature and return value as `describe_clip.call(s, system, user, audio_b64, json_out, kind) -> (reply, cost)`,
so the judge (relevance/judge.py) and the convert step (describe_clip.convert, for descriptions without claims) work
unchanged. Cost is always 0.0. Greedy decoding, so a reply is a function of (model, prompt, audio).

Model (settings.LOCAL_LLM_ID), about 8B and able to hear audio:
  * Qwen/Qwen2.5-Omni-7B   (default; only its "thinker" is loaded, ~9B parameters, ~18 GB in bf16, no speech output)
  * Qwen/Qwen2-Audio-7B-Instruct   (8.4B, ~17 GB in bf16; weaker at long JSON replies)
The same model answers text-only `convert` calls, so only one model sits in GPU memory.

One model, one GPU: generation is serialised by a lock. Threads still help, because the lock is released while the
main thread runs ASR / ECAPA / mHuBERT, and the judge prompt is built and the reply parsed outside the lock."""
import base64
import io
import json
import sys
import queue
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from core import settings

_LOAD_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()
_MODEL = {}           # "model", "processor", "family", "device"


@dataclass
class LocalSession:
    """Stands in for describe_clip.Session: llm.cached_call only reads `.log` (tokens of the last call)."""
    log: list = field(default_factory=list)


def family(model_id: str) -> str:
    low = model_id.lower()
    if "omni" in low:
        return "omni"
    if "qwen2-audio" in low or "qwen2_audio" in low:
        return "audio"
    raise ValueError(f"unsupported local LLM {model_id!r}: use a Qwen2.5-Omni or Qwen2-Audio checkpoint")


def model_path() -> str:
    """The folder under MODELS_DIR if it exists (offline machine), else the Hugging Face id."""
    return str(settings.LOCAL_LLM_DIR) if settings.LOCAL_LLM_DIR.is_dir() else settings.LOCAL_LLM_ID


def _load() -> dict:
    with _LOAD_LOCK:
        if _MODEL:
            return _MODEL
        import torch
        fam, path = family(settings.LOCAL_LLM_ID), model_path()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        rev = {"revision": settings.LOCAL_LLM_REVISION} if settings.LOCAL_LLM_REVISION and path == settings.LOCAL_LLM_ID else {}
        if fam == "omni":
            from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(path, dtype=dtype, **rev)
            processor = Qwen2_5OmniProcessor.from_pretrained(path, **rev)
        else:
            from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
            model = Qwen2AudioForConditionalGeneration.from_pretrained(path, dtype=dtype, **rev)
            processor = AutoProcessor.from_pretrained(path, **rev)
        model.to(device).eval()
        _MODEL.update(model=model, processor=processor, family=fam, device=device)
        return _MODEL


def preload() -> None:
    """Load the model now, in the calling thread (see scoring/report.py for why this must happen before other models are built)."""
    t0 = time.time()
    _load()
    print(f"local judge model loaded in {time.time() - t0:.0f} s: {settings.LOCAL_LLM_ID}", file=sys.stderr, flush=True)


def unload() -> None:
    """Free the GPU (for example before training the generator on the same card)."""
    with _LOAD_LOCK:
        _MODEL.clear()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def decode_wav(audio_b64: str) -> np.ndarray:
    """The base64 16 kHz mono WAV that judge_sample builds (describe_clip.wav_b64) -> float32 array."""
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(base64.b64decode(audio_b64)), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sr}")
    return y


def _inputs(m: dict, systems: list[str], users: list[str], wavs: list):
    """One padded batch. All rows have audio or none of them has (the caller groups them)."""
    proc = m["processor"]
    texts = []
    for system, user, wav in zip(systems, users, wavs):
        user_parts = [{"type": "text", "text": user}] + ([{"type": "audio", "audio": wav}] if wav is not None else [])
        conv = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": user_parts}]
        texts.append(proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False))
    proc.tokenizer.padding_side = "left"                        # generation continues from the right edge
    kw = {"text": texts, "return_tensors": "pt", "padding": True}
    if wavs[0] is not None:
        kw["audio"] = list(wavs)
        if m["family"] == "audio":
            kw["sampling_rate"] = 16000
    return proc(**kw).to(m["device"])


# ---- batching: callers (LLM_WORKERS threads) put a request in the queue and wait; ONE thread runs the model on up to
# LOCAL_LLM_BATCH requests at a time (greedy decoding, so a row's reply does not depend on its neighbours except for tiny bf16 padding effects).
_QUEUE: "queue.Queue" = queue.Queue()
_THREAD_STARTED = threading.Lock()
_STATS = {"batches": 0, "calls": 0, "seconds": 0.0, "t0": None}


class _Req:
    def __init__(self, system, user, wav, max_new):
        self.system, self.user, self.wav, self.max_new = system, user, wav, max_new
        self.done, self.result, self.error = threading.Event(), None, None


def _run_group(m: dict, reqs: list) -> None:
    """Answer these requests with one generate call (same max_new, same audio / no audio)."""
    import torch
    tok = m["processor"].tokenizer
    stop = [t for t in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if t is not None]
    with torch.inference_mode():
        inp = _inputs(m, [r.system for r in reqs], [r.user for r in reqs], [r.wav for r in reqs])
        n_pad = int(inp["input_ids"].shape[1])
        n_in = inp["attention_mask"].sum(dim=1).tolist()
        out = m["model"].generate(**inp, max_new_tokens=reqs[0].max_new, do_sample=False, temperature=None, top_p=None,
                                  top_k=None, eos_token_id=stop, pad_token_id=stop[0])    # the thinker's own config has no stop token
    for i, r in enumerate(reqs):
        new = out[i, n_pad:]
        n_out = int(new.shape[0])
        for j, t in enumerate(new.tolist()):                    # tokens up to the first stop token
            if t in stop:
                n_out = j
                break
        r.result = (tok.decode(new, skip_special_tokens=True), int(n_in[i]), n_out)


def _run_halving(m: dict, reqs: list) -> None:
    """Run the group; on out-of-memory (the prompt pass scores every position over the whole vocabulary: batch x length x 150k values)
    split it in half and try each half, down to one call at a time."""
    import torch
    try:
        _run_group(m, reqs)
    except Exception as e:
        torch.cuda.empty_cache()
        if len(reqs) == 1:
            reqs[0].error = e
            return
        print(f"[judge] batch of {len(reqs)} failed ({type(e).__name__}: {str(e)[:90]}); splitting into {len(reqs) // 2} + {len(reqs) - len(reqs) // 2}",
              file=sys.stderr, flush=True)
        half = len(reqs) // 2
        _run_halving(m, reqs[:half])
        _run_halving(m, reqs[half:])


def _serve() -> None:
    m = _load()
    while True:
        batch = [_QUEUE.get()]
        deadline = time.time() + settings.LOCAL_LLM_BATCH_WAIT
        while len(batch) < settings.LOCAL_LLM_BATCH:
            left = deadline - time.time()
            if left <= 0:
                break
            try:
                batch.append(_QUEUE.get(timeout=left))
            except queue.Empty:
                break
        groups: dict = {}
        for r in batch:
            groups.setdefault((r.max_new, r.wav is not None), []).append(r)
        for (max_new, has_audio), reqs in groups.items():
            t0 = time.time()
            try:
                _run_halving(m, reqs)
            finally:
                dt = time.time() - t0
                _STATS["batches"] += 1
                _STATS["calls"] += len(reqs)
                _STATS["seconds"] += dt
                _STATS["t0"] = _STATS["t0"] or t0
                ok = [r for r in reqs if r.result]
                print(f"[judge] batch {_STATS['batches']}: {len(reqs)} calls ({'audio' if has_audio else 'text'}), "
                      f"prompt up to {max((r.result[1] for r in ok), default=0)} tok, reply up to {max((r.result[2] for r in ok), default=0)} tok, "
                      f"{dt:.1f} s  |  total {_STATS['calls']} calls, {_STATS['calls'] / max(time.time() - _STATS['t0'], 1) * 60:.1f} calls/min, "
                      f"waiting {_QUEUE.qsize()}", file=sys.stderr, flush=True)
                for r in reqs:
                    r.done.set()


def _ensure_server() -> None:
    with _THREAD_STARTED:
        if not getattr(_ensure_server, "started", False):
            threading.Thread(target=_serve, name="judge-batcher", daemon=True).start()
            _ensure_server.started = True
            print(f"[judge] batching on: up to {settings.LOCAL_LLM_BATCH} calls per generate (wait {settings.LOCAL_LLM_BATCH_WAIT} s)", file=sys.stderr, flush=True)


def generate(system: str, user: str, audio_b64: str | None, max_new_tokens: int) -> tuple[str, int, int]:
    """(reply text, tokens in, tokens out). Blocks until the batcher thread has answered this request."""
    _load()
    _ensure_server()
    req = _Req(system, user, decode_wav(audio_b64) if audio_b64 else None, max_new_tokens)
    _QUEUE.put(req)
    req.done.wait()
    if req.error is not None:
        raise req.error
    return req.result


def parse_json(text: str) -> dict:
    """The first JSON object in the reply (code fences and chatter around it are ignored). If the reply was cut
    off inside the "checks" list, the complete entries before the cut are kept: a missing entry later becomes
    'judge gave no answer' (undecided), never a guess."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = body.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    try:
        return json.JSONDecoder().raw_decode(body[start:])[0]      # the first object; anything after it is ignored
    except json.JSONDecodeError:
        entries = re.findall(r'\{[^{}]*"id"[^{}]*\}', body[start:])
        parsed = []
        for e in entries:
            try:
                parsed.append(json.loads(e))
            except json.JSONDecodeError:
                pass
        if not parsed:
            raise
        return {"checks": parsed}


def call(s: LocalSession, system: str, user: str, audio_b64: str | None = None, json_out: bool = True,
         kind: str = "call"):
    """Drop-in for describe_clip.call. Retries once on unreadable JSON (with twice the token room), then raises
    RuntimeError(f"{kind}: ...") which llm.cached_call turns into 'judge call failed' (not cached, retried later)."""
    max_new = settings.LOCAL_LLM_MAX_NEW_TOKENS.get(kind, settings.LOCAL_LLM_MAX_NEW_TOKENS["judge"])
    last = None
    for attempt in range(2):
        t0 = time.time()
        try:
            text, tin, tout = generate(system, user, audio_b64, max_new * (2 if attempt else 1))
            s.log.append({"kind": kind, "seconds": round(time.time() - t0, 3), "tokens_in": tin, "tokens_out": tout,
                          "cost_usd": 0.0, "attempt": attempt + 1})
            if not json_out:
                return text.strip(), 0.0
            return parse_json(text), 0.0
        except (ValueError, json.JSONDecodeError) as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            s.log.append({"kind": kind, "error": last, "attempt": attempt + 1})
    raise RuntimeError(f"{kind}: {last}")
