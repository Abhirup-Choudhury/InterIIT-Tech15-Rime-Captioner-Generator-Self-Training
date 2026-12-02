"""In-process description -> claims conversion for the RL loop (no SQLite, no CLI), built from the benchmark converter's
own pieces so a claim produced here is exactly what convert.py would produce with the same profile:

  prompts       converter.prompt.Prompts (system.txt + group guide), prompt folder = loop/converter/prompts (v7s)
  request       pipeline.client.complete -> request_kwargs (model, provider pin, temperature 0, seed, json_schema)
  parse         converter.parse.parse (validate, drop nulls, close a missing "}"), one correction retry on bad JSON
  merge + pp-3  converter.postprocess.postprocess over the groups in GROUPS order (as runner.finalize)

Profile: loop/converter/loop_qwen37.toml (qwen/qwen3.7-flash on Alibaba, seed 0, explicit cache_control, prompt v7s),
chosen by loop/calibrate_converter.py on 200 GT descriptions (rubric score at the GT converter's own re-run level).
Descriptions are cut to the first 300 words (PS rule; pipeline.state.cut_words). `groups` selects a subset of the
five groups (phase 2 skips A1_prosody: those atoms are code-measured and judged by DSP).

    conv = Converter(); res = conv.convert([("id1", "text"), ...], groups=None)
    res["id1"] = {"claims": [...], "ok": True, "cost_usd": .., "error": None}
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import threading
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "loop" / "converter" / "loop_qwen37.toml"
sys.path.insert(0, str(ROOT / "loop" / "converter"))
import run_convert  # noqa: E402

run_convert.setup()
import openai  # noqa: E402
from converter.parse import parse as _parse  # noqa: E402
from converter.postprocess import postprocess  # noqa: E402
from converter.prompt import Prompts  # noqa: E402
from converter.schema import GROUPS, SCHEMA_VERSION  # noqa: E402
from pipeline import client as PC  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.state import cut_words  # noqa: E402

log = logging.getLogger("loop.converter")


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    for env in (ROOT / "rime_grpo" / ".env", ROOT / ".env"):
        if env.is_file():
            for line in env.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY not set (environment or rime_grpo/.env)")


class Converter:
    """Thread-safe front end: convert() runs the async batch on a private event loop thread."""

    def __init__(self, profile: str | Path = PROFILE, max_concurrent: int = 160, max_attempts: int = 5,
                 max_words: int = 300):
        self.cfg = load_config(str(profile))
        self.prompts = Prompts(self.cfg.prompt)
        self.flags = PC.Flags()
        self.max_concurrent, self.max_attempts, self.max_words = max_concurrent, max_attempts, max_words
        self.key = _api_key()
        self.stats = {"calls": 0, "retries": 0, "rate_limited": 0, "failed_items": 0, "cost_usd": 0.0,
                      "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "latencies": []}
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._sem = None
        self._thread.start()
        self._client = asyncio.run_coroutine_threadsafe(self._make_client(), self._loop).result()

    async def _make_client(self):
        self._sem = asyncio.Semaphore(self.max_concurrent)
        return PC.make_client(self.key, self.cfg)

    @property
    def version(self) -> dict:
        return {"model": self.cfg.model, "provider_only": list(self.cfg.provider_only), "prompt": self.prompts.pv,
                "seed": self.cfg.seed, "cache_control": self.cfg.cache_control}

    # ---- one group call ----------------------------------------------------------------------------------------------
    async def _call(self, msgs, grp):
        last = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                async with self._sem:
                    text, rec = await PC.complete(self._client, msgs, grp, self.cfg, self.flags, attempt)
                self._account(rec)
                return text, rec
            except (PC.LengthFinish, PC.ContentFilter) as e:
                self._account(getattr(e, "record", {}) or {})
                raise
            except Exception as e:                                  # noqa: BLE001
                if self.flags.json_schema_ok and PC.schema_rejected(e):
                    self.flags.json_schema_ok = False
                    continue
                action, reason = PC.classify(e)
                if action == "stop":
                    raise RuntimeError(f"converter stop: {reason}: {str(e)[:200]}") from e
                if action == "skip" and not isinstance(e, PC.EmptyReply):
                    raise
                last = e
                with self._lock:
                    self.stats["retries"] += 1
                    self.stats["rate_limited"] += int(reason == "rate")
                await asyncio.sleep(min(30.0, (2 ** attempt) * (1.5 if reason == "rate" else 0.5)) + random.random())
        raise RuntimeError(f"{grp}: {self.max_attempts} attempts failed: {type(last).__name__}: {str(last)[:160]}")

    def _account(self, rec: dict) -> None:
        with self._lock:
            self.stats["calls"] += 1
            self.stats["cost_usd"] += float(rec.get("cost_usd") or 0.0)
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                self.stats[k] += int(rec.get(k) or 0)
            if rec.get("total_s"):
                self.stats["latencies"].append(float(rec["total_s"]))

    async def _group(self, desc: str, grp: str):
        msgs = self.prompts.messages(grp, desc, self.cfg.cache_control)
        text, rec = await self._call(msgs, grp)
        claims, bad, err = _parse(text, grp)
        if rec.get("finish_reason") == "length":
            err = err or "truncated (max_tokens)"
        if err:                                                     # the converter's one correction retry
            text, rec = await self._call(Prompts.correction(msgs, text, err), grp)
            claims, bad, err = _parse(text, grp)
            if err:
                raise RuntimeError(f"{grp}: bad output after correction: {err}")
        return claims, bad

    async def _item(self, iid: str, desc: str, groups: list[str]):
        t0 = time.perf_counter()
        used, n_words, cut = cut_words(desc or "", self.max_words)
        if not used.strip():
            return iid, {"claims": [], "ok": True, "error": None, "words": 0, "cut": False, "seconds": 0.0}
        res = await asyncio.gather(*(self._group(used, g) for g in groups), return_exceptions=True)
        errs = [r for r in res if isinstance(r, BaseException)]
        if errs:
            with self._lock:
                self.stats["failed_items"] += 1
            return iid, {"claims": None, "ok": False, "error": f"{type(errs[0]).__name__}: {str(errs[0])[:200]}",
                         "words": n_words, "cut": cut, "seconds": round(time.perf_counter() - t0, 2)}
        raw = [dict(c, _group=g) for g, (claims, _bad) in zip(groups, res) for c in claims]
        kept, _pp = postprocess(raw, used)
        clean = [{k: v for k, v in c.items() if k != "_group"} for c in kept]
        return iid, {"claims": clean, "ok": True, "error": None, "words": n_words, "cut": cut,
                     "n_invalid": sum(len(b) for _c, b in res), "seconds": round(time.perf_counter() - t0, 2)}

    async def _batch(self, items, groups):
        out = await asyncio.gather(*(self._item(i, d, groups) for i, d in items))
        return dict(out)

    def submit(self, items: list[tuple[str, str]], groups: list[str] | None = None):
        """Start a batch in the background; returns a concurrent.futures.Future of {id: result}."""
        groups = [g for g in GROUPS if g in set(groups)] if groups else list(GROUPS)
        return asyncio.run_coroutine_threadsafe(self._batch(items, groups), self._loop)

    def convert(self, items: list[tuple[str, str]], groups: list[str] | None = None) -> dict:
        return self.submit(items, groups).result()

    def take_stats(self) -> dict:
        """Counters since the last call (latency p50 / p95), then reset."""
        with self._lock:
            s = dict(self.stats)
            lat = sorted(s.pop("latencies"))
            self.stats = {k: (0.0 if isinstance(v, float) else 0) for k, v in self.stats.items() if k != "latencies"}
            self.stats["latencies"] = []
        s["latency_p50"] = lat[len(lat) // 2] if lat else None
        s["latency_p95"] = lat[int(len(lat) * 0.95)] if lat else None
        s["cache_share"] = round(s["cached_tokens"] / s["prompt_tokens"], 3) if s["prompt_tokens"] else None
        return s


__all__ = ["Converter", "GROUPS", "SCHEMA_VERSION"]
