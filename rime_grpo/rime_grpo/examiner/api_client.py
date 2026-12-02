"""API examiner (OpenRouter): one call per caption with the grounded prompt of api_prompts.py.

Same interface as the local `Examiner` (client.py): `await score(caption, questions, anchors) -> (letters, spans)`.
A caption that cannot be scored raises `ExaminerError` (the trainer then drops its group; a failed call must never
turn into a reward).

Protection against rate limits and outages
  - at most `concurrency` calls in flight; the limit is halved on a 429 (floor `min_concurrency`) and grows back by
    one for every `grow_every` successes
  - optional requests-per-minute cap (token bucket)
  - after a 429 all calls pause for the server's Retry-After (or the backoff), not only the one that was refused
  - every call is retried up to `max_retries` times on 429 / 5xx / timeout / connection error / unusable JSON, with
    exponential backoff and jitter
Prompt caching
  - the static system prompt is marked for explicit caching (cache=True). The provider keeps it ~5 minutes
    (measured: hit after ~2-3 min idle, gone after 5.5 min). If the last successful call is older than
    `warmup_after_s`, the next call goes alone and writes the cache; the others wait for it and then read it.
  - caching is per provider, so the provider is pinned.

The key is read from the environment or .env (OPENROUTER_API_KEY) and never logged. No identifying headers are sent.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import api_prompts as AP

ROOT = Path(__file__).resolve().parents[2]
LETTERS = {"A", "B", "C", "D", "E"}


class ExaminerError(RuntimeError):
    """A caption could not be scored after all retries."""


def read_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    env = ROOT / ".env"
    if env.is_file():
        for line in open(env, encoding="utf-8"):
            k, _, v = line.strip().partition("=")
            if k.strip() == "OPENROUTER_API_KEY" and v.strip():
                return v.strip().strip('"').strip("'")
    raise ExaminerError("OPENROUTER_API_KEY is not set (environment or .env)")


@dataclass
class ApiStats:
    calls: int = 0                 # successful calls
    attempts: int = 0              # HTTP attempts, including retried ones
    retries: int = 0
    rate_limited: int = 0          # 429 responses
    server_errors: int = 0         # 5xx, timeouts, connection errors
    bad_output: int = 0            # replies that were not the requested JSON
    failures: int = 0              # captions given up on
    warmups: int = 0               # times a call went first to write the cache
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latencies: list = field(default_factory=list)
    concurrency_now: int = 0
    concurrency_min_seen: int = 0

    def snapshot(self) -> dict:
        lat = sorted(self.latencies)
        d = {k: getattr(self, k) for k in ("calls", "attempts", "retries", "rate_limited", "server_errors",
                                           "bad_output", "failures", "warmups", "prompt_tokens", "completion_tokens",
                                           "cached_tokens", "cache_write_tokens", "concurrency_now",
                                           "concurrency_min_seen")}
        d["cost_usd"] = round(self.cost_usd, 6)
        d["cached_share"] = round(self.cached_tokens / self.prompt_tokens, 3) if self.prompt_tokens else 0.0
        d["latency_p50_s"] = round(lat[len(lat) // 2], 2) if lat else None
        d["latency_p95_s"] = round(lat[int(0.95 * (len(lat) - 1))], 2) if lat else None
        return d

    def take_latencies(self) -> None:
        self.latencies = []


class _Limiter:
    """Adaptive concurrency + optional requests-per-minute cap + shared pause after a 429."""

    def __init__(self, limit: int, floor: int, rpm: int, grow_every: int = 20):
        self.max, self.floor, self.limit = limit, max(1, floor), limit
        self.in_flight, self.ok_streak, self.grow_every = 0, 0, grow_every
        self.pause_until = 0.0
        self.rpm, self.tokens, self.t_last = rpm, float(rpm), time.monotonic()
        self.cond: asyncio.Condition | None = None
        self.loop = None

    def _condition(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self.cond is None or self.loop is not loop:
            self.cond, self.loop = asyncio.Condition(), loop
        return self.cond

    async def acquire(self) -> None:
        cond = self._condition()
        async with cond:
            while True:
                now = time.monotonic()
                wait = self.pause_until - now
                if wait <= 0 and self.in_flight < self.limit:
                    if not self.rpm:
                        break
                    self.tokens = min(float(self.rpm), self.tokens + (now - self.t_last) * self.rpm / 60.0)
                    self.t_last = now
                    if self.tokens >= 1.0:
                        self.tokens -= 1.0
                        break
                    wait = (1.0 - self.tokens) * 60.0 / self.rpm
                try:
                    await asyncio.wait_for(cond.wait(), timeout=max(0.01, wait) if wait > 0 else None)
                except asyncio.TimeoutError:
                    pass
            self.in_flight += 1

    async def release(self, ok: bool) -> None:
        cond = self._condition()
        async with cond:
            self.in_flight -= 1
            if ok:
                self.ok_streak += 1
                if self.ok_streak >= self.grow_every and self.limit < self.max:
                    self.limit += 1
                    self.ok_streak = 0
            cond.notify_all()

    async def rate_limited(self, pause_s: float) -> None:
        cond = self._condition()
        async with cond:
            self.limit = max(self.floor, self.limit // 2)
            self.ok_streak = 0
            self.pause_until = max(self.pause_until, time.monotonic() + pause_s)
            cond.notify_all()


class ApiExaminer:
    def __init__(self, model: str = "qwen/qwen3.7-flash", provider: str = "alibaba", prompt_version: str = "v4",
                 cache: bool = True, warmup_after_s: float = 240.0, concurrency: int = 64, min_concurrency: int = 4,
                 rpm: int = 0, max_retries: int = 6, backoff_base_s: float = 1.0, backoff_max_s: float = 30.0,
                 timeout_s: float = 90.0, max_tokens: int = 1500, base_url: str = "https://openrouter.ai/api/v1",
                 api_key: str | None = None):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key or read_api_key(), timeout=timeout_s,
                                  max_retries=0)
        self.model, self.version, self.cache = model, prompt_version, cache
        self.warmup_after_s, self.max_retries = warmup_after_s, max_retries
        self.backoff_base_s, self.backoff_max_s, self.max_tokens = backoff_base_s, backoff_max_s, max_tokens
        self.extra = {"usage": {"include": True}, "reasoning": {"enabled": False}}
        if provider:
            self.extra["provider"] = {"order": [provider], "allow_fallbacks": False}
        self.limiter = _Limiter(concurrency, min_concurrency, rpm)
        self.stats = ApiStats(concurrency_now=concurrency, concurrency_min_seen=concurrency)
        self.last_ok = 0.0                      # monotonic time of the last successful call
        self._warming: asyncio.Event | None = None
        self.last_error = ""

    # ---- cache warm-up: the first call after an idle period goes alone ------------------------------------------
    async def _warm_gate(self) -> bool:
        """Returns True if this call is the one that writes the cache (it must call _warm_done afterwards)."""
        if not self.cache:
            return False
        if self._warming is not None:
            await self._warming.wait()
            return False
        if time.monotonic() - self.last_ok > self.warmup_after_s:
            self._warming = asyncio.Event()
            self.stats.warmups += 1
            return True
        return False

    def _warm_done(self) -> None:
        if self._warming is not None:
            self._warming.set()
            self._warming = None

    # ---- one call with retries ------------------------------------------------------------------------------------
    @staticmethod
    def _retry_after(exc) -> float | None:
        try:
            v = exc.response.headers.get("retry-after")
            return float(v) if v else None
        except Exception:  # noqa: BLE001
            return None

    def _validate(self, out, questions, anchors):
        if not isinstance(out, dict) or not isinstance(out.get("answers"), dict):
            return None
        ans = out["answers"]
        if any(str(ans.get(q["qid"], "")).strip().upper()[:1] not in LETTERS for q in questions):
            return None
        times = out.get("times") if isinstance(out.get("times"), dict) else {}
        if anchors and any(a["aid"] not in times for a in anchors):
            return None
        return ans, times

    async def _call(self, caption: str, questions: list[dict], anchors: list[dict]):
        import openai
        messages = AP.messages(caption, questions, anchors, self.version, cache=self.cache)
        schema = AP.schema(questions, anchors)
        last = "no attempt"
        for attempt in range(self.max_retries + 1):
            await self.limiter.acquire()
            result, pause, fatal = None, None, None
            try:
                self.stats.attempts += 1
                t0 = time.perf_counter()
                r = await self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.0, max_tokens=self.max_tokens, seed=0,
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": "result", "schema": schema, "strict": True}},
                    extra_body=self.extra)
                dt = time.perf_counter() - t0
                u = r.usage
                if u is not None:
                    self.stats.prompt_tokens += u.prompt_tokens or 0
                    self.stats.completion_tokens += u.completion_tokens or 0
                    pd = getattr(u, "prompt_tokens_details", None)
                    if pd is not None:
                        self.stats.cached_tokens += getattr(pd, "cached_tokens", 0) or 0
                        self.stats.cache_write_tokens += (getattr(pd, "cache_write_tokens", 0)
                                                          or (getattr(pd, "model_extra", None) or {}).get(
                                                              "cache_write_tokens", 0) or 0)
                    self.stats.cost_usd += float((u.model_extra or {}).get("cost", 0) or 0)
                txt = (r.choices[0].message.content or "").strip() if r.choices else ""
                if txt.startswith("```"):
                    txt = txt.strip("`").removeprefix("json").strip()
                try:
                    result = self._validate(json.loads(txt), questions, anchors)
                except json.JSONDecodeError:
                    result = None
                if result is None:
                    self.stats.bad_output += 1
                    last = "unusable JSON reply"
                else:
                    self.stats.calls += 1
                    self.stats.latencies.append(dt)
                    self.last_ok = time.monotonic()
            except openai.RateLimitError as e:
                self.stats.rate_limited += 1
                pause = self._retry_after(e) or min(self.backoff_max_s, self.backoff_base_s * 2 ** attempt)
                last = "429 rate limited"
            except (openai.APITimeoutError, openai.APIConnectionError) as e:
                self.stats.server_errors += 1
                last = type(e).__name__
            except openai.APIStatusError as e:
                if e.status_code in (400, 401, 402, 403, 404):   # bad request / key / credit: retrying cannot help
                    fatal = f"HTTP {e.status_code}"
                else:
                    self.stats.server_errors += 1
                last = f"HTTP {e.status_code}"
            finally:
                await self.limiter.release(result is not None)
            if pause is not None:
                await self.limiter.rate_limited(pause)
                self.stats.concurrency_min_seen = min(self.stats.concurrency_min_seen, self.limiter.limit)
            self.stats.concurrency_now = self.limiter.limit
            if result is not None:
                return result
            if fatal:
                break
            if attempt < self.max_retries:
                self.stats.retries += 1
                delay = min(self.backoff_max_s, self.backoff_base_s * 2 ** attempt)
                await asyncio.sleep(delay * (0.5 + random.random()))
        self.stats.failures += 1
        self.last_error = last
        raise ExaminerError(f"examiner call failed ({last})")

    # ---- public interface (same as examiner.client.Examiner) ----------------------------------------------------
    async def score(self, caption: str, questions: list[dict], anchors: list[dict],
                    per_question: bool = False) -> tuple[dict, dict]:
        if not questions and not anchors:
            return {}, {}
        warmer = await self._warm_gate()
        try:
            return await self._call(caption, questions, anchors)
        finally:
            if warmer:
                self._warm_done()

    async def esr(self, caption: str, questions: list[dict], per_question: bool = False) -> dict:
        return (await self.score(caption, questions, []))[0]

    async def ectr(self, caption: str, anchors: list[dict]) -> dict:
        return (await self.score(caption, [], anchors))[1]

    async def close(self) -> None:
        await self.client.close()
