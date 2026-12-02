"""The API side: one AsyncOpenAI client, the converter call, error classification, the only retry loop (with_retries)
and the adaptive concurrency limit. Copied unchanged from updated_dataset/pipeline/client.py (the dataset run), except
the import paths, where the API key is looked up, and the X-Title header."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
import urllib.request

import openai
from openai import AsyncOpenAI

from converter.prompt import Prompts
from converter.schema import API_SCHEMA_VERSION, GROUPS, json_schema

from . import HERE

log = logging.getLogger("run_convert.client")

BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"
# fallback only (cost_estimated=1), when OpenRouter sends no usage.cost: USD per million tokens (in, out)
PRICE_PER_M = {"qwen/qwen3.7-flash": (0.03, 0.13), "deepseek/deepseek-v4-flash-0731": (0.04532, 0.13596)}


# ---- exceptions -----------------------------------------------------------------------------------------------------
class StopRun(Exception):
    """Account / auth / configuration problem: every later call would fail too. Stops the whole run (exit 3)."""
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


class Skip(Exception):
    """This clip cannot succeed as-is; the run moves on (status skipped)."""
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class RetryableFailure(Exception):
    """The retry cap was reached; the clip is marked failed_retryable (--retry-failed re-queues it)."""
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class CallProblem(Exception):
    """A completed HTTP call whose content is unusable; `record` is its call record (saved as a failed call)."""
    def __init__(self, record: dict, reason: str):
        super().__init__(reason)
        self.record, self.reason = record, reason


class EmptyReply(CallProblem):
    """No content with a normal finish (provider warm-up): retry after a fixed wait."""


class ContentFilter(CallProblem):
    """finish_reason content_filter: skip the clip."""


class LengthFinish(CallProblem):
    """finish_reason length with NO visible text: the reasoning used the whole max_tokens. Retrying the same request
    gives the same result (the 2026-11-29 DeepSeek test burned 4 x 80 s on one call), so the clip is marked
    failed_retryable at once with the token numbers; raise max_tokens or turn reasoning off, then --retry-failed."""


class InlineError(CallProblem):
    """HTTP 200 whose body is an error object; classified by its code like an HTTP error."""
    def __init__(self, record: dict, code, error_type):
        super().__init__(record, f"inline_{code}")
        self.code, self.error_type = code, error_type


# ---- classification ---------------------------------------------------------------------------------------------------
STOP_HINTS = {"auth": f"check {API_KEY_ENV} (environment, benchmarking_converter/.env or the parent folder's .env)",
              "credits": "add credits at openrouter.ai/settings/credits",
              "budget": "an OpenRouter budget / key limit blocks requests; raise it or wait for the reset",
              "no_provider": "no endpoint matches the provider pin in config.toml [model]; loosen it",
              "max_cost": "the --max-cost cap of this run was reached",
              "balance": "the key balance is below the projected cost (use --ignore-balance to run anyway)",
              "db": "the state database could not be written",
              "config": "fix the environment and start again"}


def classify_code(code, error_type, limit_source) -> tuple[str, str]:
    et, src = error_type, limit_source
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    if code == 401:
        return "stop", "auth"
    if code == 402:
        return ("retry", "in_flight") if src == "openrouter_in_flight_budget" else ("stop", "credits")
    if code == 403:
        return ("skip", "moderation") if et == "content_policy_violation" else ("stop", "budget")
    if code == 404:
        return "stop", "no_provider"
    if code == 429 or et in ("rate_limit_exceeded", "provider_overloaded"):
        return "retry", "rate"
    if code == 400:
        return "skip", et or "bad_request"
    if code is not None and (code >= 500 or code in (408, 502, 503)):
        return "retry", et or f"http_{code}"
    return "skip", f"unexpected_http_{code}" if code else "unexpected"


def classify(exc: BaseException) -> tuple[str, str]:
    """-> ('retry' | 'skip' | 'stop', reason)."""
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return "retry", "network"
    if isinstance(exc, openai.APIStatusError):
        body = exc.body if isinstance(exc.body, dict) else {}
        err = body.get("error") if isinstance(body.get("error"), dict) else {}
        meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
        return classify_code(exc.status_code, meta.get("error_type"), meta.get("limit_source"))
    if isinstance(exc, InlineError):
        return classify_code(exc.code, exc.error_type, None)
    return "skip", f"unexpected {type(exc).__name__}"


def retry_after(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    try:
        v = resp.headers.get("retry-after") if resp is not None else None
        return min(120.0, float(v)) if v else None
    except (TypeError, ValueError, AttributeError):
        return None


def schema_rejected(exc: BaseException) -> bool:
    """A 400 that complains about response_format / json_schema: fall back to json_object (as converter_api does)."""
    if not isinstance(exc, openai.BadRequestError):
        return False
    low = str(exc).lower()
    return "response_format" in low or "json_schema" in low or "schema" in low


# ---- key / credits ------------------------------------------------------------------------------------------------------
def get_api_key(cli_key: str | None) -> str:
    """--api-key, $OPENROUTER_API_KEY, benchmarking_converter/.env or the parent folder's .env (new_conv/.env, the
    key the dataset run used); cleaned of spaces, quotes and 'Bearer'. Never logged."""
    try:
        from dotenv import load_dotenv
        for env in (os.path.join(HERE, ".env"), os.path.join(os.path.dirname(HERE), ".env")):
            if os.path.isfile(env):
                load_dotenv(env)            # never overrides a variable already set
    except ImportError:
        pass
    key = cli_key or os.environ.get(API_KEY_ENV, "")
    key = re.sub(r"[\s​‌‍﻿]+", "", key).strip('"').strip("'")
    key = re.sub(r"^(Bearer|Authorization:)", "", key, flags=re.I)
    if not key:
        raise SystemExit(f"No API key: add {API_KEY_ENV}=sk-or-v1-... to benchmarking_converter/.env, export it, "
                         "or pass --api-key.")
    return key


def credits_snapshot(key: str) -> dict:
    """OpenRouter /key and /credits flattened (None where unavailable)."""
    out: dict = {}
    for name, path in (("key", "/key"), ("credits", "/credits")):
        try:
            req = urllib.request.Request(BASE_URL + path, headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=20) as r:
                out[name] = json.loads(r.read().decode()).get("data") or {}
        except Exception as e:                                       # noqa: BLE001
            out[name] = {}
            out[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    k, a = out["key"], out["credits"]
    return {"key_usage_usd": k.get("usage"), "key_limit_usd": k.get("limit"),
            "key_limit_remaining_usd": k.get("limit_remaining"),
            "account_total_credits_usd": a.get("total_credits"), "account_total_usage_usd": a.get("total_usage"),
            "errors": {n: out[n] for n in ("key_error", "credits_error") if n in out}}


def balance_remaining(snap: dict) -> float | None:
    if isinstance(snap.get("key_limit_remaining_usd"), (int, float)):
        return float(snap["key_limit_remaining_usd"])
    tc, tu = snap.get("account_total_credits_usd"), snap.get("account_total_usage_usd")
    if isinstance(tc, (int, float)) and isinstance(tu, (int, float)):
        return float(tc) - float(tu)
    return None


# ---- the client and the call ----------------------------------------------------------------------------------------------
def make_client(key: str, cfg) -> AsyncOpenAI:
    """One shared client (connection pool). Create it inside the event loop."""
    return AsyncOpenAI(api_key=key, base_url=BASE_URL, max_retries=0, timeout=cfg.call_timeout_s,
                       default_headers={"X-Title": "benchmarking_converter", "X-OpenRouter-Metadata": "enabled"})


class Flags:
    """Shared mutable call settings: json_schema_ok flips to False once the provider rejects response_format
    json_schema (then every later call uses json_object, as converter_api does)."""
    json_schema_ok = True


def response_format(group: str, flags: Flags) -> dict:
    if flags.json_schema_ok:
        return {"type": "json_schema", "json_schema": {"name": f"claims_{group}", "strict": False,
                                                        "schema": json_schema(group)}}
    return {"type": "json_object"}


def request_kwargs(messages: list[dict], group: str, cfg, flags: Flags) -> dict:
    """The converter_api/common/client.py request (temperature 0, usage included) with config.toml's model, provider
    pin, reasoning switch and seed (sent only when >= 0: not every endpoint supports it)."""
    provider: dict = {"allow_fallbacks": cfg.allow_fallbacks}
    if cfg.provider_only:
        provider["only"] = list(cfg.provider_only)
    if cfg.provider_ignore:
        provider["ignore"] = list(cfg.provider_ignore)
    kw = dict(model=cfg.model, messages=messages, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
              response_format=response_format(group, flags), timeout=cfg.call_timeout_s,
              extra_body={"reasoning": {"enabled": bool(cfg.reasoning_enabled)}, "provider": provider,
                          "usage": {"include": True}})
    if cfg.seed is not None and cfg.seed >= 0:
        kw["seed"] = cfg.seed
    return kw


def call_record(resp, finish_reason, t0: float) -> dict:
    """Call metadata from the response itself: tokens incl. cached / cache-write / reasoning, cost, provider."""
    d = resp.model_dump() if resp is not None else {}
    u = d.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    ctd = u.get("completion_tokens_details") or {}
    meta = d.get("openrouter_metadata") or {}
    chosen = [e["provider"] for e in (meta.get("endpoints") or {}).get("available", []) if e.get("selected")]
    return {"generation_id": d.get("id"),
            "provider": d.get("provider") or (chosen[0] if chosen else None),
            "router_attempt": meta.get("attempt"),
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": ptd.get("cached_tokens") or 0,
            "cache_write_tokens": ptd.get("cache_write_tokens") or 0,
            "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": ctd.get("reasoning_tokens") or 0,
            "cost_usd": u.get("cost"),
            "finish_reason": finish_reason,
            "total_s": round(time.perf_counter() - t0, 3)}


def estimate_cost(model: str, tin: int, tout: int) -> float | None:
    p = PRICE_PER_M.get(model)
    return (tin * p[0] + tout * p[1]) / 1e6 if p else None


async def complete(client: AsyncOpenAI, messages: list[dict], group: str, cfg, flags: Flags, attempt: int) -> tuple[str, dict]:
    """One converter call. Returns (text, call record). Raises the openai exceptions unchanged, or a CallProblem for a
    completed call whose content is unusable. A finish_reason 'length' is NOT an exception here: the caller treats a
    truncated reply like invalid JSON (one correction retry), as converter_api does."""
    kw = request_kwargs(messages, group, cfg, flags)
    started_at, t0 = time.time(), time.perf_counter()
    resp = await client.chat.completions.create(**kw)
    c = resp.choices[0] if resp.choices else None
    finish = c.finish_reason if c else None
    text = (c.message.content if c and c.message else None) or ""
    rec = call_record(resp, finish, t0)
    rec.update(attempt=attempt, model=cfg.model, started_at=started_at, cost_estimated=0,
               response_format=kw["response_format"]["type"])
    if rec.get("cost_usd") is None and rec.get("prompt_tokens"):
        rec["cost_usd"] = estimate_cost(cfg.model, rec["prompt_tokens"] or 0, rec["completion_tokens"] or 0)
        rec["cost_estimated"] = 1
    body_error = resp.model_dump().get("error")
    if isinstance(body_error, dict) and not text.strip():
        meta = body_error.get("metadata") if isinstance(body_error.get("metadata"), dict) else {}
        raise InlineError(rec, body_error.get("code"), meta.get("error_type"))
    if finish == "content_filter":
        raise ContentFilter(rec, "content_filter")
    if not text.strip():
        if finish == "length":
            raise LengthFinish(rec, f"length: no text, max_tokens {cfg.max_tokens} used up (completion "
                                    f"{rec.get('completion_tokens')}, reasoning {rec.get('reasoning_tokens')})")
        raise EmptyReply(rec, "empty_reply")
    return text, rec


# ---- adaptive concurrency -----------------------------------------------------------------------------------------------
class _Gate:
    """A resizable semaphore: at most `limit` holders; set_limit() takes effect as holders leave."""
    def __init__(self, limit: int):
        self.limit, self.active = limit, 0
        self.cond = asyncio.Condition()

    async def __aenter__(self):
        async with self.cond:
            await self.cond.wait_for(lambda: self.active < self.limit)
            self.active += 1

    async def __aexit__(self, *exc):
        async with self.cond:
            self.active -= 1
            self.cond.notify_all()

    def set_limit(self, n: int) -> None:
        self.limit = n
        asyncio.get_running_loop().create_task(self._notify())

    async def _notify(self):
        async with self.cond:
            self.cond.notify_all()


class AdaptiveLimits:
    """One limit on concurrent calls: starts at ramp_start, grows by ramp_step every ramp_every successes up to
    max_calls, and is halved (min 2) on a 429 / in-flight 402 with a hold before ramping again."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.max = cfg.max_calls
        self.gate = _Gate(max(1, min(cfg.ramp_start, cfg.max_calls)))
        self.successes = 0
        self.hold_until = 0.0
        self.throttles = 0

    def current(self) -> int:
        return self.gate.limit

    def active(self) -> int:
        return self.gate.active

    def on_success(self) -> None:
        self.successes += 1
        if self.successes % self.cfg.ramp_every == 0 and time.monotonic() >= self.hold_until:
            if self.gate.limit < self.max:
                self.gate.set_limit(min(self.max, self.gate.limit + self.cfg.ramp_step))
                log.info("ramp: concurrent calls now %d", self.gate.limit)

    def on_throttle(self) -> None:
        self.throttles += 1
        self.gate.set_limit(max(2, self.gate.limit // 2))
        self.hold_until = time.monotonic() + self.cfg.hold_s
        self.successes = 0
        log.warning("throttled: concurrent calls halved to %d, holding %.0f s", self.gate.limit, self.cfg.hold_s)


# ---- the only retry loop -------------------------------------------------------------------------------------------------
def error_record(attempt: int, started_at: float, t0: float, exc: BaseException, action: str, reason: str, model: str) -> dict:
    return {"attempt": attempt, "model": model, "started_at": started_at, "error_class": action, "error_type": reason,
            "http_code": getattr(exc, "status_code", None), "error_msg": str(exc)[:500],
            "total_s": round(time.perf_counter() - t0, 2)}


async def with_retries(grp: str, fn, clip_id: str, db, cfg, limits: AdaptiveLimits, flags: Flags):
    """Run fn(attempt=) until it succeeds. Every failed attempt writes a calls row.
    Raises StopRun (account problem), Skip (clip-level) or RetryableFailure (cap reached; the clip is marked)."""
    attempt = 0
    while True:
        attempt += 1
        started_at, t0 = time.time(), time.perf_counter()
        try:
            async with limits.gate:
                result, record = await fn(attempt=attempt)
            limits.on_success()
            return result, record
        except (StopRun, asyncio.CancelledError):
            raise
        except EmptyReply as e:
            db.save_failed_call(clip_id, grp, {**e.record, "error_class": "retry", "error_type": "empty_reply"})
            if attempt >= cfg.max_attempts:
                db.mark(clip_id, "failed_retryable", f"{grp}: empty replies")
                raise RetryableFailure("empty_reply")
            log.info("%s %s: empty reply, waiting %.0f s", clip_id, grp, cfg.empty_reply_wait_s)
            await asyncio.sleep(cfg.empty_reply_wait_s)
        except ContentFilter as e:
            db.save_failed_call(clip_id, grp, {**e.record, "error_class": "skip", "error_type": "content_filter"})
            raise Skip("content_filter")
        except LengthFinish as e:                                # no retry: same budget -> same result
            db.save_failed_call(clip_id, grp, {**e.record, "error_class": "retry", "error_type": "length",
                                               "error_msg": e.reason})
            db.mark(clip_id, "failed_retryable", f"{grp}: {e.reason}")
            raise RetryableFailure("length")
        except Exception as e:                                   # openai errors, InlineError, anything else
            if flags.json_schema_ok and schema_rejected(e):
                flags.json_schema_ok = False
                log.warning("provider rejected response_format json_schema (%s); every call now uses json_object",
                            str(e)[:160])
                attempt -= 1                                     # not counted: the request is changed, not repeated
                continue
            action, reason = classify(e)
            rec = e.record if isinstance(e, CallProblem) else {}
            db.save_failed_call(clip_id, grp, {**rec, **error_record(attempt, started_at, t0, e, action, reason, cfg.model)})
            if action == "stop":
                raise StopRun(reason, str(e)[:300])
            if action == "skip":
                log.info("%s %s: skip (%s): %s", clip_id, grp, reason, str(e)[:200])
                raise Skip(f"{grp}: {reason}")
            if reason in ("rate", "in_flight"):
                limits.on_throttle()
            if attempt >= cfg.max_attempts:
                db.mark(clip_id, "failed_retryable", f"{grp}: {reason}: {str(e)[:200]}")
                raise RetryableFailure(reason)
            wait = retry_after(e) or (min(60.0, 2.0 ** attempt) + random.random())
            log.info("%s %s attempt %d failed (%s: %s); retry in %.1f s", clip_id, grp, attempt, reason,
                     str(e)[:160], wait)
            await asyncio.sleep(wait)


__all__ = ["API_SCHEMA_VERSION", "GROUPS", "AdaptiveLimits", "Flags", "Prompts", "RetryableFailure", "Skip",
           "StopRun", "STOP_HINTS", "balance_remaining", "complete", "credits_snapshot", "get_api_key", "make_client",
           "with_retries"]
