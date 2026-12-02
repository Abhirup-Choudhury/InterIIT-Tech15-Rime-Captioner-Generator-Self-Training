"""Async client for the frozen examiner served by vLLM (OpenAI-compatible API).

    ex = Examiner(base_url="http://127.0.0.1:8001/v1", model="examiner")
    letters = await ex.esr(caption, questions)            # {qid: "A".."E"}
    spans = await ex.ectr(caption, anchors)               # {aid: {"start": s, "end": e} | None}
    letters, spans = await ex.score(caption, questions, anchors)   # both; one call with layout="merged"

`layout` picks the prompt order (see prompts.py; "caption_first" is the one that calibrates well). score() sends the
ESR and ECTR calls together. `sequential=True` sends ECTR after ESR so it could reuse the cached [system + caption]
prefix, but under load the server recycles the freed cache blocks before the second call arrives (6% of prompt
tokens cached, 4.1 vs 4.9 captions/s on one RTX 6000 Ada), so it is off.

Greedy decoding, JSON-schema structured output, bounded concurrency, retries, and an in-memory cache keyed by
(task, caption hash, item ids) so identical rollouts are scored once.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field

from . import prompts as P


@dataclass
class ExaminerStats:
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0                 # summed request latency (not wall time under concurrency)
    latencies: list = field(default_factory=list)

    def as_dict(self) -> dict:
        lat = sorted(self.latencies)
        pct = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 4) if lat else None  # noqa: E731
        return {"calls": self.calls, "cache_hits": self.cache_hits, "failures": self.failures,
                "prompt_tokens": self.prompt_tokens, "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.completion_tokens, "latency_p50_s": pct(0.5), "latency_p95_s": pct(0.95)}


class Examiner:
    def __init__(self, base_url: str = "http://127.0.0.1:8001/v1", model: str = "examiner", api_key: str = "EMPTY",
                 max_concurrency: int = 64, max_retries: int = 3, timeout_s: float = 300.0, use_cache: bool = True,
                 layout: str = "caption_first", sequential: bool = False, style: str = "plain",
                 chat_template_kwargs: dict | None = None, system_suffix: str = ""):
        """style: "plain" (letters / intervals only), "evidence" (quote from the caption first; for smaller
        examiners) or "hybrid" (plain ESR, evidence ECTR). chat_template_kwargs: e.g. {"enable_thinking": False} for hybrid-thinking models (Qwen3-14B).
        system_suffix: appended to the system prompt (e.g. "\n/no_think" for Nemotron Nano)."""
        assert layout in P.LAYOUTS, layout
        assert style in P.STYLES, style
        self.layout, self.sequential, self.style = layout, sequential, style
        self.chat_template_kwargs, self.system_suffix = chat_template_kwargs, system_suffix
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
        self.model, self.max_retries, self.use_cache = model, max_retries, use_cache
        self.max_concurrency = max_concurrency
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop = None
        self._cache: dict[str, dict] = {}
        self.stats = ExaminerStats()

    # the semaphore must belong to the running loop (asyncio.run creates a new loop per call)
    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self.max_concurrency), loop
        return self._sem

    @staticmethod
    def _key(task: str, caption: str, ids: list[str], salt: str = "") -> str:
        h = hashlib.sha256()
        h.update(task.encode()); h.update(b"\0"); h.update(caption.encode("utf-8")); h.update(b"\0")
        h.update(",".join(ids).encode()); h.update(b"\0"); h.update(salt.encode("utf-8"))
        return h.hexdigest()

    async def _json_call(self, messages: list[dict], schema: dict, name: str, max_tokens: int) -> dict | None:
        last = None
        if self.system_suffix:
            messages = [dict(messages[0], content=messages[0]["content"] + self.system_suffix)] + messages[1:]
        extra = {"chat_template_kwargs": self.chat_template_kwargs} if self.chat_template_kwargs else None
        for attempt in range(self.max_retries):
            try:
                async with self._semaphore():
                    t0 = time.perf_counter()
                    r = await self.client.chat.completions.create(
                        model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens,
                        response_format={"type": "json_schema",
                                         "json_schema": {"name": name, "schema": schema, "strict": True}},
                        extra_body=extra)
                    dt = time.perf_counter() - t0
                self.stats.calls += 1
                self.stats.seconds += dt
                self.stats.latencies.append(dt)
                if r.usage is not None:
                    self.stats.prompt_tokens += r.usage.prompt_tokens or 0
                    self.stats.completion_tokens += r.usage.completion_tokens or 0
                    details = getattr(r.usage, "prompt_tokens_details", None)
                    if details is not None:
                        self.stats.cached_prompt_tokens += getattr(details, "cached_tokens", 0) or 0
                out = json.loads(r.choices[0].message.content)
                if isinstance(out, dict):
                    return out
                last = ValueError("examiner returned non-object JSON")
            except Exception as e:  # noqa: BLE001  (network errors, truncated JSON, server restarts)
                last = e
                await asyncio.sleep(min(2.0 ** attempt, 8.0))
        self.stats.failures += 1
        self.last_error = repr(last)
        return None

    async def esr(self, caption: str, questions: list[dict], per_question: bool = False) -> dict:
        """qid -> letter. Missing keys mean the call failed; the reward treats them as abstentions."""
        if not questions:
            return {}
        ids = [q["qid"] for q in questions]
        salt = json.dumps([[q["passage"], q["options"]] for q in questions], ensure_ascii=False, sort_keys=True)
        key = self._key(("esr1:" if per_question else "esr:") + self.layout + ":" + self.style, caption, ids, salt)
        if self.use_cache and key in self._cache:
            self.stats.cache_hits += 1
            return self._cache[key]
        if per_question:
            outs = await asyncio.gather(*(self._json_call(P.esr_single_messages(caption, q, self._split_layout), P.ESR_SINGLE_SCHEMA,
                                                          "esr_answer", 16) for q in questions))
            result = {q["qid"]: o["answer"] for q, o in zip(questions, outs) if o and "answer" in o}
        else:
            ev = self.style == "evidence"
            st = "evidence" if ev else "plain"
            out = await self._json_call(P.esr_batch_messages(caption, questions, self._split_layout, st),
                                        P.esr_batch_schema(questions, st),
                                        "esr_answers", 16 + (128 if ev else 12) * len(questions))
            result = out or {}
            if ev:
                self.last_quotes = result
                result = {k: v.get("answer") for k, v in result.items() if isinstance(v, dict) and v.get("answer")}
        if self.use_cache and result:
            self._cache[key] = result
        return result

    async def ectr(self, caption: str, anchors: list[dict]) -> dict:
        """aid -> {"start": s, "end": e} | None."""
        if not anchors:
            return {}
        ids = [a["aid"] for a in anchors]
        salt = json.dumps([a["event"] for a in anchors], ensure_ascii=False)
        key = self._key("ectr:" + self.layout + ":" + self.style, caption, ids, salt)
        if self.use_cache and key in self._cache:
            self.stats.cache_hits += 1
            return self._cache[key]
        ev = self.style in ("evidence", "hybrid")
        st = "evidence" if ev else "plain"
        out = await self._json_call(P.ectr_messages(caption, anchors, self._split_layout, st),
                                    P.ectr_schema(anchors, st), "event_times",
                                    24 + (150 if ev else 32) * len(anchors))
        result = out or {}
        if ev:
            result = {k: v.get("time") for k, v in result.items() if isinstance(v, dict)}
        if self.use_cache and result:
            self._cache[key] = result
        return result

    @property
    def _split_layout(self) -> str:
        """Layout for separate ESR / ECTR calls ("merged" only applies to score(); its single calls are tasks_first)."""
        return "tasks_first" if self.layout == "merged" else self.layout

    async def score(self, caption: str, questions: list[dict], anchors: list[dict],
                    per_question: bool = False) -> tuple[dict, dict]:
        """(letters, spans) for one caption. One call with layout "merged"; otherwise ESR then ECTR (`sequential`,
        the second call reuses the cached caption prefix) or both at once."""
        if self.layout != "merged" or per_question or not questions or not anchors:
            if self.sequential and self.layout == "caption_first":
                letters = await self.esr(caption, questions, per_question=per_question)
                return letters, await self.ectr(caption, anchors)
            letters, spans = await asyncio.gather(self.esr(caption, questions, per_question=per_question),
                                                  self.ectr(caption, anchors))
            return letters, spans
        salt = json.dumps([[[q["passage"], q["options"]] for q in questions], [a["event"] for a in anchors]],
                          ensure_ascii=False, sort_keys=True)
        key = self._key("merged", caption, [q["qid"] for q in questions] + [a["aid"] for a in anchors], salt)
        if self.use_cache and key in self._cache:
            self.stats.cache_hits += 1
            return self._cache[key]["answers"], self._cache[key]["times"]
        out = await self._json_call(P.merged_messages(caption, questions, anchors), P.merged_schema(questions, anchors),
                                    "answers_and_times", 40 + 12 * len(questions) + 32 * len(anchors))
        if not out or not isinstance(out.get("answers"), dict) or not isinstance(out.get("times"), dict):
            return {}, {}
        if self.use_cache:
            self._cache[key] = out
        return out["answers"], out["times"]

    async def close(self) -> None:
        await self.client.close()
