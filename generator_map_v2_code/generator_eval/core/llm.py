"""The LLM layer (SPEC 13). Every OpenRouter call goes through here, via describe_clip.call / describe_clip.convert:
a local cache (a hit sends nothing), a budget checked before every call, and a raw log without audio.
Thread-safe: judge calls run in LLM_WORKERS threads, each with its own OpenRouter session and cache connection."""
import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from core import local_llm, settings
from core.data import truncate_words
from vendors import describe_clip


def is_local() -> bool:
    return settings.LLM_BACKEND == "local"


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """The spending limit of one run (None = no limit) and the run's LLM usage counts. Once the limit is reached or
    the OpenRouter account is out of credits, `exhausted` holds the reason and every further call is refused
    (cache hits still work)."""

    def __init__(self, limit_usd: float | None):
        self.limit = None if is_local() else limit_usd      # a local model costs nothing: no spending limit
        self.exhausted: str | None = None
        self.spent = 0.0
        self.reserved = 0.0                       # estimated cost of the calls in flight
        self.max_cost: dict[str, float] = {}
        self.usage = {"calls": 0, "cache_hits": 0, "failures": 0, "tokens_in": 0, "tokens_out": 0}
        self.lock = threading.Condition()

    def reserve(self, kind: str) -> float:
        """Reserve one call's estimated cost, counting the calls in flight so parallel calls cannot overshoot.
        If only the calls in flight stand in the way, wait for them (they may cost less than estimated);
        if the call would pass the limit even alone, the LLM is switched off (BudgetExceeded)."""
        with self.lock:
            while True:
                est = self.max_cost.get(kind, settings.LLM_COST_GUESS_USD[kind])
                if self.exhausted is None and self.limit is not None and self.spent + est > self.limit:
                    self.exhausted = (f"budget: ${self.spent:.4f} spent of ${self.limit:.2f}, "
                                      f"a {kind} call costs ~${est:.4f}")
                if self.exhausted:
                    raise BudgetExceeded(self.exhausted)
                if self.limit is None or self.spent + self.reserved + est <= self.limit:
                    self.reserved += est
                    return est
                self.lock.wait()

    def settle(self, kind: str, reserved: float, cost: float, tokens_in: int, tokens_out: int) -> None:
        """Replace a reservation by the call's real cost."""
        with self.lock:
            self.reserved -= reserved
            self.spent += cost
            self.max_cost[kind] = max(self.max_cost.get(kind, 0.0), cost)
            self.usage["calls"] += 1
            self.usage["tokens_in"] += tokens_in
            self.usage["tokens_out"] += tokens_out
            self.lock.notify_all()

    def release(self, reserved: float) -> None:
        with self.lock:
            self.reserved -= reserved
            self.lock.notify_all()

    def count(self, name: str) -> None:
        with self.lock:
            self.usage[name] += 1

    def out_of_credits(self, msg: str) -> "BudgetExceeded":
        with self.lock:
            self.exhausted = f"OpenRouter account out of credits: {msg[:120]}"
            self.lock.notify_all()
            return BudgetExceeded(self.exhausted)

    def report(self) -> dict:
        return {**self.usage, "spent_usd": round(self.spent, 6), "limit_usd": self.limit}


class LocalCache:
    """Parsed replies of successful calls, by cache key (SQLite, WAL; one connection per thread)."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path or settings.CACHE_DIR / "llm_cache.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.local = threading.local()
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, kind TEXT, model TEXT,"
                         " response_json TEXT, cost_usd REAL, tokens_in INTEGER, tokens_out INTEGER, created REAL)")

    @property
    def con(self) -> sqlite3.Connection:
        if getattr(self.local, "con", None) is None:
            self.local.con = sqlite3.connect(self.path, timeout=60)
        return self.local.con

    def get(self, key: str) -> dict | None:
        row = self.con.execute("SELECT response_json FROM calls WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, kind: str, model: str, response: dict, cost: float, tokens_in: int, tokens_out: int):
        self.con.execute("INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (key, kind, model, json.dumps(response, ensure_ascii=False), cost, tokens_in, tokens_out,
                          time.time()))
        self.con.commit()


def cache_key(model: str, prompt_version: str, audio_sha: str | None, payload) -> str:
    return hashlib.sha256(json.dumps([model, prompt_version, audio_sha or "", payload], sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def model_of(kind: str) -> str:
    """The model behind a call kind (part of every cache key, and written to the run manifest)."""
    if is_local():
        return settings.LOCAL_LLM_ID + (f"@{settings.LOCAL_LLM_REVISION}" if settings.LOCAL_LLM_REVISION else "")
    return describe_clip.REQUEST.get(kind, describe_clip.REQUEST["describe"])["model"]


_THREAD = threading.local()
_LOG_LOCK = threading.Lock()


def session() -> describe_clip.Session:
    """One OpenRouter client per thread (describe_clip's Session runs at most 2 calls at a time); the key comes from
    OPENROUTER_API_KEY or ENV_FILE."""
    if getattr(_THREAD, "session", None) is None and is_local():
        _THREAD.session = local_llm.LocalSession()
    if getattr(_THREAD, "session", None) is None:
        describe_clip.load_dotenv(str(settings.ENV_FILE))
        _THREAD.session = describe_clip.make_client(describe_clip.get_api_key(None))
    return _THREAD.session


def _call(*args, **kwargs):
    """One model call through the active backend."""
    return (local_llm.call if is_local() else describe_clip.call)(*args, **kwargs)


@contextmanager
def _backend():
    """describe_clip.convert calls describe_clip.call internally (the vendored file is pinned, so it is not edited).
    With the local backend, route that call to the local model for the duration of the convert."""
    if not is_local():
        yield
        return
    original, describe_clip.call = describe_clip.call, local_llm.call
    try:
        yield
    finally:
        describe_clip.call = original


def _append(raw_log: Path, record: dict) -> None:
    line = json.dumps({"time": round(time.time(), 3), **record}, ensure_ascii=False) + "\n"
    with _LOG_LOCK, open(raw_log, "a", encoding="utf-8") as f:
        f.write(line)


def _tokens(s: describe_clip.Session, n_before: int) -> tuple[int, int]:
    rec = s.log[-1] if len(s.log) > n_before else {}
    return rec.get("tokens_in") or 0, rec.get("tokens_out") or 0


def cached_call(kind: str, system: str, user: str, audio_b64: str | None, key: str,
                cache: LocalCache, budget: Budget, raw_log: Path) -> dict | None:
    """The parsed JSON reply, from the cache or from one describe_clip.call; None if the call failed after
    describe_clip's own retry (not cached, so a later run tries again). BudgetExceeded when the budget is used up
    or the account is out of credits; key and model errors raise."""
    hit = cache.get(key)
    if hit is not None:
        budget.count("cache_hits")
        return hit
    reserved = budget.reserve(kind)
    s, model = session(), model_of(kind)
    n_before = len(s.log)
    try:
        reply, cost = _call(s, system, user, audio_b64, json_out=True, kind=kind)
    except RuntimeError as e:
        budget.release(reserved)
        if "out of credits" in str(e):
            raise budget.out_of_credits(str(e)) from None
        if not str(e).startswith(f"{kind}: "):           # describe_clip's other fatal errors (key, model)
            raise
        budget.count("failures")
        _append(raw_log, {"kind": kind, "key": key, "model": model, "error": str(e)[:300]})
        return None
    tin, tout = _tokens(s, n_before)
    budget.settle(kind, reserved, cost, tin, tout)
    if not isinstance(reply, dict):
        budget.count("failures")
        _append(raw_log, {"kind": kind, "key": key, "model": model, "cost_usd": cost, "error": "reply is not a JSON object"})
        return None
    cache.put(key, kind, model, reply, cost, tin, tout)
    _append(raw_log, {"kind": kind, "key": key, "model": model, "cost_usd": cost, "tokens_in": tin,
                      "tokens_out": tout, "reply": reply})
    return reply


def convert_once(item: dict, budget: Budget, raw_log: Path) -> tuple[dict, list[str]]:
    """describe_clip.convert on the item's description (cut at 300 words): (claims dict, problems)."""
    reserved = budget.reserve("convert")
    s = session()
    n_before = len(s.log)
    gender = (item.get("gender") or "").lower() or None
    with _backend():
        claims, problems, cost = describe_clip.convert(s, truncate_words(item["description"]), item["language"],
                                                       item.get("transcript_raw") or item.get("text") or "", gender)
    budget.settle("convert", reserved, cost, *_tokens(s, n_before))
    if not is_local() and any("out of credits" in p for p in problems):
        raise budget.out_of_credits(next(p for p in problems if "out of credits" in p))
    if any(p.startswith("conversion failed") for p in problems):
        budget.count("failures")
    _append(raw_log, {"kind": "convert", "item": item.get("clip_id") or item.get("item_id"), "model": model_of("convert"),
                      "cost_usd": cost, "claims": claims, "problems": problems})
    return claims, problems
