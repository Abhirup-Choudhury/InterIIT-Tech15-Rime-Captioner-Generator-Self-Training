"""Orchestration: seeding, startup checks, cache warm-up, producer + asyncio workers, progress, signals, circuit
breaker and exit codes. Owns no prompts, schema or post-processing (../converter) and no SQL (state.py).
updated_dataset/pipeline/runner.py with its input / output changed (prediction file in, claims JSONL out), the
converter fingerprint checked before any call (converter.FROZEN), and --accept-stale removed.

Exit codes: 0 finished, 1 interrupted (Ctrl-C), 2 circuit breaker, 3 stop-class error (auth, credits, budget, no
provider, max-cost, DB), 4 stale prompt version (re-run with --redo-stale or --accept-stale)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import sqlite3
import sys
import time
from collections import Counter, deque

from converter import FROZEN
from converter.calib.evaluate import EVAL_VERSION, eval_clip
from converter.parse import parse as _cparse
from converter.postprocess import POSTPROCESS_VERSION, postprocess
from converter.schema import API_SCHEMA_VERSION, GROUPS, SCHEMA_VERSION

from .client import (STOP_HINTS, AdaptiveLimits, Flags, Prompts, RetryableFailure, Skip, StopRun, balance_remaining,
                     complete, credits_snapshot, get_api_key, make_client, with_retries)
from .config import Config, public_dict
from .state import METRIC_KEYS, Db

log = logging.getLogger("run_convert")

EXIT_OK, EXIT_INTERRUPTED, EXIT_CIRCUIT, EXIT_STOP, EXIT_STALE = 0, 1, 2, 3, 4
_TimeoutError = getattr(asyncio, "TimeoutError", TimeoutError)
DEFAULT_COST_PER_CLIP = 0.00047          # measured on the 22k dataset run: used for the projection before any history


# ---- helpers ----------------------------------------------------------------------------------------------------------
def hms(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(seconds)
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def setup_logging(cfg: Config, start_ts: str, to_file: bool = True) -> str | None:
    root = logging.getLogger("run_convert")
    root.setLevel(logging.DEBUG if cfg.verbose else logging.INFO)
    root.handlers.clear()
    root.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    path = None
    if to_file:
        os.makedirs(cfg.logs_dir, exist_ok=True)
        path = os.path.join(cfg.logs_dir, f"run_{start_ts}.log")
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.WARNING)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    for noisy in ("openai", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return path


class Breaker:
    """Sliding window of the last N clip outcomes. Opens when many identical non-retryable skips or many retry
    failures pile up: that is a bug or an account problem, not bad data."""
    def __init__(self, cfg: Config):
        self.outcomes: deque = deque(maxlen=cfg.breaker_window)
        self.skip_n, self.retry_n = cfg.breaker_skip_n, cfg.breaker_retry_n

    def record(self, outcome: tuple[str, str | None]) -> str | None:
        self.outcomes.append(outcome)
        skips = Counter(o[1] for o in self.outcomes if o[0] == "skip")
        for reason, n in skips.items():
            if n >= self.skip_n:
                return f"{n} of the last {len(self.outcomes)} clips skipped with '{reason}'"
        n = sum(1 for o in self.outcomes if o[0] == "retry_failed")
        if n >= self.retry_n:
            return f"{n} of the last {len(self.outcomes)} clips failed after all retries"
        return None


class Ctx:
    """Everything the workers share. Mutated only from the event-loop thread."""
    def __init__(self, cfg: Config, db: Db, client, limits: AdaptiveLimits, prompts: Prompts, key: str, scope_total: int):
        self.cfg, self.db, self.client, self.limits, self.prompts, self.key = cfg, db, client, limits, prompts, key
        self.flags = Flags()
        self.scope_total = scope_total
        self.stop = asyncio.Event()
        self.done = asyncio.Event()
        self.breaker = Breaker(cfg)
        self.exit_code = EXIT_OK
        self.stop_reason: str | None = None
        self.run_started = time.time()
        self.spent_before = db.cost_total()
        self.spent_run = 0.0
        self.finished = 0
        self.next_key_check = cfg.key_check_every

    @property
    def spent(self) -> float:
        return self.spent_before + self.spent_run

    def add_cost(self, rec: dict) -> None:
        self.spent_run += float(rec.get("cost_usd") or 0.0)

    def request_stop(self, code: int, reason: str) -> None:
        if code > self.exit_code or self.stop_reason is None:
            self.exit_code = max(self.exit_code, code)
            self.stop_reason = reason
        self.stop.set()

    def on_stop_run(self, e: StopRun) -> None:
        log.error("STOP: %s", e)
        try:
            self.db.log("stop_run", {"reason": e.reason, "detail": e.detail})
        except sqlite3.Error:
            pass
        self.request_stop(EXIT_STOP, f"{e.reason}: {e.detail}" if e.detail else e.reason)

    def abort(self) -> None:
        for t in asyncio.all_tasks():
            if t is not asyncio.current_task():
                t.cancel()

    async def after_clip(self, outcome: tuple[str, str | None]) -> None:
        self.finished += 1
        why = self.breaker.record(outcome)
        if why:
            log.error("circuit breaker open: %s", why)
            self.db.log("circuit_open", {"reason": why, "outcomes": list(self.breaker.outcomes)})
            self.request_stop(EXIT_CIRCUIT, f"circuit breaker: {why}")
        if self.cfg.max_cost_usd is not None and self.spent >= self.cfg.max_cost_usd:
            self.on_stop_run(StopRun("max_cost", f"${self.spent:.4f} spent on this DB >= --max-cost {self.cfg.max_cost_usd}"))
        if self.finished >= self.next_key_check:
            self.next_key_check += self.cfg.key_check_every
            asyncio.get_running_loop().create_task(key_check(self, f"after {self.finished} clips"))


async def key_check(ctx: Ctx, label: str) -> dict:
    snap = await asyncio.to_thread(credits_snapshot, ctx.key)
    ctx.db.log("key_check", {"label": label, **snap})
    log.info("key check (%s): usage $%s, limit remaining $%s, account credits $%s used $%s", label,
             snap.get("key_usage_usd"), snap.get("key_limit_remaining_usd"),
             snap.get("account_total_credits_usd"), snap.get("account_total_usage_usd"))
    return snap


# ---- the converter: one group call, one clip -------------------------------------------------------------------------------
def parse(text: str, group: str):
    """converter.parse.parse: extract + validate, with two normalisations for DeepSeek V4 Flash (both
    identical for Qwen, checked on the 1,000 pilot replies): null-valued keys dropped ("number": null on onset), and a
    reply missing only its final "}" closed. Returns (claims, invalid, error)."""
    return _cparse(text, group)


def finalize(cid: str, description: str, groups: dict[str, dict]) -> tuple[dict, int, int, list, dict | None]:
    """Merge the 5 group results in GROUPS order, post-process (pp-3), score the clip against its own description.
    Returns (claims object, n raw claims, n invalid, post-processor log, metrics)."""
    raw = [dict(c, _group=g) for g in GROUPS for c in groups[g]["claims"]]
    n_invalid = sum(len(groups[g]["invalid"]) for g in GROUPS)
    kept, pp_log = postprocess(raw, description)
    clean = [{k: v for k, v in c.items() if k != "_group"} for c in kept]
    obj = {"schema_version": SCHEMA_VERSION, "clip_id": cid, "claims": clean}
    metrics = None
    try:
        issues: list = []
        m = eval_clip(description, clean, issues, "bench", cid)
        metrics = {k: round(m[k], 4) if isinstance(m[k], float) else m[k] for k in METRIC_KEYS if k in m}
        metrics["issues"] = dict(Counter(i[2] for i in issues))
        metrics["evaluator"] = EVAL_VERSION
    except Exception as e:                                       # noqa: BLE001  (a scorer bug never blocks saving)
        log.warning("%s: eval_clip failed: %s: %s", cid, type(e).__name__, str(e)[:160])
    return obj, len(raw), n_invalid, pp_log, metrics


async def convert_group(ctx: Ctx, cid: str, grp: str, description: str) -> None:
    """One (clip, group) call: request, parse + validate, one correction retry on invalid JSON / truncation (as
    converter_api.common.runner.convert_one), then the group result is saved. Raises StopRun / Skip / RetryableFailure."""
    cfg, db = ctx.cfg, ctx.db
    msgs = ctx.prompts.messages(grp, description, cfg.cache_control)
    t0 = time.perf_counter()

    async def fn(attempt):
        return await complete(ctx.client, msgs, grp, cfg, ctx.flags, attempt)

    text, rec = await with_retries(grp, fn, cid, db, cfg, ctx.limits, ctx.flags)
    ctx.add_cost(rec)
    claims, bad, err = parse(text, grp)
    if rec.get("finish_reason") == "length":
        err = err or "truncated (max_tokens)"
    retried = False
    if err:
        db.save_failed_call(cid, grp, {**rec, "error_class": "retry", "error_msg": err,
                                       "error_type": "length" if rec.get("finish_reason") == "length" else "bad_output"})
        m2 = Prompts.correction(msgs, text, err)

        async def fn2(attempt):
            return await complete(ctx.client, m2, grp, cfg, ctx.flags, attempt)

        log.info("%s %s: %s; one correction retry", cid, grp, err)
        text, rec = await with_retries(grp, fn2, cid, db, cfg, ctx.limits, ctx.flags)
        ctx.add_cost(rec)
        claims, bad, err = parse(text, grp)
        if rec.get("finish_reason") == "length":
            err = err or "truncated (max_tokens)"
        retried = True
        if err:
            db.save_failed_call(cid, grp, {**rec, "error_class": "retry", "error_msg": err,
                                           "error_type": "length" if rec.get("finish_reason") == "length" else "bad_output"})
            db.mark(cid, "failed_retryable", f"{grp}: {err}")
            raise RetryableFailure(f"{grp}: bad_output")
    n = db.save_group(cid, grp, claims, bad, text if cfg.keep_raw else None, retried, round(time.perf_counter() - t0, 2), rec)
    log.info("%s %s: %d claims (%d rejected)%s, %s/%s tokens cached, $%.6f, %.1f s, %d/5 groups", cid, grp, len(claims),
             len(bad), ", retried" if retried else "", rec.get("cached_tokens"), rec.get("prompt_tokens"),
             rec.get("cost_usd") or 0.0, rec.get("total_s") or 0.0, n)


async def process_clip(row, ctx: Ctx) -> tuple[str, str | None]:
    """Missing groups (all at once) -> merge + post-process -> done. Returns the outcome for the breaker:
    ('ok', None), ('skip', reason) or ('retry_failed', reason). Raises only StopRun."""
    db, cid, desc = ctx.db, row["clip_id"], row["description"]
    if not desc:
        db.mark(cid, "skipped", "no description")
        return "skip", "no description"
    done = db.groups_done(cid)
    todo = [g for g in GROUPS if g not in done]
    try:
        if todo:
            results = await asyncio.gather(*(convert_group(ctx, cid, g, desc) for g in todo), return_exceptions=True)
            errs = [r for r in results if isinstance(r, BaseException)]
            for e in errs:
                if isinstance(e, (StopRun, asyncio.CancelledError)):
                    raise e
            skips = [e for e in errs if isinstance(e, Skip)]
            if skips:
                raise skips[0]
            fails = [e for e in errs if isinstance(e, RetryableFailure)]
            if fails:
                raise fails[0]
            others = [e for e in errs if not isinstance(e, (Skip, RetryableFailure))]
            if others:
                raise others[0]
            done = db.groups_done(cid)
        missing = [g for g in GROUPS if g not in done]
        if missing:                                              # should not happen: every path above saved or raised
            db.mark(cid, "failed_retryable", f"groups missing after conversion: {missing}")
            return "retry_failed", "groups_missing"
        obj, n_raw, n_invalid, pp_log, metrics = finalize(cid, desc, done)
        db.finish_clip(cid, obj, n_raw, n_invalid, pp_log, metrics, POSTPROCESS_VERSION)
        log.info("%s done: %d claims kept of %d (%d rejected, %d post-processor changes)%s", cid, len(obj["claims"]),
                 n_raw, n_invalid, len(pp_log),
                 f", coverage {metrics['coverage']:.2f} grounded {metrics['grounded']:.2f}" if metrics else "")
        return "ok", None
    except Skip as e:
        db.mark(cid, "skipped", e.reason)
        log.info("%s skipped: %s", cid, e.reason)
        return "skip", e.reason.split(":")[-1].strip()
    except RetryableFailure as e:
        log.warning("%s failed_retryable: %s", cid, e.reason)
        return "retry_failed", e.reason.split(":")[-1].strip()


async def run_one(row, ctx: Ctx) -> tuple[str, str | None]:
    """process_clip with the per-clip backstop timeout and the last line of defence. Raises only StopRun."""
    cfg, cid = ctx.cfg, row["clip_id"]
    try:
        return await asyncio.wait_for(process_clip(row, ctx), cfg.clip_timeout_s)
    except (StopRun, asyncio.CancelledError):
        raise
    except _TimeoutError:
        ctx.db.mark(cid, "failed_retryable", f"clip_timeout {cfg.clip_timeout_s:.0f} s")
        log.warning("%s: clip timeout after %.0f s", cid, cfg.clip_timeout_s)
        return "retry_failed", "clip_timeout"
    except sqlite3.Error as e:                                       # cannot save results: paying is pointless
        raise StopRun("db", f"{type(e).__name__}: {e}") from e
    except Exception as e:
        log.exception("%s: unexpected error", cid)
        try:
            ctx.db.mark(cid, "skipped", f"unexpected {type(e).__name__}: {str(e)[:200]}")
        except sqlite3.Error as e2:
            raise StopRun("db", f"{type(e2).__name__}: {e2}") from e2
        return "skip", f"unexpected {type(e).__name__}"


# ---- the pool --------------------------------------------------------------------------------------------------------------
async def producer(ctx: Ctx, pending: list[str], queue: asyncio.Queue) -> None:
    try:
        for i in range(0, len(pending), 100):
            if ctx.stop.is_set():
                break
            for row in ctx.db.rows(pending[i:i + 100]):               # DB reads stay on the loop thread
                if ctx.stop.is_set():
                    break
                await queue.put(row)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log.exception("producer failed")
        ctx.request_stop(EXIT_STOP, f"producer: {type(e).__name__}: {e}")
    finally:
        for _ in range(ctx.cfg.workers):
            await queue.put(None)


async def worker(ctx: Ctx, queue: asyncio.Queue) -> None:
    while True:
        row = await queue.get()
        try:
            if row is None:
                return
            if ctx.stop.is_set():
                continue                                             # drain; the clip stays ready
            try:
                outcome = await run_one(row, ctx)
            except StopRun as e:
                ctx.on_stop_run(e)
                continue
            await ctx.after_clip(outcome)
        finally:
            queue.task_done()


def format_progress(s: dict, limits: AdaptiveLimits | None = None, scope_total: int | None = None) -> str:
    c = s["counts"]
    total = c["total"] or 1
    parts = []
    if "elapsed_s" in s:
        parts.append(f"[{hms(s['elapsed_s'])}]")
    parts += [f"done {c['done']:,}/{c['total']:,} ({100 * c['done'] / total:.1f}%)", f"skipped {c['skipped']:,}",
              f"failed {c['failed_retryable']:,}"]
    if "elapsed_s" in s:
        parts.append(f"run {s['finished_this_run']}/{scope_total if scope_total is not None else '?'} "
                     f"{s['clips_per_s'] * 60:.1f} clips/min ETA {hms(s.get('eta_s'))}")
    cost = f"${s['cost_usd']:.4f} spent"
    if s.get("cost_per_done"):
        cost += f", ${s['cost_per_done']:.5f}/clip"
    parts.append(cost)
    r = (s.get("cache") or {}).get("hit_rate")
    parts.append(f"cache {100 * r:.0f}%" if r is not None else "cache -")
    if limits is not None:
        parts.append(f"conc {limits.active()}/{limits.current()}")
    parts.append(f"429s last 5m: {s['throttles_5m']}")
    return " | ".join(parts)


def print_progress(line: str) -> None:
    if sys.stderr.isatty():
        sys.stderr.write("\r" + line[:220].ljust(220) + "\r")
    else:
        sys.stderr.write(line + "\n")
    sys.stderr.flush()


def write_summary(ctx: Ctx, label: str) -> dict:
    summ = ctx.db.summary()
    summ.update(label=label, concurrency=ctx.limits.current(), throttles=ctx.limits.throttles,
                run_elapsed_s=time.time() - ctx.run_started, finished_this_run=ctx.finished,
                spent_this_run_usd=ctx.spent_run)
    ctx.db.log("summary", summ)
    log.info("summary: %s", json.dumps(summ, default=str))
    return summ


async def progress_task(ctx: Ctx) -> None:
    last_summary = time.time()
    while not ctx.done.is_set():
        try:
            await asyncio.wait_for(ctx.done.wait(), ctx.cfg.progress_line_s)
            break
        except _TimeoutError:
            pass
        line = format_progress(ctx.db.stats(ctx.run_started, ctx.scope_total), ctx.limits, ctx.scope_total)
        print_progress(line)
        log.info("progress: %s", line)
        if time.time() - last_summary >= ctx.cfg.summary_s:
            write_summary(ctx, "periodic")
            last_summary = time.time()


def install_signals(ctx: Ctx, loop: asyncio.AbstractEventLoop) -> None:
    def handler(*_):
        if not ctx.stop.is_set():
            sys.stderr.write("\nstop requested: finishing the calls in flight, then exiting (Ctrl-C again aborts)\n")
            loop.call_soon_threadsafe(ctx.request_stop, EXIT_INTERRUPTED, "interrupted")
        else:
            sys.stderr.write("\naborting: cancelling the calls in flight\n")
            loop.call_soon_threadsafe(ctx.abort)

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            if os.name == "nt":                                     # add_signal_handler is not available on Windows
                signal.signal(sig, handler)
            else:
                loop.add_signal_handler(sig, handler)
        except (NotImplementedError, ValueError, OSError, RuntimeError):
            pass


async def run_api_phase(ctx: Ctx, pending: list[str]) -> None:
    cfg = ctx.cfg
    queue: asyncio.Queue = asyncio.Queue(maxsize=cfg.workers * 2)
    rest = pending
    if pending:                                                      # cache warm-up: one clip alone (5 calls, one per group)
        warm, rest = pending[0], pending[1:]
        row = ctx.db.rows([warm])[0]
        log.info("warm-up: %s alone, so the provider writes the 5 system-prompt caches once", warm)
        try:
            outcome = await run_one(row, ctx)
        except StopRun as e:
            ctx.on_stop_run(e)
            return
        await ctx.after_clip(outcome)
        ctx.db.log("warmup", {"clip_id": warm, "outcome": list(outcome), "cache": ctx.db.cache_rate()})
        if ctx.stop.is_set():
            return
    progress = asyncio.create_task(progress_task(ctx))
    workers = [asyncio.create_task(worker(ctx, queue)) for _ in range(cfg.workers)]
    prod = asyncio.create_task(producer(ctx, rest, queue))
    try:
        await asyncio.gather(prod, *workers)
    finally:
        ctx.done.set()
        try:
            await progress
        except (asyncio.CancelledError, Exception):
            pass


# ---- one-shot modes -------------------------------------------------------------------------------------------------------
def print_status(db: Db) -> None:
    print(format_progress(db.stats()))
    print(json.dumps(db.summary(), indent=2, ensure_ascii=False, default=str))


def repostprocess(db: Db) -> int:
    """Rebuild claims_json of every done clip from the saved group results with the current post-processor (no API
    calls). Also finishes clips whose 5 groups are saved but which never reached done (a crash between the two writes)."""
    n = 0
    ids = [r[0] for r in db.conn.execute("SELECT clip_id FROM status WHERE status='done' OR (status!='skipped' AND groups_done>=?)",
                                         (len(GROUPS),))]
    for i, cid in enumerate(ids, 1):
        row = db.conn.execute("SELECT description_used AS description FROM status WHERE clip_id=?", (cid,)).fetchone()
        done = db.groups_done(cid)
        if any(g not in done for g in GROUPS) or not row["description"]:
            continue
        obj, n_raw, n_invalid, pp_log, metrics = finalize(cid, row["description"], done)
        db.finish_clip(cid, obj, n_raw, n_invalid, pp_log, metrics, POSTPROCESS_VERSION)
        n += 1
        if i % 500 == 0:
            print(f"  {i}/{len(ids)}", end="\r", file=sys.stderr)
    print(file=sys.stderr)
    return n


def dry_run(db: Db, cfg: Config, prompts: Prompts, pending: list[str]) -> int:
    """Show what a run would send: the first clip's 5 message pairs (sizes), the request settings, the scope. No API calls."""
    counts = db.status_counts()
    print(f"prompt {prompts.pv} ({prompts.dir}); API schema {API_SCHEMA_VERSION}; post-processor {POSTPROCESS_VERSION}; "
          f"evaluator {EVAL_VERSION}")
    print(f"request: model {cfg.model}, temperature {cfg.temperature}, seed {cfg.seed if cfg.seed >= 0 else 'not sent'}, "
          f"max_tokens {cfg.max_tokens}, reasoning {'ON' if cfg.reasoning_enabled else 'off'}, response_format json_schema "
          f"(fallback json_object), cache_control {cfg.cache_control}, "
          f"provider only {list(cfg.provider_only)} ignore {list(cfg.provider_ignore)} fallbacks {cfg.allow_fallbacks}")
    print(f"concurrency: {cfg.workers} clips in flight, calls {cfg.ramp_start} -> {cfg.max_calls} (+{cfg.ramp_step} every "
          f"{cfg.ramp_every} ok calls, halved on 429, hold {cfg.hold_s:.0f} s)")
    print("DB: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    print(f"{len(pending):,} clips would be processed this run ({len(pending) * len(GROUPS):,} calls at most)")
    if pending:
        row = db.rows(pending[:1])[0]
        print(f"\nfirst clip {row['clip_id']} (captioner {row['captioner']}, {row['desc_words']} words"
              f"{', cut to ' + str(cfg.max_words) if row['truncated'] else ''}):")
        for g in GROUPS:
            m = prompts.messages(g, row["description"], cfg.cache_control)
            sys_text = m[0]["content"][0]["text"] if isinstance(m[0]["content"], list) else m[0]["content"]
            print(f"  {g:<20s} system {len(sys_text):>6,} chars (static, cached) | user {len(m[1]['content']):>5,} chars")
        print("\n" + "=" * 100 + f"\nUSER MESSAGE ({GROUPS[0]}):\n" + "=" * 100)
        print(prompts.messages(GROUPS[0], row["description"], False)[1]["content"])
    print("\nno API calls made.")
    return EXIT_OK


# ---- entry point --------------------------------------------------------------------------------------------------------------
def main(cfg: Config) -> int:
    try:
        return asyncio.run(_main(cfg))
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


async def _main(cfg: Config) -> int:
    start_ts = time.strftime("%Y%m%d_%H%M%S")
    one_shot = bool(cfg.status or cfg.report or cfg.export_jsonl or cfg.export_dir or cfg.repostprocess)
    log_path = setup_logging(cfg, start_ts, to_file=not one_shot)
    try:
        prompts = Prompts(cfg.prompt)
    except SystemExit as e:
        print(f"STOP: config - {e}")
        return EXIT_STOP
    try:
        db = Db(cfg.db, prompts.pv, API_SCHEMA_VERSION, GROUPS, cfg.model)
    except sqlite3.Error as e:
        print(f"STOP: db - {e}")
        return EXIT_STOP
    try:
        return await _run(cfg, db, prompts, start_ts, log_path)
    finally:
        db.close()


async def _run(cfg: Config, db: Db, prompts: Prompts, start_ts: str, log_path: str | None) -> int:
    from .report import print_report

    if cfg.input and not (cfg.status or cfg.report or cfg.export_jsonl or cfg.export_dir):
        try:
            seeded = db.seed(cfg.input, cfg.captioner, cfg.max_words, cfg.desc_field, cfg.redo_changed)
        except (FileNotFoundError, ValueError) as e:
            print(f"STOP: input - {e}")
            return EXIT_STOP
        if seeded["new"] or seeded["changed"]:
            msg = (f"seeded {seeded['new']:,} new clips ({seeded['changed']:,} changed) from {os.path.basename(cfg.input)} "
                   f"({seeded['rows']:,} lines): {seeded['ready']:,} ready, {seeded['skipped']:,} skipped (empty "
                   f"description); " + (f"{seeded['truncated']:,} descriptions cut to their first {cfg.max_words} words"
                                     if cfg.max_words else "no word cut"))
            print(msg)
            log.info(msg)
        if seeded["not_in_file"]:
            print(f"note: {seeded['not_in_file']:,} clips in {cfg.db} are not in {os.path.basename(cfg.input)} "
                  "(kept; they are still exported)")
    if cfg.status:
        print_status(db)
        return EXIT_OK
    if cfg.report:
        print_report(db)
        return EXIT_OK
    if cfg.export_jsonl:
        print_export(db.export_jsonl(cfg.export_jsonl), cfg.export_jsonl)
        return EXIT_OK
    if cfg.export_dir:
        print_export(db.export_dir(cfg.export_dir), os.path.join(cfg.export_dir, "<clip_id>.json"))
        return EXIT_OK
    if cfg.repostprocess:
        print(f"re-post-processed {repostprocess(db):,} clips with {POSTPROCESS_VERSION} / {EVAL_VERSION} (no API calls)")
        return EXIT_OK
    if cfg.redo:
        print(f"{db.redo(cfg.redo)} clips forced back to ready (--redo)")
    if cfg.retry_failed:
        print(f"{db.retry_failed()} failed_retryable clips re-queued (--retry-failed)")

    stale = db.stale_counts()
    if stale["groups"] or stale["clips"]:
        msg = (f"{stale['groups']} group results ({stale['clips']} done clips) were made with another prompt version / "
               f"API schema / model (current: {prompts.pv}, {API_SCHEMA_VERSION}, {cfg.model})")
        if cfg.redo_stale:
            r = db.reset_stale()
            print(f"{msg}: dropped {r['groups']} group results, {r['clips']} clips back to ready (--redo-stale)")
        else:
            print(f"STALE: {msg}.\nRe-run with --redo-stale to convert them again with the current converter.")
            return EXIT_STALE

    pending = db.pending(clip_ids=cfg.clips, limit=cfg.limit)
    scope_total = len(pending)
    counts = db.status_counts()
    print(f"{scope_total:,} clips to process this run; DB {cfg.db}: "
          + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    diff = frozen_mismatch(cfg, prompts)
    if diff:
        print("converter differs from the one that made the dataset (converter.FROZEN):\n  " + "\n  ".join(diff))
        if not cfg.unfrozen:
            print("STOP: config - benchmark claims must come from the dataset's converter; restore config.toml "
                  "(or pass --unfrozen for an experiment, never for the benchmark)")
            return EXIT_STOP
    else:
        print(f"converter: frozen dataset converter ({prompts.pv}, {API_SCHEMA_VERSION}, {POSTPROCESS_VERSION}, "
              f"{cfg.model} on {'/'.join(cfg.provider_only)}, reasoning {'on' if cfg.reasoning_enabled else 'off'})")
    if cfg.dry_run:
        return dry_run(db, cfg, prompts, pending)
    if not scope_total:
        print("nothing to do")
        if cfg.export:
            print_export(db.export_jsonl(cfg.export), cfg.export)
        return EXIT_OK

    try:
        key = get_api_key(cfg.api_key)
    except SystemExit as e:
        print(f"STOP: auth - {e}")
        return EXIT_STOP
    snap = await asyncio.to_thread(credits_snapshot, key)
    remaining = balance_remaining(snap)
    avg = db.cost_total() / counts["done"] if counts["done"] else DEFAULT_COST_PER_CLIP
    projected = scope_total * avg
    print(f"key: usage ${snap.get('key_usage_usd')}, limit ${snap.get('key_limit_usd')}, remaining "
          f"{'$%.4f' % remaining if remaining is not None else 'unknown'}; projected cost of this run ${projected:.4f} "
          f"({'measured' if counts['done'] else 'dataset-run estimate'} ${avg:.5f}/clip)")
    if remaining is not None and remaining < 1.2 * projected and not cfg.ignore_balance:
        print(f"STOP: balance - ${remaining:.4f} left < 1.2 x projected ${projected:.4f}. {STOP_HINTS['balance']}")
        return EXIT_STOP

    db.log("start", {"start_ts": start_ts, "config": public_dict(cfg), "prompt_version": prompts.pv,
                     "api_schema": API_SCHEMA_VERSION, "postprocess": POSTPROCESS_VERSION, "evaluator": EVAL_VERSION,
                     "frozen": not diff, "input": cfg.input, "captioner": cfg.captioner, "max_words": cfg.max_words,
                     "scope_total": scope_total, "key": snap, "log_file": log_path})
    log.info("start: %d clips, workers %d, calls %d (ramp from %d), model %s on %s (reasoning %s), prompt %s, api %s, pp %s",
             scope_total, cfg.workers, cfg.max_calls, cfg.ramp_start, cfg.model, list(cfg.provider_only),
             cfg.reasoning_enabled, prompts.pv, API_SCHEMA_VERSION, POSTPROCESS_VERSION)
    client = make_client(key, cfg)
    ctx = Ctx(cfg, db, client, AdaptiveLimits(cfg), prompts, key, scope_total)
    install_signals(ctx, asyncio.get_running_loop())
    try:
        await run_api_phase(ctx, pending)
    except asyncio.CancelledError:
        ctx.request_stop(EXIT_INTERRUPTED, "aborted")
    except Exception as e:                                          # a bug in the runner itself: stop, keep state
        log.exception("runner failed")
        ctx.request_stop(EXIT_STOP, f"internal: {type(e).__name__}: {str(e)[:200]}")
    finally:
        try:
            await client.close()
        except Exception:
            pass
        reason = ctx.stop_reason or "finished"
        stats = db.stats(ctx.run_started, scope_total)
        summ = write_summary(ctx, "exit")
        db.log("stop", {"reason": reason, "exit_code": ctx.exit_code, "finished_this_run": ctx.finished,
                        "spent_this_run_usd": ctx.spent_run, "elapsed_s": time.time() - ctx.run_started,
                        "counts": stats["counts"]})
        print_progress(format_progress(stats, ctx.limits, scope_total))
        sys.stderr.write("\n")
        print_summary(summ, ctx)
        if ctx.exit_code == EXIT_STOP:
            head = reason.split(":")[0]
            print(f"STOP: {reason} - {STOP_HINTS.get(head, '')}".rstrip(" -"))
        elif ctx.exit_code == EXIT_CIRCUIT:
            print(f"CIRCUIT BREAKER: {reason}")
        elif ctx.exit_code == EXIT_INTERRUPTED:
            print(f"INTERRUPTED: {reason}; re-run the same command to continue")
        if cfg.export:
            try:
                print_export(db.export_jsonl(cfg.export), cfg.export)
            except (OSError, sqlite3.Error) as e:
                print(f"export failed: {e}")
    return ctx.exit_code


def frozen_mismatch(cfg: Config, prompts: Prompts) -> list[str]:
    """Every converter setting that differs from converter.FROZEN (what made dataset_22k.sqlite)."""
    have = {"prompt_version": prompts.pv, "api_schema": API_SCHEMA_VERSION, "postprocess": POSTPROCESS_VERSION,
            "schema_version": SCHEMA_VERSION, "model": cfg.model, "provider_only": list(cfg.provider_only),
            "provider_ignore": list(cfg.provider_ignore), "allow_fallbacks": cfg.allow_fallbacks,
            "reasoning_enabled": cfg.reasoning_enabled, "temperature": float(cfg.temperature),
            "max_tokens": cfg.max_tokens, "seed": cfg.seed, "cache_control": cfg.cache_control}
    return [f"{k}: {have[k]!r} (dataset: {v!r})" for k, v in FROZEN.items() if have[k] != v]


def print_export(res: dict, path: str) -> None:
    print(f"claims file: {res['written']:,} clips -> {path}")
    if res["not_converted"]:
        print(f"  {res['not_converted']:,} clips are NOT in it (not converted yet: ready / failed_retryable / skipped "
              "by an error). Re-run (add --retry-failed) before scoring: a missing clip is not 'no claims'.")


def print_summary(summ: dict, ctx: Ctx) -> None:
    c = summ["counts"]
    print(f"\n{'=' * 100}\nRUN SUMMARY  {hms(summ.get('run_elapsed_s'))} wall, {ctx.finished} clips finished this run, "
          f"${ctx.spent_run:.4f} spent this run (${summ['cost_usd']:.4f} on this DB)\n{'=' * 100}")
    print("status:  " + ", ".join(f"{k} {c[k]:,}" for k in ("ready", "done", "skipped", "failed_retryable", "total")))
    for grp, s in summ["groups"].items():
        if not s["calls_ok"] and not s["calls_failed"]:
            continue
        print(f"{grp:<19s} {s['calls_ok']:>6d} ok {s['calls_failed']:>4d} failed | latency mean "
              f"{(s['latency_mean_s'] or 0):.1f} s p95 {(s['latency_p95_s'] or 0):.1f} s | tokens in "
              f"{(s['prompt_tokens_mean'] or 0):.0f} (cached {(s['cached_tokens_mean'] or 0):.0f}) out "
              f"{(s['completion_tokens_mean'] or 0):.0f} (reasoning {(s['reasoning_tokens_mean'] or 0):.0f}) | "
              f"${(s['cost_mean_usd'] or 0):.6f}/call, ${s['cost_sum_usd']:.4f} total")
    cache = summ["cache"].get("hit_rate")
    print(f"cache:   {f'{100 * cache:.0f}% of prompt tokens served from cache' if cache is not None else '-'}")
    if summ["metrics_mean"]:
        print("quality: " + ", ".join(f"{k} {v:.3f}" for k, v in summ["metrics_mean"].items() if k != "claims"))
    if summ["postprocess"]:
        print("post-processor: " + ", ".join(f"{k} x{v}" for k, v in summ["postprocess"].items()))
    if summ["errors"]:
        print("errors:  " + ", ".join(f"{k} x{v}" for k, v in summ["errors"].items()))
    if summ["providers"]:
        print("served:  " + ", ".join(f"{k} x{v}" for k, v in summ["providers"].items()))
    print(f"limits:  {summ.get('concurrency')} concurrent calls at exit (throttled {summ.get('throttles', 0)} times)")
