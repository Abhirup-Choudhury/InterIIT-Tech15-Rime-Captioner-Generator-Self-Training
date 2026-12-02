"""<name>.sqlite: run state, results and per-call metrics for ONE captioner's descriptions.

Same tables and write rules as updated_dataset/pipeline/state.py (the dataset run); only seeding (a prediction file
instead of the ids CSV + GT DB) and export (the benchmark claims JSONL) differ.

Tables
  status   one row per clip of the prediction file: the captioner's description as given, the text actually converted
           (first max_words words), lifecycle ready -> done (or skipped / failed_retryable), the final claims JSON,
           post-processor log, metrics
  groups   the latest good result of each (clip, group) call: validated claims, rejected claims, the raw reply.
           A clip is done when its 5 groups are here with the current prompt version + API schema + model; a restart
           only redoes the missing ones.
  calls    one row per API attempt, success or not: tokens (incl. cached / cache-write), cost, provider, timing, error
  run_log  start / warmup / summary / throttle / circuit_open / stop events

Single writer: every public method is one `with self.conn:` transaction, called from the event-loop thread.
`--status` / `--report` from another process open their own Db (WAL allows it).
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import time
from collections import Counter

TERMINAL = ("done", "skipped")
STATUSES = ("ready", "done", "skipped", "failed_retryable")
# where a prediction line keeps its description (the first one present is used unless desc_field says otherwise)
DESC_KEYS = ("description", "final_description", "caption", "free_text", "summary", "text")
ID_KEYS = ("clip_id", "id")
CAPTIONER_KEYS = ("model", "captioner")

SCHEMA = """
CREATE TABLE IF NOT EXISTS status (
  clip_id          TEXT PRIMARY KEY,
  seq              INTEGER,                        -- line number in the prediction file (processing + export order)
  captioner        TEXT,                           -- the prediction line's "model" (who wrote the description)
  language         TEXT,                           -- the prediction line's "language", if any (reports only)
  description      TEXT,                           -- the description as the captioner wrote it
  description_used TEXT,                           -- the text converted: the first max_words words of description
  desc_words       INTEGER,                        -- words in description
  truncated        INTEGER NOT NULL DEFAULT 0,     -- 1 when description_used is a cut of description
  status           TEXT NOT NULL DEFAULT 'ready',  -- ready | done | skipped | failed_retryable
  groups_done      INTEGER NOT NULL DEFAULT 0,     -- groups rows with the current prompt version + API schema + model
  claims_json      TEXT,                           -- final {"schema_version", "clip_id", "claims"} (post-processed)
  n_claims         INTEGER,                        -- claims kept
  n_claims_raw     INTEGER,                        -- claims before post-processing
  n_invalid        INTEGER,                        -- claims the schema rejected (all groups)
  pp_log           TEXT,                           -- post-processor rows (JSON list)
  metrics          TEXT,                           -- converter.calib.evaluate.eval_clip metrics (JSON)
  attempts         INTEGER NOT NULL DEFAULT 0,     -- failed API attempts since the last reset
  last_error       TEXT,
  prompt_version TEXT, api_schema TEXT, pp_version TEXT,
  model            TEXT,                           -- the converter model that produced claims_json
  updated_at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS status_status ON status(status);
CREATE INDEX IF NOT EXISTS status_seq ON status(seq);

CREATE TABLE IF NOT EXISTS groups (
  clip_id        TEXT NOT NULL,
  grp            TEXT NOT NULL,                    -- A1_prosody | A2_speaker_channel | B_voice | C_sounds | D_intent
  prompt_version TEXT NOT NULL,
  api_schema     TEXT NOT NULL,
  model          TEXT,                             -- the converter model that answered this call
  claims         TEXT NOT NULL,                    -- validated claims, JSON list
  invalid        TEXT,                             -- [{"claim", "why"}] rejected by the schema
  raw            TEXT,                             -- the model's reply text (config keep_raw)
  retried        INTEGER NOT NULL DEFAULT 0,       -- 1 when the correction retry produced this result
  sec            REAL,
  updated_at     REAL NOT NULL,
  PRIMARY KEY (clip_id, grp)
);

CREATE TABLE IF NOT EXISTS calls (
  call_id        INTEGER PRIMARY KEY,
  clip_id        TEXT NOT NULL,
  grp            TEXT NOT NULL,
  attempt        INTEGER NOT NULL,
  model          TEXT, provider TEXT, generation_id TEXT, router_attempt INTEGER,
  ok             INTEGER NOT NULL,
  error_class    TEXT,                             -- 'retry' | 'skip' | 'stop' | NULL
  error_type     TEXT, http_code INTEGER, error_msg TEXT,
  prompt_tokens INTEGER, cached_tokens INTEGER, cache_write_tokens INTEGER,
  completion_tokens INTEGER, reasoning_tokens INTEGER,
  cost_usd       REAL,
  cost_estimated INTEGER NOT NULL DEFAULT 0,       -- 1 when OpenRouter sent no usage.cost and PRICE_PER_M was used
  finish_reason  TEXT, response_format TEXT,
  total_s        REAL,
  started_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS calls_clip ON calls(clip_id);
CREATE INDEX IF NOT EXISTS calls_started ON calls(started_at);

CREATE TABLE IF NOT EXISTS run_log (
  ts     REAL NOT NULL,
  event  TEXT NOT NULL,
  data   TEXT
);
"""

CALL_COLS = ("clip_id", "grp", "attempt", "model", "provider", "generation_id", "router_attempt", "ok",
             "error_class", "error_type", "http_code", "error_msg", "prompt_tokens", "cached_tokens",
             "cache_write_tokens", "completion_tokens", "reasoning_tokens", "cost_usd", "cost_estimated",
             "finish_reason", "response_format", "total_s", "started_at")
METRIC_KEYS = ("coverage", "grounded", "number_recall", "number_precision", "time_precision", "time_kept",
               "polarity_acc", "hedge_acc", "other_rate", "claims")


def _uri(path: str) -> str:
    return "file:" + os.path.abspath(path).replace("\\", "/")


def _p95(xs: list) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _qmarks(n: int) -> str:
    return ",".join("?" * n)


def _first(d: dict, keys) -> object:
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def read_predictions(path: str, captioner: str | None = None, desc_field: str | None = None) -> list[dict]:
    """The prediction file -> [{clip_id, captioner, language, description}] in file order.

    Accepts JSONL (one object per line), a JSON list, or CSV, with a clip id (clip_id / id), a description
    (desc_field, else the first of DESC_KEYS) and optionally the captioner name (model / captioner).
    Refuses a file with duplicate clip ids or several captioners (pass captioner= to pick one)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"prediction file not found: {path}")
    low = path.lower()
    if low.endswith(".csv"):
        with open(path, encoding="utf-8-sig", newline="") as fh:
            raw = list(csv.DictReader(fh))
    else:
        text = open(path, encoding="utf-8-sig").read()
        if low.endswith(".json") and text.lstrip().startswith("["):
            raw = json.loads(text)
        else:
            raw = []
            for i, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    try:
                        raw.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"{path}:{i}: not a JSON line ({e})") from e
    if not raw:
        raise ValueError(f"{path}: no predictions")
    rows, no_id = [], 0
    for r in raw:
        if not isinstance(r, dict):
            raise ValueError(f"{path}: every line must be a JSON object")
        cid = _first(r, ID_KEYS)
        if cid is None or not str(cid).strip():
            no_id += 1
            continue
        cap = _first(r, CAPTIONER_KEYS)
        desc = r.get(desc_field) if desc_field else _first(r, DESC_KEYS)
        rows.append({"clip_id": str(cid).strip(), "captioner": str(cap) if cap is not None else None,
                     "language": r.get("language"), "description": desc if isinstance(desc, str) else "",
                     "has_field": (desc_field in r) if desc_field else any(k in r for k in DESC_KEYS)})
    if no_id:
        raise ValueError(f"{path}: {no_id} lines have no clip_id")
    if not any(r["has_field"] for r in rows):
        raise ValueError(f"{path}: no description field ({desc_field or ' / '.join(DESC_KEYS)}); use --desc-field")
    caps = Counter(r["captioner"] for r in rows)
    if captioner is not None:
        rows = [r for r in rows if r["captioner"] == captioner]
        if not rows:
            raise ValueError(f"{path}: no lines with model {captioner!r} (models in the file: {dict(caps)})")
    elif len(caps) > 1:
        raise ValueError(f"{path} holds several captioners {dict(caps)}: convert one at a time with --captioner NAME "
                         "(each gets its own DB and claims file)")
    dup = [c for c, n in Counter(r["clip_id"] for r in rows).items() if n > 1]
    if dup:
        raise ValueError(f"{path}: {len(dup)} clip ids appear more than once, e.g. {dup[:3]}")
    return rows


def cut_words(text: str, max_words: int) -> tuple[str, int, bool]:
    """(text to convert, words in text, cut?). Text within the limit is passed on byte for byte (as the dataset run
    did); a longer text keeps its first max_words words, joined by single spaces (scoring/normalize.truncate_words)."""
    words = text.split()
    if max_words and len(words) > max_words:
        return " ".join(words[:max_words]), len(words), True
    return text, len(words), False


class Db:
    def __init__(self, out_db: str, prompt_version: str, api_schema: str, groups: list[str], model: str = "?"):
        os.makedirs(os.path.dirname(os.path.abspath(out_db)), exist_ok=True)
        self.path = out_db
        self.pv, self.api, self.groups, self.model = prompt_version, api_schema, list(groups), model
        self.conn = sqlite3.connect(_uri(out_db), uri=True, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ---- seeding / selection -------------------------------------------------------------------------------------
    def seed(self, input_path: str, captioner: str | None, max_words: int, desc_field: str | None = None,
             redo_changed: bool = False) -> dict:
        """INSERT every prediction line not yet in the DB. An empty description is seeded as skipped (it converts to
        no claims). A clip already in the DB whose description (or cut) differs from the file is an error unless
        redo_changed: then it is updated and converted again."""
        rows = read_predictions(input_path, captioner, desc_field)
        have = {r["clip_id"]: r for r in self.conn.execute(
            "SELECT clip_id, captioner, description, description_used FROM status")}
        now = time.time()
        new, changed = [], []
        for i, r in enumerate(rows):
            used, n_words, cut = cut_words(r["description"], max_words)
            r.update(seq=i, used=used, n_words=n_words, cut=int(cut))
            old = have.get(r["clip_id"])
            if old is None:
                new.append(r)
            elif (old["description"] or "") != r["description"] or (old["description_used"] or "") != used \
                    or old["captioner"] != r["captioner"]:
                changed.append(r)
        if changed and not redo_changed:
            raise ValueError(f"{len(changed)} clips already in {self.path} have another description (or captioner / "
                             f"word cut) than {input_path}, e.g. {[r['clip_id'] for r in changed[:3]]}. Use a new --db "
                             "for a new set of predictions, or --redo-changed to convert the changed ones again.")
        n_ready = n_skip = 0
        changed_ids = {r["clip_id"] for r in changed}
        with self.conn:
            for r in new + changed:
                ok = bool(r["used"].strip())
                n_ready += ok
                n_skip += not ok
                if r["clip_id"] in changed_ids:
                    self.conn.execute("DELETE FROM groups WHERE clip_id=?", (r["clip_id"],))
                    self.conn.execute("DELETE FROM status WHERE clip_id=?", (r["clip_id"],))
                self.conn.execute(
                    "INSERT INTO status (clip_id, seq, captioner, language, description, description_used, desc_words, "
                    "truncated, status, last_error, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (r["clip_id"], r["seq"], r["captioner"], r["language"], r["description"], r["used"],
                     r["n_words"], r["cut"], "ready" if ok else "skipped", None if ok else "empty description", now))
            self.conn.executemany("UPDATE status SET seq=? WHERE clip_id=?", [(r["seq"], r["clip_id"]) for r in rows])
        in_file = {r["clip_id"] for r in rows}
        return {"rows": len(rows), "new": len(new), "changed": len(changed), "ready": n_ready, "skipped": n_skip,
                "truncated": sum(r["cut"] for r in rows), "not_in_file": sum(1 for c in have if c not in in_file)}

    def _want(self, clip_ids) -> None:
        self.conn.execute("CREATE TEMP TABLE IF NOT EXISTS want (clip_id TEXT PRIMARY KEY)")
        self.conn.execute("DELETE FROM want")
        self.conn.executemany("INSERT OR IGNORE INTO want VALUES (?)", ((c,) for c in clip_ids))

    def pending(self, clip_ids=None, limit: int | None = None) -> list[str]:
        """clip_ids of the ready clips this run should process, in file order."""
        where, args = ["status='ready'"], []
        if clip_ids is not None:
            self._want(clip_ids)
            where.append("clip_id IN (SELECT clip_id FROM temp.want)")
        sql = f"SELECT clip_id FROM status WHERE {' AND '.join(where)} ORDER BY seq, clip_id"
        if limit:
            sql += " LIMIT ?"
            args.append(int(limit))
        return [r[0] for r in self.conn.execute(sql, args)]

    def rows(self, clip_ids: list[str]) -> list[sqlite3.Row]:
        """Everything a worker needs. `description` is the text to convert (description_used)."""
        out = []
        for i in range(0, len(clip_ids), 200):
            chunk = clip_ids[i:i + 200]
            out.extend(self.conn.execute(
                "SELECT clip_id, captioner, language, description_used AS description, desc_words, truncated, status "
                f"FROM status WHERE clip_id IN ({_qmarks(len(chunk))}) ORDER BY seq, clip_id", chunk).fetchall())
        return out

    def groups_done(self, clip_id: str) -> dict[str, dict]:
        """grp -> {claims, invalid, retried, sec} of the current prompt version + API schema + model."""
        out = {}
        for r in self.conn.execute("SELECT grp, claims, invalid, retried, sec FROM groups WHERE clip_id=? AND "
                                   "prompt_version=? AND api_schema=? AND model=?",
                                   (clip_id, self.pv, self.api, self.model)):
            out[r["grp"]] = {"claims": json.loads(r["claims"]), "invalid": json.loads(r["invalid"] or "[]"),
                             "retried": r["retried"], "sec": r["sec"]}
        return out

    # ---- writes (one transaction each) ---------------------------------------------------------------------------
    def _insert_call(self, clip_id: str, grp: str, call: dict, ok: int) -> None:
        rec = {**call, "clip_id": clip_id, "grp": grp, "ok": ok}
        rec.setdefault("attempt", 1)
        rec.setdefault("started_at", time.time())
        if rec.get("error_msg"):
            rec["error_msg"] = str(rec["error_msg"])[:500]
        rec["cost_estimated"] = 1 if rec.get("cost_estimated") else 0
        self.conn.execute(f"INSERT INTO calls ({', '.join(CALL_COLS)}) VALUES ({_qmarks(len(CALL_COLS))})",
                          [rec.get(c) for c in CALL_COLS])

    def save_group(self, clip_id: str, grp: str, claims: list, invalid: list, raw: str | None, retried: bool,
                   sec: float, call: dict) -> int:
        """One group call succeeded (and parsed): calls row + groups upsert + groups_done, in one transaction.
        Returns the number of groups now done for the clip."""
        now = time.time()
        with self.conn:
            self._insert_call(clip_id, grp, call, 1)
            self.conn.execute(
                "INSERT INTO groups (clip_id, grp, prompt_version, api_schema, model, claims, invalid, raw, retried, sec, "
                "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(clip_id, grp) DO UPDATE SET "
                "prompt_version=excluded.prompt_version, api_schema=excluded.api_schema, model=excluded.model, "
                "claims=excluded.claims, invalid=excluded.invalid, raw=excluded.raw, retried=excluded.retried, "
                "sec=excluded.sec, updated_at=excluded.updated_at",
                (clip_id, grp, self.pv, self.api, self.model, json.dumps(claims, ensure_ascii=False),
                 json.dumps(invalid, ensure_ascii=False), raw, int(retried), sec, now))
            n = self.conn.execute("SELECT COUNT(*) FROM groups WHERE clip_id=? AND prompt_version=? AND api_schema=? "
                                  "AND model=?", (clip_id, self.pv, self.api, self.model)).fetchone()[0]
            self.conn.execute("UPDATE status SET groups_done=?, updated_at=? WHERE clip_id=?", (n, now, clip_id))
        return n

    def save_failed_call(self, clip_id: str, grp: str, call: dict) -> None:
        """A failed attempt: calls row (ok=0 with error_class/type) and attempts += 1."""
        with self.conn:
            self._insert_call(clip_id, grp, call, 0)
            self.conn.execute("UPDATE status SET attempts = attempts + 1, updated_at=? WHERE clip_id=?",
                              (time.time(), clip_id))

    def finish_clip(self, clip_id: str, claims_obj: dict, n_raw: int, n_invalid: int, pp_log: list, metrics: dict | None,
                    pp_version: str) -> None:
        """All groups done and post-processed: status -> done with the final JSON."""
        with self.conn:
            self.conn.execute(
                "UPDATE status SET status='done', claims_json=?, n_claims=?, n_claims_raw=?, n_invalid=?, pp_log=?, "
                "metrics=?, attempts=0, last_error=NULL, prompt_version=?, api_schema=?, pp_version=?, model=?, "
                "updated_at=? WHERE clip_id=?",
                (json.dumps(claims_obj, ensure_ascii=False), len(claims_obj["claims"]), n_raw, n_invalid,
                 json.dumps(pp_log, ensure_ascii=False), json.dumps(metrics) if metrics else None, self.pv, self.api,
                 pp_version, self.model, time.time(), clip_id))

    def mark(self, clip_id: str, status: str, error: str | None = None) -> bool:
        """-> skipped / failed_retryable (with last_error). done rows are never changed here (redo does)."""
        assert status in STATUSES, status
        with self.conn:
            cur = self.conn.execute("UPDATE status SET status=?, last_error=?, updated_at=? "
                                    "WHERE clip_id=? AND status NOT IN ('done')",
                                    (status, str(error)[:500] if error else None, time.time(), clip_id))
        return cur.rowcount > 0

    def retry_failed(self) -> int:
        """failed_retryable -> ready (the groups already done are kept; attempts reset)."""
        with self.conn:
            cur = self.conn.execute("UPDATE status SET status='ready', attempts=0, updated_at=? "
                                    "WHERE status='failed_retryable'", (time.time(),))
        return cur.rowcount

    def redo(self, clip_ids) -> int:
        """Force these clips back to ready and drop their group results (re-convert from scratch)."""
        ids = list(clip_ids)
        n = 0
        with self.conn:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                self.conn.execute(f"DELETE FROM groups WHERE clip_id IN ({_qmarks(len(chunk))})", chunk)
                cur = self.conn.execute(
                    "UPDATE status SET status='ready', groups_done=0, claims_json=NULL, n_claims=NULL, n_claims_raw=NULL, "
                    "n_invalid=NULL, pp_log=NULL, metrics=NULL, attempts=0, last_error=NULL, prompt_version=NULL, "
                    "api_schema=NULL, pp_version=NULL, updated_at=? "
                    f"WHERE clip_id IN ({_qmarks(len(chunk))}) AND TRIM(COALESCE(description_used, '')) != ''",
                    [time.time(), *chunk])
                n += cur.rowcount
        return n

    # ---- converter versions ----------------------------------------------------------------------------------------
    def stale_counts(self) -> dict:
        """Group results made with another prompt version / API schema / model, and done clips built from them."""
        g = self.conn.execute("SELECT COUNT(*) FROM groups WHERE prompt_version IS NOT ? OR api_schema IS NOT ? OR "
                              "model IS NOT ?", (self.pv, self.api, self.model)).fetchone()[0]
        c = self.conn.execute("SELECT COUNT(*) FROM status WHERE status='done' AND (prompt_version IS NOT ? OR "
                              "api_schema IS NOT ? OR model IS NOT ?)", (self.pv, self.api, self.model)).fetchone()[0]
        return {"groups": g, "clips": c}

    def reset_stale(self) -> dict:
        """Drop stale group results; done clips built from them go back to ready (their current groups stay)."""
        with self.conn:
            g = self.conn.execute("DELETE FROM groups WHERE prompt_version IS NOT ? OR api_schema IS NOT ? "
                                  "OR model IS NOT ?", (self.pv, self.api, self.model)).rowcount
            c = self.conn.execute(
                "UPDATE status SET status='ready', claims_json=NULL, n_claims=NULL, n_claims_raw=NULL, n_invalid=NULL, "
                "pp_log=NULL, metrics=NULL, attempts=0, prompt_version=NULL, api_schema=NULL, pp_version=NULL, "
                "updated_at=? WHERE status='done' AND (prompt_version IS NOT ? OR api_schema IS NOT ? "
                "OR model IS NOT ?)",
                (time.time(), self.pv, self.api, self.model)).rowcount
            self.conn.execute("UPDATE status SET groups_done=(SELECT COUNT(*) FROM groups g WHERE g.clip_id=status.clip_id)")
        return {"groups": g, "clips": c}

    # ---- reads for progress / reports ------------------------------------------------------------------------------
    def log(self, event: str, data: dict | None = None) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO run_log (ts, event, data) VALUES (?,?,?)",
                              (time.time(), event, json.dumps(data, ensure_ascii=False, default=str) if data else None))

    def status_counts(self) -> dict:
        counts = {s: 0 for s in STATUSES}
        for s, n in self.conn.execute("SELECT status, COUNT(*) FROM status GROUP BY status"):
            counts[s] = n
        counts["total"] = sum(counts[s] for s in STATUSES)
        return counts

    def cost_total(self) -> float:
        return self.conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM calls").fetchone()[0]

    def cache_rate(self) -> dict:
        p, c, w = self.conn.execute("SELECT SUM(prompt_tokens), SUM(cached_tokens), SUM(cache_write_tokens) "
                                    "FROM calls WHERE ok=1").fetchone()
        return {"prompt_tokens": p or 0, "cached_tokens": c or 0, "cache_write_tokens": w or 0,
                "hit_rate": (c or 0) / p if p else None}

    def throttles_since(self, since: float) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM calls WHERE ok=0 AND error_type IN ('rate','in_flight') "
                                 "AND started_at >= ?", (since,)).fetchone()[0]

    def finished_since(self, since: float) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM status WHERE updated_at >= ? AND status IN "
                                 "('done','skipped','failed_retryable')", (since,)).fetchone()[0]

    def stats(self, run_started: float | None = None, scope_total: int | None = None) -> dict:
        """Everything the progress line shows, derived from the DB only."""
        now = time.time()
        counts = self.status_counts()
        cost = self.cost_total()
        s = {"counts": counts, "cost_usd": cost,
             "cost_per_done": cost / counts["done"] if counts["done"] else None,
             "cache": self.cache_rate(), "throttles_5m": self.throttles_since(now - 300)}
        if run_started is not None:
            elapsed = max(1e-6, now - run_started)
            fin = self.finished_since(run_started)
            rate = fin / elapsed
            s.update(elapsed_s=elapsed, finished_this_run=fin, clips_per_s=rate,
                     eta_s=((scope_total - fin) / rate) if (scope_total is not None and rate > 0) else None)
        return s

    def summary(self) -> dict:
        """Cost / latency / tokens by group, errors, providers, post-processor rules, metric means; for the log."""
        out = {"counts": self.status_counts(), "cost_usd": self.cost_total(), "cache": self.cache_rate(),
               "groups": {}, "errors": {}, "providers": {}, "metrics_mean": {}, "postprocess": {}}
        for grp, in self.conn.execute("SELECT DISTINCT grp FROM calls ORDER BY grp"):
            ok = self.conn.execute("SELECT total_s, prompt_tokens, cached_tokens, completion_tokens, cost_usd, reasoning_tokens "
                                   "FROM calls WHERE ok=1 AND grp=?", (grp,)).fetchall()
            failed = self.conn.execute("SELECT COUNT(*) FROM calls WHERE ok=0 AND grp=?", (grp,)).fetchone()[0]
            out["groups"][grp] = {
                "calls_ok": len(ok), "calls_failed": failed,
                "latency_mean_s": _mean([r[0] for r in ok]), "latency_p95_s": _p95([r[0] for r in ok]),
                "latency_max_s": max((r[0] for r in ok if r[0] is not None), default=None),
                "prompt_tokens_mean": _mean([r[1] for r in ok]), "cached_tokens_mean": _mean([r[2] for r in ok]),
                "completion_tokens_mean": _mean([r[3] for r in ok]), "reasoning_tokens_mean": _mean([r[5] for r in ok]),
                "cost_mean_usd": _mean([r[4] for r in ok]), "cost_sum_usd": sum(r[4] or 0 for r in ok)}
        for et, n in self.conn.execute("SELECT error_type, COUNT(*) FROM calls WHERE ok=0 GROUP BY error_type "
                                       "ORDER BY 2 DESC"):
            out["errors"][et or "?"] = n
        for p, n in self.conn.execute("SELECT provider, COUNT(*) FROM calls WHERE ok=1 GROUP BY provider ORDER BY 2 DESC"):
            out["providers"][p or "?"] = n
        for k in METRIC_KEYS:
            v = self.conn.execute(f"SELECT AVG(json_extract(metrics, '$.{k}')) FROM status WHERE status='done' "
                                  "AND metrics IS NOT NULL").fetchone()[0]
            if v is not None:
                out["metrics_mean"][k] = round(v, 4)
        rules: Counter = Counter()
        for (pl,) in self.conn.execute("SELECT pp_log FROM status WHERE status='done' AND pp_log IS NOT NULL "
                                       "AND pp_log != '[]'"):
            rules.update(r["rule"] for r in json.loads(pl))
        out["postprocess"] = dict(rules.most_common())
        row = self.conn.execute("SELECT AVG(n_claims), AVG(n_claims_raw), SUM(n_invalid) FROM status WHERE status='done'").fetchone()
        out["claims"] = {"mean_kept": row[0], "mean_raw": row[1], "invalid_total": row[2]}
        out["truncated"] = self.conn.execute("SELECT COUNT(*) FROM status WHERE truncated=1").fetchone()[0]
        out["skipped_reasons"] = dict(Counter(
            (r[0] or "?").split(":")[0] for r in self.conn.execute("SELECT last_error FROM status WHERE status='skipped'")).most_common(10))
        out["failed_reasons"] = dict(Counter(
            (r[0] or "?").split(":")[0] for r in self.conn.execute("SELECT last_error FROM status WHERE status='failed_retryable'")).most_common(10))
        return out

    # ---- export --------------------------------------------------------------------------------------------------
    def _export_rows(self):
        return self.conn.execute(
            "SELECT clip_id, captioner, language, description_used, desc_words, truncated, status, last_error, "
            "claims_json, prompt_version, api_schema, pp_version, model FROM status ORDER BY seq, clip_id")

    @staticmethod
    def _line(r) -> dict | None:
        """One benchmark line, or None for a clip that is not finished (ready / failed_retryable: never exported, so a
        missing conversion can not pass for "no claims")."""
        if r["status"] == "done":
            obj = json.loads(r["claims_json"])
            claims, extra = obj["claims"], {}
            conv = {"prompt_version": r["prompt_version"], "api_schema": r["api_schema"],
                    "postprocess": r["pp_version"], "model": r["model"]}
        elif r["status"] == "skipped" and (r["last_error"] or "") == "empty description":
            claims, extra, conv = [], {"skip_reason": "empty description"}, None
        else:
            return None
        return {"clip_id": r["clip_id"], "model": r["captioner"], "description": r["description_used"],
                "description_words": r["desc_words"], "truncated": bool(r["truncated"]), "status": r["status"],
                "schema_version": "3.2", "claims": claims, "n_claims": len(claims), **extra, "converter": conv}

    def export_jsonl(self, path: str) -> dict:
        """The benchmark file: one line per converted clip (done) or per empty description (claims []), file order.
        Returns {"written", "not_converted"}; clips still ready / failed_retryable / skipped for another reason are
        left out and counted."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        n = missing = 0
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in self._export_rows():
                line = self._line(r)
                if line is None:
                    missing += 1
                    continue
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                n += 1
        os.replace(tmp, path)
        return {"written": n, "not_converted": missing}

    def export_dir(self, folder: str) -> dict:
        os.makedirs(folder, exist_ok=True)
        n = missing = 0
        for r in self._export_rows():
            line = self._line(r)
            if line is None:
                missing += 1
                continue
            with open(os.path.join(folder, f"{r['clip_id']}.json"), "w", encoding="utf-8") as fh:
                json.dump(line, fh, ensure_ascii=False, indent=1)
            n += 1
        return {"written": n, "not_converted": missing}
