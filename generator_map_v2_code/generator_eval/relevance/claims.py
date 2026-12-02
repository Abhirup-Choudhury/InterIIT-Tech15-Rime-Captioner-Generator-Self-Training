"""Claims: from claims_json or the claims store, flattened to a list of atomics."""
import hashlib
import json
import logging
import sqlite3
from pathlib import Path

from core import llm, settings
from core.data import truncate_words
from vendors import describe_clip

log = logging.getLogger(__name__)
DUP_KEY = ("atomic_id", "label", "value", "start", "end")


def convert_pv() -> str:
    return hashlib.sha256((describe_clip.CONVERT_SYSTEM + describe_clip.CONVERT_USER).encode()).hexdigest()[:12]


def flatten(claims_json: dict) -> list[dict]:
    """One dict per atomic, with item_type and check_id added; exact duplicates merged."""
    out, seen = [], set()
    for group in claims_json["claims"]:
        for a in group["atomics"]:
            key = tuple(a.get(k) for k in DUP_KEY)
            if key in seen:
                continue
            seen.add(key)
            out.append({**a, "item_type": group["item_type"], "check_id": f"{len(out):03d}.{a['atomic_id']}"})
    return out


def open_store(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or settings.CACHE_DIR / "claims.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS claims (key TEXT PRIMARY KEY, description_sha TEXT, convert_pv TEXT,"
                " claims_json TEXT, problems_json TEXT)")
    return con


def _key(description: str) -> tuple[str, str, str]:
    sha = hashlib.sha256(truncate_words(description).encode()).hexdigest()
    pv = convert_pv()
    return f"{sha}:{pv}", sha, pv


def store_get(con: sqlite3.Connection, description: str) -> dict | None:
    row = con.execute("SELECT claims_json FROM claims WHERE key = ?", (_key(description)[0],)).fetchone()
    return json.loads(row[0]) if row else None


def store_put(con: sqlite3.Connection, description: str, claims: dict, problems: list[str]) -> None:
    con.execute("INSERT OR REPLACE INTO claims VALUES (?, ?, ?, ?, ?)",
                (*_key(description), json.dumps(claims, ensure_ascii=False), json.dumps(problems, ensure_ascii=False)))
    con.commit()


def claims_for(item: dict, store: sqlite3.Connection, budget: llm.Budget, raw_log: Path) -> dict:
    """claims_json if the item has it, else the claims store, else one convert call whose result is stored.
    A failed conversion is not stored (empty claims, retried by a later run)."""
    if item.get("claims_json"):
        if item.get("convert_pv") and item["convert_pv"] != convert_pv():
            log.warning("%s: convert_pv %s differs from current %s", item.get("clip_id"), item["convert_pv"], convert_pv())
        return item["claims_json"]
    stored = store_get(store, item["description"])
    if stored is not None:
        return stored
    claims, problems = llm.convert_once(item, budget, raw_log)
    if any(p.startswith("conversion failed") for p in problems):
        log.warning("%s: %s", item.get("clip_id") or item.get("item_id"), problems[0])
        return claims
    store_put(store, item["description"], claims, problems)
    return claims
