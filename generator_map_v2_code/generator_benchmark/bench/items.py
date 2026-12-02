"""The benchmark items: text + description (+ metadata), from data/<set>/manifest.csv."""
import csv
import hashlib
from pathlib import Path

from .paths import DATA

LANG_CODE = {"hindi": "hi", "tamil": "ta"}


def set_dir(name: str) -> Path:
    p = Path(name)
    return p if p.is_dir() else DATA / name


def load_items(set_name: str, n: int | None = None) -> list[dict]:
    """All items of the set, or the first n of a fixed, language-interleaved order (hindi, tamil, hindi, ...), so that
    --n 1 is one Hindi item, --n 2 one of each and any n is balanced. The order is a hash of the clip id: the same for every run."""
    d = set_dir(set_name)
    with open(d / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    items = [{"item_id": r["clip_id"], "language": r["language"], "lang": LANG_CODE[r["language"]], "text": r["text"],
              "description": r["description"], "duration_s": float(r["duration_s"]), "source": r["source"]} for r in rows]
    order = lambda it: hashlib.sha256(it["item_id"].encode()).hexdigest()
    by_lang = {l: sorted((i for i in items if i["language"] == l), key=order) for l in ("hindi", "tamil")}
    inter = []
    for i in range(max(map(len, by_lang.values()))):
        for l in ("hindi", "tamil"):
            if i < len(by_lang[l]):
                inter.append(by_lang[l][i])
    return inter if n is None else inter[:n]
