"""Evaluation inputs for the output scripts: JSONL or CSV files, one row per item.

Accepted column names (the first one present is used):
  id           pooled_id | item_id | description_id | clip_id | id   (pooled_id first: the organizers' identifier)
  language     language | lang                       values: hi | ta | hindi | tamil (any case)
  text         text | transcript                     (generator inputs)
  description  description                           (generator inputs)
  audio        audio | corpus_audio | audio_path | path | file   (captioner inputs; a relative path is looked up from
                                                     the file's folder upward, e.g. corpus/track2/... from captioner/clips.csv)

Example (the organizers' description files): description_id,language,text,description -> hi_001, hi, "...", "...".
Several files can be given at once (e.g. hindi_descriptions.csv tamil_descriptions.csv); ids must be unique over all.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ALIASES = {"id": ("pooled_id", "item_id", "description_id", "clip_id", "id"), "language": ("language", "lang"),
           "text": ("text", "transcript"), "description": ("description",),
           "audio": ("audio", "corpus_audio", "audio_path", "path", "file")}
LANG = {"hi": "hindi", "hindi": "hindi", "ta": "tamil", "tamil": "tamil"}
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def _rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _get(row: dict, key: str):
    for k in ALIASES[key]:
        if row.get(k) not in (None, ""):
            return row[k]
    return None


def language(value) -> str | None:
    """'hindi' / 'tamil', or None when not given; anything else is an error."""
    if value in (None, ""):
        return None
    v = LANG.get(str(value).strip().lower())
    if v is None:
        raise SystemExit(f"language {value!r} is not Hindi or Tamil")
    return v


def load(paths: list[str], need: tuple[str, ...]) -> list[dict]:
    """Rows with the fields in `need` (from id, language, text, description, audio), checked; ids unique."""
    items, seen = [], set()
    for p in map(Path, paths):
        for n, row in enumerate(_rows(p), 2 if p.suffix.lower() == ".csv" else 1):
            it = {k: _get(row, k) for k in ALIASES}
            miss = [k for k in need if it[k] in (None, "")]
            if miss:
                raise SystemExit(f"{p}:{n}: missing {miss} (columns: {list(row)})")
            it["id"] = str(it["id"]).strip()
            if it["id"] in seen:
                raise SystemExit(f"{p}:{n}: duplicate id {it['id']}")
            seen.add(it["id"])
            it["language"] = language(it["language"])
            if it["audio"]:
                a = Path(it["audio"])
                if a.is_absolute():
                    it["audio"] = str(a)
                else:                   # the file's folder first, then each parent (the organizers' working folder)
                    hits = [d / a for d in (p.resolve().parent, *p.resolve().parent.parents) if (d / a).is_file()]
                    it["audio"] = str((hits[0] if hits else p.parent / a).resolve())
                if not Path(it["audio"]).is_file():
                    raise SystemExit(f"{p}:{n}: audio not found: {it['audio']}")
            items.append(it)
    if not items:
        raise SystemExit(f"no rows in {paths}")
    return items


def audio_dirs(specs: list[str]) -> list[dict]:
    """Every audio file of each folder (not recursive): id = file name without extension. A spec is `LANG=FOLDER`
    (hi | ta | hindi | tamil: the language of every clip in it, e.g. hi=track2/hi/inputs/clips) or `FOLDER` (no
    language given). Ids must be unique over all folders."""
    items, seen = [], set()
    for spec in specs:
        lang, folder = (spec.split("=", 1) if "=" in spec and not Path(spec).exists() else (None, spec))
        lang = language(lang)
        fs = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in AUDIO_EXT)
        if not fs:
            raise SystemExit(f"no audio files ({', '.join(AUDIO_EXT)}) in {folder}")
        for p in fs:
            if p.stem in seen:
                raise SystemExit(f"{p}: another audio file has the id {p.stem}")
            seen.add(p.stem)
            items.append({"id": p.stem, "language": lang, "text": None, "description": None, "audio": str(p.resolve())})
    return items
