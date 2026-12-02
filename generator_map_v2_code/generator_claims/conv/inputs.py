"""Converter inputs: one row per description, {id, language, description, text}, exactly what a generator receives
(the text to speak and the description). Descriptions are used in full: no word or character cut (the Parler adapter
does not cut either). The optional config key `max_words` would cut them; it is null by default, and the report counts
how many descriptions are longer than 300 words (the PS's limit) either way."""
from . import paths  # noqa: F401


def from_set(set_name: str, n: int | None = None, ids: list[str] | None = None) -> list[dict]:
    """Benchmark items (the manifest the benchmark generates from): the first n of the benchmark's fixed order, or the
    given clip ids."""
    from bench.items import load_items
    items = load_items(set_name, n if ids is None else None)
    if ids is not None:
        want = set(ids)
        items = [i for i in items if i["item_id"] in want]
    return [{"id": i["item_id"], "language": i["language"], "description": i["description"], "text": i["text"]}
            for i in items]


def from_prompts(prompts: list[dict]) -> list[dict]:
    """generator_raft training prompts (pid, lang, text, description)."""
    return [{"id": p["pid"], "language": p["lang"], "description": p["description"], "text": p["text"]} for p in prompts]


def cut(rows: list[dict], max_words: int | None) -> tuple[list[dict], int]:
    """Optional word cut (config max_words, null = none). Returns (rows, how many descriptions were cut)."""
    if not max_words:
        return rows, 0
    out, n = [], 0
    for r in rows:
        w = r["description"].split()
        if len(w) > max_words:
            n += 1
            r = {**r, "description": " ".join(w[:max_words])}
        out.append(r)
    return out, n
