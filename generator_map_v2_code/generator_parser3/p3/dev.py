"""Claim accuracy of a rule converter on descriptions that have gold claims (main venv, CPU).

    venv/bin/python -m p3.dev --n 2000 --converter cp3 [--variant units] [--misses 3]

Default set = train_25k descriptions (never in eval_500 / val_400: no clip, speaker or text in common). The gold claims
are the scorer's claims_json of the same clip (generator_eval's database; local only). --variant applies a
deterministic rewrite from p3.variants (the gold stays the original's). Matching = generator_claims' conv.compare
(same fact family, same time within the scorer's tolerance, same content). Prints recall / precision per DSP group,
then per atomic claim type the missed / wrong counts with examples."""
import argparse
import collections
import csv
import json
import random

from . import paths

paths.setup()


def converter(name: str):
    if name == "cp":
        from conv.rules import parse
    elif name == "cp3":
        from p3.parser import parse
    else:
        raise SystemExit(f"unknown converter {name}")
    return parse


def train_rows(n: int | None, seed: int = 0) -> list[dict]:
    with open(paths.TRAIN / "manifest.csv", encoding="utf-8", newline="") as fh:
        rows = [{"id": r["clip_id"], "language": r["language"], "description": r["description"], "text": r["text"]}
                for r in csv.DictReader(fh)]
    random.Random(seed).shuffle(rows)
    return rows if n is None else rows[:n]


def gold_of(ids: list[str]) -> dict:
    from core import data
    from conv.schema import flatten
    con = data.connect()
    return {i: flatten(data.load_item(con, i)["claims_json"]) for i in ids}


def evaluate(rows: list[dict], parse, gold: dict) -> dict:
    """{"summary": conv.compare.summarize(...), "by_type": {atomic_id: {gold, missed, wrong, examples}}, "extra": {...}}"""
    from conv.compare import FAMILY, compare_item, summarize
    from conv.schema import dsp_ids, flatten, structure
    D = dsp_ids()
    res, by_type, extra = [], collections.defaultdict(lambda: {"gold": 0, "missed": 0, "wrong": 0, "examples": []}), \
        collections.defaultdict(lambda: {"n": 0, "examples": []})
    for r in rows:
        cj, _ = structure(r["description"], parse(r["description"]), r["text"], r["language"])
        conv = flatten(cj)
        g = gold[r["id"]]
        out = compare_item(g, conv)
        res.append(out)
        gd = [a for a in g if a["atomic_id"] in D and a["atomic_id"] in FAMILY]
        for a, (_, _, st) in zip(gd, out["gold"]):
            b = by_type[a["atomic_id"]]
            b["gold"] += 1
            if st in ("missed", "wrong"):
                b[st] += 1
                if len(b["examples"]) < 6:
                    b["examples"].append({"id": r["id"], "status": st, "gold": {k: a.get(k) for k in ("label", "value", "start", "end")}})
        cd = [a for a in conv if a["atomic_id"] in D and a["atomic_id"] in FAMILY]
        for a, (_, _, st) in zip(cd, out["conv"]):
            if st == "extra":
                e = extra[a["atomic_id"]]
                e["n"] += 1
                if len(e["examples"]) < 4:
                    e["examples"].append({"id": r["id"], "conv": {k: a.get(k) for k in ("label", "value", "start", "end")}})
    return {"summary": summarize(res), "by_type": dict(by_type), "extra": dict(extra), "descriptions": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--converter", default="cp3")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--misses", type=int, default=2, help="examples printed per claim type")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = train_rows(a.n)
    if a.variant:
        from p3.variants import VARIANTS
        rows = [dict(r, description=VARIANTS[a.variant](r["description"])) for r in rows]
    gold = gold_of([r["id"] for r in rows])
    ev = evaluate(rows, converter(a.converter), gold)
    s = ev["summary"]
    print(f"{a.converter} on {len(rows)} train descriptions ({a.variant or 'original'}): recall {s['overall']['recall']} "
          f"precision {s['overall']['precision']} (gold {s['overall']['gold']}, wrong {s['overall']['wrong']}, "
          f"missed {s['overall']['missed']}, extra {s['overall']['extra']})")
    print("  per group: " + ", ".join(f"{g} {v['recall']}/{v['precision']}" for g, v in s["by_group"].items()))
    desc = {r["id"]: r["description"] for r in rows}
    for aid, b in sorted(ev["by_type"].items(), key=lambda kv: -(kv[1]["missed"] + kv[1]["wrong"])):
        if not b["missed"] and not b["wrong"]:
            continue
        print(f"  {aid:24s} gold {b['gold']:5d} missed {b['missed']:5d} wrong {b['wrong']:4d}")
        for ex in b["examples"][: a.misses]:
            print(f"      {ex['status']}: {json.dumps(ex['gold'], ensure_ascii=False)}  [{ex['id']}]")
    print("  extra (converted claims with no gold of that kind at that time):")
    for aid, e in sorted(ev["extra"].items(), key=lambda kv: -kv[1]["n"])[:12]:
        print(f"      {aid:24s} {e['n']:5d}  e.g. {json.dumps(e['examples'][0]['conv'], ensure_ascii=False)}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({**ev, "descriptions_text": desc}, fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
