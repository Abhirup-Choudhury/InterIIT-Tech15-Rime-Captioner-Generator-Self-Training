"""Ground-truth self-check (SPEC 7): each clip's claims against its stored measurements (run A) and against
a re-measurement after a 16 -> 24 -> 16 kHz round trip (run B). Run as: python -m scripts.gt_selfcheck ..."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from core import data, settings
from core.measure import check_pins, measure_clip
from core.parallel import cpu_map
from relevance.checks import check
from relevance.claims import flatten
from vendors import describe_clip


def round_trip(y16k):
    """The path a generated clip takes: 24 kHz file, 16 kHz copy."""
    return describe_clip._resample(describe_clip._resample(y16k, 16000, 24000), 24000, 16000)


def measure_b(item: dict) -> dict:
    """Run B of one clip (worker process): ground-truth audio through the round trip, measured again."""
    y, _ = data.load_gt_audio(item)
    return measure_clip(round_trip(y), 24000, item["transcript"] or "")


def _rate(rows: list[dict], key: str, value) -> float | None:
    return round(sum(r[key] is value for r in rows) / len(rows), 3) if rows else None


def atomic_table(claim_rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in claim_rows:
        groups[(r["item_type"], r["atomic_id"])].append(r)
    out = []
    for (item_type, atomic_id), rs in sorted(groups.items()):
        row = {"item_type": item_type, "atomic_id": atomic_id, "n": len(rs)}
        for run in ("a", "b"):
            decided = [r for r in rs if r[f"met_{run}"] is not None]
            row[f"met_rate_{run}"] = _rate(decided, f"met_{run}", True)
            row[f"none_rate_{run}"] = _rate(rs, f"met_{run}", None)
        row["pass_a_fail_b"] = sum(r["met_a"] is True and r["met_b"] is False for r in rs)
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["hindi", "tamil"], required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--skip-b", action="store_true", help="run A only (no parquet audio needed)")
    args = p.parse_args(argv)
    check_pins()
    con = data.connect()
    ids = data.clip_ids(con, args.language)
    ids = sorted(random.Random(0).sample(ids, min(args.n, len(ids))))
    claim_rows, clip_rows = [], []
    items = [data.load_item(con, cid) for cid in ids]
    no_claims = sum(not i["claims_json"] for i in items)
    items = [i for i in items if i["claims_json"]]
    measured_b = [None] * len(items) if args.skip_b else cpu_map(measure_b, [(i,) for i in items])
    for item, m_b in zip(items, measured_b):
        cid = item["clip_id"]
        atomics = flatten(item["claims_json"])
        res_a = [check(a, item["measure_json"]) for a in atomics]
        res_b = [None] * len(atomics) if m_b is None else [check(a, m_b) for a in atomics]
        dsp = [(ra, rb) for ra, rb in zip(res_a, res_b) if ra.route == "dsp"]
        for ra, rb in dsp:
            claim_rows.append({"clip_id": cid, "check_id": ra.check_id, "item_type": ra.item_type,
                               "atomic_id": ra.atomic_id, "target": ra.target,
                               "measured_a": ra.measured, "measured_b": rb.measured if rb else None,
                               "met_a": ra.met, "met_b": rb.met if rb else None,
                               "note_a": ra.note, "note_b": rb.note if rb else None})
        met = sum(ra.met is True for ra, _ in dsp)
        decided = sum(ra.met is not None for ra, _ in dsp)
        clip_rows.append({"clip_id": cid, "language": item["language"], "gender": item["gender"],
                          "age_group": item["age_group"], "scenario": item["scenario"], "n_dsp": len(dsp),
                          "share_pess_a": round(met / len(dsp), 3) if dsp else None,
                          "share_opt_a": round(met / decided, 3) if decided else None,
                          "problems": len(item["problems"] or [])})
    out = settings.CACHE_DIR / "selfcheck"
    write_csv(out / "selfcheck_claims.csv", claim_rows)
    write_csv(out / "selfcheck_atomic.csv", atomic_table(claim_rows))
    write_csv(out / "selfcheck_clips.csv", clip_rows)
    print(f"{len(clip_rows)} clips ({no_claims} without claims), {len(claim_rows)} dsp claims"
          f"{' (run A only)' if args.skip_b else ''} -> {out}")


if __name__ == "__main__":
    main()
