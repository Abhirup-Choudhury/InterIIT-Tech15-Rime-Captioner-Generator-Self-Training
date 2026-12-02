"""95% bootstrap confidence intervals over items, following the PS Appendix A procedure.

  1. eligible items sorted by ID in ascending UTF-8 byte order, positions 0..n-1
  2. replicates r = 1..1000; draws j = 0..n-1; position = int(sha256(f"{seed}|bootstrap|{measure}|{r}|{j}"), 16) mod n
  3. recompute the measure from the resampled items; sort the 1000 values; CI = values at zero-based positions 24 and 974

Resamples items (descriptions), not listeners or samples. A resampled item brings its own samples and check rows with it
(duplicated if drawn twice). Measures: instruction relevance, diversity, intelligibility, and their sum (naturalness CMOS is
scored by Rime, not here). Works on the stored tables only, so it can be run on any finished results folder:
    python -m scoring.bootstrap <results_dir> [--seed 123]"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


from scoring import score, store

REPLICATES = 1000


def draws(seed: int, measure: str, n: int, r: int) -> list[int]:
    return [int(hashlib.sha256(f"{seed}|bootstrap|{measure}|{r}|{j}".encode()).hexdigest(), 16) % n for j in range(n)]


def _points(ids: list[str], checks_by, items_by, samples_by) -> dict:
    checks = [c for i in ids for c in checks_by[i]]
    items = [items_by[i] for i in ids]
    samples = [s for i in ids for s in samples_by[i]]
    _, pts = score.headline(checks, items, samples)
    return pts


def _tables(results_dir: Path, language: str | None):
    """(ids sorted by UTF-8 bytes, checks_by, items_by, samples_by) of the items that were scored (optionally one language)."""
    checks, samples, items = (store.read_table(results_dir, t) for t in ("checks", "samples", "items"))
    items = [i for i in items if i.get("n_samples") and (language is None or i.get("language") == language)]
    for c, e in zip(checks, score.expected_mets(checks, samples)):
        c["met_exp"] = e
    checks_by, samples_by, items_by = defaultdict(list), defaultdict(list), {i["clip_id"]: i for i in items}
    for c in checks:
        checks_by[c["clip_id"]].append(c)
    for s_ in samples:
        samples_by[s_["clip_id"]].append(s_)
    return sorted(items_by, key=lambda x: x.encode("utf-8")), checks_by, items_by, samples_by


def _measures(ids, tables):
    _, checks_by, items_by, samples_by = tables
    p = _points(ids, checks_by, items_by, samples_by)
    v = {k: p[k] for k in ("relevance", "diversity", "intelligibility")}
    v["total"] = sum(x for x in v.values() if x is not None)
    return v


def ci_paired(dir_a: Path, dir_b: Path, seed: int = 123, language: str | None = None, replicates: int = REPLICATES) -> dict:
    """b - a per measure with the SAME resampled items for both (PS: paired measures use identical draws), over the items scored in both runs.
    {measure: {a, b, delta, lo, hi, n_items}}; lo / hi = the 25th and 975th of the sorted 1,000 deltas."""
    ta, tb = _tables(Path(dir_a), language), _tables(Path(dir_b), language)
    ids = sorted(set(ta[0]) & set(tb[0]), key=lambda x: x.encode("utf-8"))
    n = len(ids)
    if not n:
        return {}
    pa, pb = _measures(ids, ta), _measures(ids, tb)
    out = {}
    for m in pa:
        deltas = []
        for r in range(1, replicates + 1):
            sel = [ids[p] for p in draws(seed, f"generator_{m}", n, r)]
            deltas.append(_measures(sel, tb)[m] - _measures(sel, ta)[m])
        deltas.sort()
        out[m] = {"a": pa[m], "b": pb[m], "delta": pb[m] - pa[m], "lo": deltas[24], "hi": deltas[974], "n_items": n}
    return out


def ci(results_dir: Path, seed: int = 123, language: str | None = None, replicates: int = REPLICATES) -> dict:
    """{measure: {value, lo, hi, n_items}} for relevance / diversity / intelligibility / total (points). language: 'hindi' | 'tamil' | None."""
    results_dir = Path(results_dir)
    checks, samples, items = (store.read_table(results_dir, t) for t in ("checks", "samples", "items"))
    items = [i for i in items if i.get("n_samples") and (language is None or i.get("language") == language)]
    if not items:
        return {}
    ckey = "clip_id"
    checks_by, samples_by, items_by = defaultdict(list), defaultdict(list), {i[ckey]: i for i in items}
    for c, e in zip(checks, score.expected_mets(checks, samples)):
        c["met_exp"] = e
    for c in checks:
        checks_by[c[ckey]].append(c)
    for s in samples:
        samples_by[s[ckey]].append(s)
    ids = sorted(items_by, key=lambda x: x.encode("utf-8"))
    n = len(ids)

    def measures(sel):
        p = _points(sel, checks_by, items_by, samples_by)
        v = {k: p[k] for k in ("relevance", "diversity", "intelligibility")}
        v["total"] = sum(x for x in v.values() if x is not None)
        return v

    point = measures(ids)
    out = {}
    for m, val in point.items():
        reps = []
        for r in range(1, replicates + 1):
            reps.append(measures([ids[p] for p in draws(seed, f"generator_{m}", n, r)])[m])
        reps = sorted(x for x in reps if x is not None)
        lo = hi = None
        if len(reps) == replicates:
            lo, hi = reps[24], reps[974]
        out[m] = {"value": val, "lo": lo, "hi": hi, "n_items": n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--language", choices=["hindi", "tamil"])
    ap.add_argument("--paired", metavar="OTHER_RESULTS_DIR", help="paired difference OTHER - results_dir with identical resampled items")
    a = ap.parse_args()
    if a.paired:
        res = ci_paired(Path(a.results_dir), Path(a.paired), a.seed, a.language)
        for m, v in res.items():
            print(f"{m:16} {v['a']:.3f} -> {v['b']:.3f}   delta {v['delta']:+.3f}  [{v['lo']:+.3f}, {v['hi']:+.3f}]  n={v['n_items']}")
        print(json.dumps(res))
        return
    res = ci(Path(a.results_dir), a.seed, a.language)
    (Path(a.results_dir) / f"bootstrap_ci{'_' + a.language if a.language else ''}.json").write_text(json.dumps(res, indent=1))
    for m, v in res.items():
        print(f"{m:16} {v['value']:.3f}  [{v['lo']:.3f}, {v['hi']:.3f}]  n={v['n_items']}")


if __name__ == "__main__":
    main()
