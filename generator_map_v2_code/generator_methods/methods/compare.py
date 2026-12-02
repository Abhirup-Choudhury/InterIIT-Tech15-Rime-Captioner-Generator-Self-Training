"""Paired comparisons from stored scorer tables (main venv, CPU), at a common number of samples K.

A run is read from its results/ tables (checks, samples, items, features). It is restricted to the given items and
to samples k < K, and every item's derived columns (mean CER, speaker diversity per pass rule) are recomputed by the
scorer's own score.item_report on those K samples. So a K = 10 comparator run (base, RAFT-B, ...) is compared with a
K = 4 method run on the same footing. Points come from the scorer's score.headline (relevance pooled over checks,
diversity 2 x mean count / 10, intelligibility 1 - mean CER); 95% intervals are the scorer's paired bootstrap draws
(scoring.bootstrap.draws, seed 123, 1,000 replicates, the 25th and 975th sorted deltas).
Caveat, stated in the report: the judge's sibling estimate (expected_mets) of an unjudged sample uses the run's own
judged samples; for a K = 10 comparator those may include samples k >= K."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import paths

paths.setup()

MEASURES = ("relevance", "diversity", "intelligibility", "total")


class Run:
    def __init__(self, results: Path):
        from scoring import score, store
        self.res = Path(results)
        checks, samples = store.read_table(self.res, "checks"), store.read_table(self.res, "samples")
        for c, e in zip(checks, score.expected_mets(checks, samples)):
            c["met_exp"] = e
        self.items = {i["clip_id"]: i for i in store.read_table(self.res, "items") if i.get("n_samples")}
        self.checks, self.samples = defaultdict(list), {}
        for c in checks:
            self.checks[(c["clip_id"], c["k"])].append(c)
        for s in samples:
            self.samples[(s["clip_id"], s["k"])] = s
        self.ecapa = {key: f.get("ecapa") for key, f in store.read_features(self.res).items()}

    def ids(self) -> set:
        return set(self.items)

    def tables(self, ids: list[str], K: int):
        """(checks_by, items_by, samples_by) of these items with samples k < K; items' derived columns recomputed."""
        from scoring import score
        cb, ib, sb = defaultdict(list), {}, defaultdict(list)
        for cid in ids:
            ks = sorted(k for k in range(K) if (cid, k) in self.samples)
            for k in ks:
                cb[cid] += self.checks.get((cid, k), [])
                sb[cid].append(self.samples[(cid, k)])
            it = dict(self.items[cid], n_samples=len(ks))
            it.update(score.item_report(it, sb[cid], {(cid, k): self.ecapa.get((cid, k)) for k in ks}))
            ib[cid] = it
        return cb, ib, sb


def measures(ids: list[str], tabs) -> dict:
    from scoring import bootstrap
    p = bootstrap._points(ids, *tabs)
    v = {m: p[m] for m in ("relevance", "diversity", "intelligibility")}
    v["total"] = sum(x for x in v.values() if x is not None)
    return v


def extras(ids: list[str], tabs) -> dict:
    """CER per language, broken share, counted voices (generous, the headline rule), voices among all samples."""
    from core import settings
    from metrics.diversity import count_speakers
    _, ib, sb = tabs
    method, rule = settings.HEADLINE_DIVERSITY
    out = {}
    for lang, tag in (("hindi", "hi"), ("tamil", "ta")):
        c = [ib[i]["cer_mean"] for i in ids if ib[i].get("language") == lang and ib[i]["cer_mean"] is not None]
        out[f"cer_{tag}"] = float(np.mean(c)) if c else None
    ss = [s for i in ids for s in sb[i] if not s.get("rejected")]
    out["broken"] = float(np.mean([bool(s.get("broken")) for s in ss])) if ss else None
    cnt = [ib[i]["diversity"][rule][f"count_{method}"] for i in ids if ib[i].get("diversity")]
    out["counted_voices"] = float(np.mean(cnt)) if cnt else None
    return out


def voices_all(run: Run, ids: list[str], K: int) -> float | None:
    """Distinct voices among ALL K samples of an item (no relevance gate), generous linkage, mean over items."""
    from core import settings
    from metrics.diversity import count_speakers
    method, _ = settings.HEADLINE_DIVERSITY
    v = []
    for cid in ids:
        e = [run.ecapa.get((cid, k)) for k in range(K)]
        e = [x for x in e if x is not None]
        if len(e) >= 2:
            v.append(count_speakers(np.array(e, dtype=np.float64), settings.ECAPA_THRESHOLD, method))
    return float(np.mean(v)) if v else None


def summary(run: Run, ids: list[str], K: int) -> dict:
    t = run.tables(ids, K)
    return {**measures(ids, t), **extras(ids, t), "voices_all": voices_all(run, ids, K), "items": len(ids), "k": K}


def item_stats(ids: list[str], tabs) -> np.ndarray:
    """Per item: [sum of expected met values, number of checks, mean CER (nan), counted voices (nan)]. The headline
    points are functions of these sums (relevance = 5 x pooled share; intelligibility = max(0, 1 - mean CER over
    items with one); diversity = 2 x mean count / 10), so a bootstrap replicate needs no table rebuild."""
    from core import settings
    cb, ib, _ = tabs
    method, rule = settings.HEADLINE_DIVERSITY
    rows = []
    for i in ids:
        mets = [c["met_exp"] for c in cb[i]]
        div = ib[i].get("diversity")
        rows.append([sum(mets), len(mets), np.nan if ib[i]["cer_mean"] is None else ib[i]["cer_mean"],
                     np.nan if not div else div[rule][f"count_{method}"]])
    return np.array(rows, dtype=np.float64)


def fast_measures(st: np.ndarray, sel=None) -> dict:
    from core import settings
    x = st if sel is None else st[sel]
    rel = 5 * x[:, 0].sum() / x[:, 1].sum() if x[:, 1].sum() else None
    c = x[:, 2][~np.isnan(x[:, 2])]
    intel = max(0.0, 1 - float(c.mean())) if len(c) else None
    d = x[:, 3][~np.isnan(x[:, 3])]
    div = 2 * float(d.mean()) / settings.PS_DIVERSITY_SAMPLES if len(d) else None
    v = {"relevance": rel, "diversity": div, "intelligibility": intel}
    v["total"] = sum(y for y in v.values() if y is not None)
    return v


def paired(a: Run, b: Run, ids: list[str], K: int, replicates: int = 1000, seed: int = 123) -> dict:
    """b - a on the same items and K: {measure: {a, b, delta, lo, hi}} (the scorer's paired bootstrap draws).
    Checked first: the fast per-item sums reproduce score.headline's points on the full set."""
    from scoring import bootstrap
    ids = sorted(ids, key=lambda x: x.encode("utf-8"))
    ta, tb = a.tables(ids, K), b.tables(ids, K)
    pa, pb = measures(ids, ta), measures(ids, tb)
    sa, sb = item_stats(ids, ta), item_stats(ids, tb)
    for p, s in ((pa, sa), (pb, sb)):
        f = fast_measures(s)
        assert all(abs((f[m] or 0) - (p[m] or 0)) < 1e-9 for m in MEASURES), (f, p)
    out = {}
    for m in MEASURES:
        d = []
        for r in range(1, replicates + 1):
            sel = np.array(bootstrap.draws(seed, f"generator_{m}", len(ids), r))
            d.append(fast_measures(sb, sel)[m] - fast_measures(sa, sel)[m])
        d.sort()
        out[m] = {"a": pa[m], "b": pb[m], "delta": pb[m] - pa[m], "lo": d[int(0.025 * replicates) - 1],
                  "hi": d[int(0.975 * replicates) - 1]}
    return out


def verdict(vs_base: dict, ex_a: dict, ex_b: dict, rule: dict) -> tuple[str, list[str]]:
    """The win rule fixed in the config: total vs base above 0 with the interval above 0, CER up by at most
    cer_increase_max per language, broken audio up by at most broken_increase_max."""
    why = []
    t = vs_base["total"]
    if not t["lo"] > rule["total_lo_above"]:
        why.append(f"total vs base {t['delta']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]: interval not above {rule['total_lo_above']}")
    for tag in ("hi", "ta"):
        a, b = ex_a.get(f"cer_{tag}"), ex_b.get(f"cer_{tag}")
        if a is not None and b is not None and b - a > rule["cer_increase_max"]:
            why.append(f"CER {tag} {a:.3f} -> {b:.3f}")
    if ex_a.get("broken") is not None and ex_b.get("broken") is not None and \
            ex_b["broken"] - ex_a["broken"] > rule["broken_increase_max"]:
        why.append(f"broken {ex_a['broken']:.3f} -> {ex_b['broken']:.3f}")
    return ("WIN" if not why else "NO"), why
