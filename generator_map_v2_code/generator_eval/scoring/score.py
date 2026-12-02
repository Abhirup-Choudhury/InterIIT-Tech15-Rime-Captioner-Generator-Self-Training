"""Scores and summary tables (SPEC 12), computed from the stored rows of a run only."""
from collections import defaultdict

import numpy as np

from core import settings
from metrics.diversity import METHODS, diversity


def shares(mets) -> tuple[float | None, float | None]:
    """(share_pess, share_opt): met / all, and met / decided (None left out)."""
    mets = list(mets)
    met, decided = sum(m is True for m in mets), sum(m is not None for m in mets)
    return (met / len(mets) if mets else None), (met / decided if decided else None)


def pooled_share(check_rows: list[dict], fixed: bool = True) -> tuple[float | None, float | None]:
    """Shares pooled over all checks (of all samples given), with or without the fixed checks."""
    return shares(r["met"] for r in check_rows if fixed or r["route"] != "fixed")


def sample_passes(share: float | None, rule: str) -> bool:
    return share is not None and share >= settings.DIVERSITY_PASS_RULES[rule]


def _informative(r: dict) -> bool:
    """A judged sibling's row says something about the judge: not a fixed check failed by the sibling's own flags."""
    return not (r["route"] == "fixed" and (r["note"] or "").startswith("flag:"))


def expected_mets(check_rows: list[dict], samples: list[dict]) -> list[float]:
    """Per check row, its expected met value. Decided rows: 1 / 0. A judge or fixed check left undecided only because
    its sample was not judged (profile or budget; not broken): the mean result of the same check in the judged
    samples of the same description (same description, same checks); if that description has none (its judged
    sample was rejected or broken), the mean of that atomic_id over all judged samples of the run. Everything else
    undecided: 0 (pessimistic)."""
    judged = {(s["clip_id"], s["k"]) for s in samples if s["judged"]}
    unjudged = {(s["clip_id"], s["k"]) for s in samples if not s["judged"] and not s["rejected"] and not s["broken"]}
    sib, run = defaultdict(list), defaultdict(list)
    for r in check_rows:
        if (r["clip_id"], r["k"]) in judged and r["route"] in ("judge", "fixed") and _informative(r):
            sib[(r["clip_id"], r["check_id"])].append(r["met"] is True)
            run[r["atomic_id"]].append(r["met"] is True)
    out = []
    for r in check_rows:
        known = sib.get((r["clip_id"], r["check_id"])) or run.get(r["atomic_id"])
        if r["met"] is not None:
            out.append(float(r["met"]))
        elif (r["clip_id"], r["k"]) in unjudged and r["route"] in ("judge", "fixed") and known:
            out.append(float(np.mean(known)))
        else:
            out.append(0.0)
    return out


def sibling_agreement(check_rows: list[dict], samples: list[dict]) -> float | None:
    """How often two judged samples of the same description get the same result on the same judge / fixed check:
    the check on copying judge results to unjudged siblings. None with fewer than 2 judged samples per description."""
    judged = {(s["clip_id"], s["k"]) for s in samples if s["judged"]}
    res = defaultdict(list)
    for r in check_rows:
        if (r["clip_id"], r["k"]) in judged and r["route"] in ("judge", "fixed") and _informative(r):
            res[(r["clip_id"], r["check_id"])].append(r["met"] is True)
    pairs = [(a, b) for v in res.values() for i, a in enumerate(v) for b in v[i + 1:]]
    return float(np.mean([a == b for a, b in pairs])) if pairs else None


def points(relevance_share: float | None, naturalness: float | None, diversity_mean_count: float | None,
           mean_cer: float | None) -> dict[str, float | None]:
    """PS points: relevance 5 x share, diversity 2 x mean count / 10, intelligibility max(0, 1 - CER)."""
    return {"relevance": None if relevance_share is None else 5 * relevance_share,
            "naturalness": naturalness,
            "diversity": None if diversity_mean_count is None
            else 2 * diversity_mean_count / settings.PS_DIVERSITY_SAMPLES,
            "intelligibility": None if mean_cer is None else max(0.0, 1 - mean_cer)}


def est_share(check_rows: list[dict], fixed: bool = True) -> float | None:
    """Mean expected met value (rows carry "met_exp" from expected_mets), with or without the fixed checks."""
    return _mean([r["met_exp"] for r in check_rows if fixed or r["route"] != "fixed"])


def sample_scores(sample: dict, check_rows: list[dict]) -> dict:
    """The derived columns of one samples row: five shares and the pass flags (all null when rejected). Passes use
    share_est, which equals share_pess for a judged sample."""
    if sample["rejected"]:
        return {"share_pess": None, "share_opt": None, "share_pess_nofixed": None, "share_opt_nofixed": None,
                "share_est": None, "passes": None}
    pess, opt = pooled_share(check_rows)
    pess_nf, opt_nf = pooled_share(check_rows, fixed=False)
    est = est_share(check_rows)
    return {"share_pess": pess, "share_opt": opt, "share_pess_nofixed": pess_nf, "share_opt_nofixed": opt_nf,
            "share_est": est, "passes": {rule: sample_passes(est, rule) for rule in settings.DIVERSITY_PASS_RULES}}


def item_report(item: dict, samples: list[dict], ecapa: dict) -> dict:
    """The derived columns of one items row: mean CER over its scored samples, diversity per pass rule."""
    cers = [s["cer"] for s in samples if not s["rejected"] and s["cer"] is not None]
    div = None
    if item["n_samples"] >= 2:
        div = {rule: diversity([{"share": s["share_est"], "emb": ecapa.get((s["clip_id"], s["k"]))}
                                for s in samples], rule) for rule in settings.DIVERSITY_PASS_RULES}
    return {"cer_mean": float(np.mean(cers)) if cers else None, "diversity": div}


def _mean(xs: list) -> float | None:
    return float(np.mean(xs)) if xs else None


def headline(check_rows: list[dict], items: list[dict], samples: list[dict]) -> tuple[dict, dict]:
    """(headline numbers incl. every diversity variant, points). Relevance pooled over all checks of all samples;
    the points use relevance_est (unjudged samples' judge checks from their judged siblings; = pess when all are
    judged). check_rows carry "met_exp"."""
    h = {}
    h["relevance_est"], h["relevance_est_nofixed"] = est_share(check_rows), est_share(check_rows, fixed=False)
    h["relevance_pess"], h["relevance_opt"] = pooled_share(check_rows)
    h["relevance_pess_nofixed"], h["relevance_opt_nofixed"] = pooled_share(check_rows, fixed=False)
    scored = [s for s in samples if not s["rejected"]]
    h["judged_fraction"] = _mean([bool(s["judged"]) for s in scored])
    h["sibling_agreement"] = sibling_agreement(check_rows, samples)
    h["cer_mean"] = _mean([i["cer_mean"] for i in items if i["cer_mean"] is not None])
    with_div = [i["diversity"] for i in items if i["diversity"] is not None]
    for rule in settings.DIVERSITY_PASS_RULES:
        for m in METHODS:
            tag = f"{m}_{rule}"
            h[f"diversity_count_{tag}"] = _mean([d[rule][f"count_{m}"] for d in with_div])
            h[f"diversity_points_{tag}"] = _mean([d[rule][f"points_{m}"] for d in with_div])
            h[f"diversity_points_{tag}_minus1"] = _mean([d[rule][f"points_{m}_minus1"] for d in with_div])
    method, rule = settings.HEADLINE_DIVERSITY
    return h, points(h["relevance_est"], None, h[f"diversity_count_{method}_{rule}"], h["cer_mean"])


def _groups(check_rows: list[dict]) -> dict[tuple, list[dict]]:
    g = defaultdict(list)
    for r in check_rows:
        g[(r["item_type"], r["atomic_id"], r["route"])].append(r)
    return g


def per_atomic_table(check_rows: list[dict]) -> list[dict]:
    """Per (item_type, atomic_id, route): checks, met rate pess / opt, None rate."""
    out = []
    for (item_type, atomic_id, route), rs in sorted(_groups(check_rows).items()):
        pess, opt = shares(r["met"] for r in rs)
        out.append({"item_type": item_type, "atomic_id": atomic_id, "route": route, "checks": len(rs),
                    "met_rate_pess": pess, "met_rate_opt": opt,
                    "none_rate": sum(r["met"] is None for r in rs) / len(rs)})
    return out


def weak_areas(check_rows: list[dict]) -> list[dict]:
    """Per (item_type, atomic_id, route): checks, checks failed, met rate and three example clip_ids; most failed first."""
    out = []
    for (item_type, atomic_id, route), rs in _groups(check_rows).items():
        failed = [r for r in rs if r["met"] is False]
        examples = list(dict.fromkeys(r["clip_id"] for r in failed))[:3]
        out.append({"item_type": item_type, "atomic_id": atomic_id, "route": route, "checks": len(rs),
                    "failed": len(failed), "met_rate": shares(r["met"] for r in rs)[0],
                    "examples": " ".join(examples)})
    return sorted(out, key=lambda r: (-r["failed"], r["item_type"], r["atomic_id"], r["route"]))
