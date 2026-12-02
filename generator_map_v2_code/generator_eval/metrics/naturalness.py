"""Naturalness proxies (SPEC 10): DSP and mHuBERT Wasserstein per tag against a real-vs-real floor at the same n,
and round vs round with the proxy_v1 preference model. All features and distances come from dune/proxy."""
import functools
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from core import settings
from core.measure import cache_path
from core.parallel import cpu_map
from metrics.tags import FAMILIES
from proxy import audio, distance, dsp, embed

FEATURE_PINS = ("proxy/audio.py", "proxy/dsp.py", "proxy/embed.py")
REF_ARRAYS = ("clip_ids", "tag_families", "tags", "dsp", "emb")


def device() -> str:
    return embed.get_device()


@functools.cache
def load_mhubert_once():
    """mHuBERT from MODELS_DIR (fp16 on CUDA, fp32 on CPU, as dune's load_mhubert does)."""
    if not (settings.MHUBERT_DIR / "config.json").is_file():
        raise FileNotFoundError(f"{settings.MHUBERT_DIR} has no model; run: python -m scripts.fetch_models --only mhubert")
    return embed.load_mhubert(path=str(settings.MHUBERT_DIR))


def clip_features(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """canonicalise -> (30 DSP features float32, 4608 mHuBERT numbers float16); cached per wav and device."""
    pins = [settings.PINS[settings.ROOT / p] for p in FEATURE_PINS]
    path = cache_path("natfeat", y, sr, settings.MHUBERT_REVISION, device(), *pins, ext="npz")
    if path.is_file():
        z = np.load(path)
        return z["dsp"], z["emb"]
    c = audio.canonicalise(y, sr).astype(np.float32)
    f = np.asarray(dsp.dsp_features(c), dtype=np.float32)
    proc, net = load_mhubert_once()
    e = embed.embed_many([c], proc, net)[0]
    np.savez(path, dsp=f, emb=e)
    return f, e


# ------------------------------------------------------------------ generated vs ground truth (SPEC 10.2)
def _floor_chunk(ref: np.ndarray, pool: np.ndarray, n: int, n_draws: int, seed) -> list[float]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        draw = rng.choice(pool, n, replace=False)
        keep = np.ones(len(ref), bool)
        keep[draw] = False
        out.append(distance.wasserstein_mean(ref[draw], ref[keep]))
    return out


def floor_draws(ref: np.ndarray, pool: np.ndarray, n: int, n_draws: int, seed: int) -> np.ndarray:
    """n_draws distances of n real clips drawn from `pool` to the rest of ref. Split into FLOOR_CHUNKS seeded chunks
    (run in CPU_WORKERS processes; the same draws for any worker count) and cached: the reference is frozen, so a
    later round with the same tag, pool and n pays nothing."""
    h = hashlib.sha256(np.ascontiguousarray(ref).tobytes())
    h.update(np.ascontiguousarray(pool).tobytes())
    h.update(f"{ref.shape}|{n}|{n_draws}|{seed}|{settings.FLOOR_CHUNKS}|"
             f"{settings.PINS[settings.ROOT / 'proxy/distance.py']}".encode())
    path = settings.CACHE_DIR / "floors" / f"{h.hexdigest()}.npy"
    if path.is_file():
        return np.load(path)
    sizes = [len(c) for c in np.array_split(np.arange(n_draws), settings.FLOOR_CHUNKS)]
    seeds = np.random.SeedSequence(seed).spawn(settings.FLOOR_CHUNKS)
    f = np.array([d for chunk in cpu_map(_floor_chunk, [(ref, pool, n, k, s) for k, s in zip(sizes, seeds) if k])
                  for d in chunk])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, f)
    os.replace(tmp, path)
    return f


def group_distance(gen: np.ndarray, ref: np.ndarray, pool: np.ndarray, n_min: int, n_draws: int,
                   rng: np.random.Generator, names: list[str] | None = None) -> dict:
    """Steps 2-7 on z-scored features: distance of gen to ref, floor of n real clips drawn from `pool`
    (indices into ref) against the rest of ref, and (with names) the top per-feature contributions."""
    n = len(gen)
    out = {"n": n, "n_ref": len(ref)}
    if n < n_min:
        return {**out, "too_small": True}
    d = distance.wasserstein_mean(gen, ref)
    out["distance"] = d
    pool = np.asarray(pool, dtype=int)
    if len(pool) < n or len(ref) - n < n_min:
        out["note"] = "pool too small for a floor at this n"
    else:
        f = floor_draws(ref, pool, n, n_draws, int(rng.integers(2 ** 63)))
        med = float(np.median(f))
        out.update(floor_median=med, floor_p5=float(np.percentile(f, 5)), floor_p95=float(np.percentile(f, 95)),
                   ratio=d / med if med > 0 else None, p_floor=float(np.mean(f >= d)))
    if names:
        per = np.array([distance.wasserstein_mean(gen[:, [j]], ref[:, [j]]) for j in range(gen.shape[1])])
        top = np.argsort(-per)[:settings.TOP_FEATURES]
        out["top_features"] = [{"feature": names[j], "w1": float(per[j]),
                                "direction": "higher" if np.median(gen[:, j]) > np.median(ref[:, j]) else "lower"}
                               for j in top]
    return out


def tag_report(gen_by_tag: dict[tuple[str, str], dict], reference: dict, exclude_ids=()) -> list[dict]:
    """One row per (family, value): DSP distance with floor and top features, plus the mHuBERT column.
    gen_by_tag values hold "dsp" (n, 30) and "emb" (n, 4608); exclude_ids are kept out of the floor draws."""
    fams, exclude = list(reference["tag_families"]), set(exclude_ids)
    same_device = reference["meta"]["device"] == device()
    rows = []
    import sys
    import time
    t_all = time.time()
    for n_tag, ((fam, val), g) in enumerate(sorted(gen_by_tag.items()), 1):
        print(f"[naturalness] tag {n_tag}/{len(gen_by_tag)} {fam}={val} (n={len(g['dsp'])}); the 'floor' draws are cached on disk, so only the first model pays "
              f"({time.time() - t_all:.0f} s so far)", file=sys.stderr, flush=True)
        rng = np.random.default_rng([settings.NAT_SEED, int(hashlib.sha256(f"{fam}={val}".encode()).hexdigest()[:15], 16)])
        idx = np.flatnonzero(reference["tags"][:, fams.index(fam)] == val)
        pool = [i for i, k in enumerate(idx) if reference["clip_ids"][k] not in exclude]
        row = {"tag": f"{fam}={val}", "reference_sha256": reference["meta"]["content_sha256"],
               "device": device(), "n": len(g["dsp"]), "n_ref": len(idx)}
        if not len(idx):
            rows.append({**row, "note": "no reference clips with this tag"})
            continue
        _, gz, rz = distance.zscore_by_ref(reference["dsp"], g["dsp"], reference["dsp"][idx])
        res = group_distance(gz, rz, pool, settings.N_MIN, settings.N_FLOOR_DRAWS, rng, names=dsp.NAMES)
        row.update({f"dsp_{k}": v for k, v in res.items() if k not in ("n", "n_ref")})
        if res.get("too_small"):
            rows.append(row)
            continue
        if same_device:
            emb_all = reference["emb"].astype(np.float32)
            _, gz, rz = distance.zscore_by_ref(emb_all, g["emb"].astype(np.float32), emb_all[idx])
            res = group_distance(gz, rz, pool, settings.N_MIN, settings.N_FLOOR_DRAWS, rng)
            row.update({f"mhubert_{k}": res.get(k) for k in ("distance", "floor_median", "ratio", "p_floor")})
        else:
            row["mhubert_note"] = f"reference built on {reference['meta']['device']}, this run on {device()}"
        rows.append(row)
    return rows


# ------------------------------------------------------------------ reference statistics (SPEC 10.5)
def _content_sha(arrays: dict) -> str:
    h = hashlib.sha256()
    for k in REF_ARRAYS:
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_reference(path: Path, clip_ids: list[str], tags: list[dict], dsp_feats: np.ndarray,
                   emb: np.ndarray) -> str:
    """Write reference_<lang>.npz; returns its content SHA-256."""
    arrays = {"clip_ids": np.array(clip_ids, dtype=str), "tag_families": np.array(FAMILIES),
              "tags": np.array([[t[f] for f in FAMILIES] for t in tags], dtype=str),
              "dsp": np.asarray(dsp_feats, dtype=np.float32), "emb": np.asarray(emb, dtype=np.float16)}
    sha = _content_sha(arrays)
    meta = {"device": device(), "mhubert_revision": settings.MHUBERT_REVISION, "content_sha256": sha,
            "pins": {str(p.relative_to(settings.ROOT.parent)): v for p, v in settings.PINS.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays, meta=np.array(json.dumps(meta)))
    return sha


def load_reference(path: Path) -> dict:
    """Load a reference file; raises if its contents no longer match the stored hash."""
    z = np.load(path)
    ref = {k: z[k] for k in REF_ARRAYS}
    ref["meta"] = json.loads(str(z["meta"]))
    if _content_sha(ref) != ref["meta"]["content_sha256"]:
        raise RuntimeError(f"{path}: contents do not match their content_sha256")
    return ref


# ------------------------------------------------------------------ round vs round (SPEC 10.3)
def _rows(f: dict) -> np.ndarray:
    return np.hstack([f["dsp"], f["emb"].astype(np.float32)])


def _summary(rows: list[dict], alpha: float) -> dict:
    diff = float(np.mean([r["score_diff"] for r in rows]))
    return {"n_descriptions": len(rows), "p_b_beats_a": float(np.mean([r["p_b_beats_a"] for r in rows])),
            "share_b_wins": float(np.mean([r["p_b_beats_a"] > 0.5 for r in rows])), "score_diff": diff,
            "predicted_cmos": alpha * diff, "out_of_range_a": float(np.mean([r["out_of_range_a"] for r in rows])),
            "out_of_range_b": float(np.mean([r["out_of_range_b"] for r in rows]))}


def round_vs_round(feats_a: dict, feats_b: dict, model: tuple) -> dict:
    """Run B vs run A on the descriptions both have. feats: {description: {"dsp", "emb", "tags"}};
    model: (scorer, extras) from proxy.model.load_model."""
    m, extras = model
    alpha, lo, hi = float(extras["alpha"]), extras["dsp_lo"], extras["dsp_hi"]
    oor = lambda f: float(np.mean(((f["dsp"] < lo) | (f["dsp"] > hi)).any(axis=1)))
    rows = []
    for d in sorted(set(feats_a) & set(feats_b)):
        xa, xb = _rows(feats_a[d]), _rows(feats_b[d])
        ia, ib = np.repeat(np.arange(len(xa)), len(xb)), np.tile(np.arange(len(xb)), len(xa))
        rows.append({"description": d, "tags": feats_b[d].get("tags", {}),
                     "p_b_beats_a": float(np.mean(m.prob(xb[ib], xa[ia]))),
                     "score_diff": float(m.score(xb).mean() - m.score(xa).mean()),
                     "out_of_range_a": oor(feats_a[d]), "out_of_range_b": oor(feats_b[d])})
    by_tag = defaultdict(list)
    for r in rows:
        for fam, val in r["tags"].items():
            by_tag[f"{fam}={val}"].append(r)
    return {"per_description": rows, "per_tag": [{"tag": t, **_summary(rs, alpha)} for t, rs in sorted(by_tag.items())],
            "overall": _summary(rows, alpha) if rows else None, "alpha": alpha}
