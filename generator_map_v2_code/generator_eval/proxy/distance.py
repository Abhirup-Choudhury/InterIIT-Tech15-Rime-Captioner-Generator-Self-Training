"""Distances between two sets of clip features: per-dimension Wasserstein and shrinkage-regularised Frechet."""
import numpy as np


def zscore_by_ref(ref: np.ndarray, *others: np.ndarray):
    """Standardise every array with the mean and std of `ref` (columns with zero std get std 1)."""
    mu, sd = ref.mean(0), ref.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return tuple((x - mu) / sd for x in (ref, *others))


def wasserstein_mean(x: np.ndarray, y: np.ndarray) -> float:
    """Mean over columns of the 1-D Wasserstein-1 distance. Unequal sizes use the quantile form."""
    if len(x) == len(y):
        return float(np.abs(np.sort(x, axis=0) - np.sort(y, axis=0)).mean())
    q = (np.arange(max(len(x), len(y))) + 0.5) / max(len(x), len(y))
    return float(np.abs(np.quantile(x, q, axis=0) - np.quantile(y, q, axis=0)).mean())


def _span_basis(c: np.ndarray):
    """Orthonormal basis of the row space of c (rows) through its Gram matrix, and its rank."""
    g = c @ c.T
    w, v = np.linalg.eigh(g)
    keep = w > w.max() * 1e-10
    return (v[:, keep] / np.sqrt(w[keep])).T @ c, int(keep.sum())


def frechet_sq_multi(x: np.ndarray, y: np.ndarray, shrinks) -> list[dict]:
    """Squared Frechet distance for each shrinkage s: covariance (1-s)*S + s*(tr(S)/d)*I for both sets.
    Exact, computed inside the span of the centred data (rank <= nx + ny), so d = 4608 is cheap.
    Each result: dict(value, mean_term, cov_term, rank, dim)."""
    d = x.shape[1]
    mx, my = x.mean(0), y.mean(0)
    cx, cy = x - mx, y - my
    sx, sy = (cx ** 2).sum() / (len(x) - 1) / d, (cy ** 2).sum() / (len(y) - 1) / d      # tr(S)/d
    q, r = _span_basis(np.vstack([cx, cy]))                                             # (r, d), orthonormal rows
    ax, ay = cx @ q.T, cy @ q.T
    gx, gy = ax.T @ ax / (len(x) - 1), ay.T @ ay / (len(y) - 1)
    mean = float(((mx - my) ** 2).sum())
    out = []
    for s in shrinks:
        ex, ey = (1 - s) * gx + s * sx * np.eye(r), (1 - s) * gy + s * sy * np.eye(r)
        w, v = np.linalg.eigh(ex)
        half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        t = np.linalg.eigvalsh(half @ ey @ half)
        tr_sqrt = np.sqrt(np.clip(t, 0, None)).sum() + (d - r) * s * np.sqrt(sx * sy)     # complement block: scalar * I
        cov = float(np.trace(ex) + (d - r) * s * sx + np.trace(ey) + (d - r) * s * sy - 2 * tr_sqrt)
        out.append(dict(value=mean + cov, mean_term=mean, cov_term=cov, rank=r, dim=d))
    return out


def frechet_sq(x: np.ndarray, y: np.ndarray, shrink: float = 0.1) -> dict:
    """Single-shrinkage form of frechet_sq_multi."""
    return frechet_sq_multi(x, y, [shrink])[0]


def frechet_sq_dense(x: np.ndarray, y: np.ndarray, shrink: float = 0.1) -> float:
    """Reference implementation with full d x d matrices (tests only; slow for large d)."""
    d = x.shape[1]
    sx, sy = np.cov(x, rowvar=False).reshape(d, d), np.cov(y, rowvar=False).reshape(d, d)
    sx = (1 - shrink) * sx + shrink * np.trace(sx) / d * np.eye(d)
    sy = (1 - shrink) * sy + shrink * np.trace(sy) / d * np.eye(d)
    w, v = np.linalg.eigh(sx)
    half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    t = np.linalg.eigvalsh(half @ sy @ half)
    return float(((x.mean(0) - y.mean(0)) ** 2).sum() + np.trace(sx) + np.trace(sy) - 2 * np.sqrt(np.clip(t, 0, None)).sum())


def split_half(n: int, rng: np.random.Generator):
    """Two disjoint index halves of range(n)."""
    p = rng.permutation(n)
    return p[: n // 2], p[n // 2: 2 * (n // 2)]
