"""Bootstrap CI over clips, paired Wilcoxon signed-rank (normal approximation with tie
and zero handling, no scipy needed) and Holm correction. All deterministic."""
import math

import numpy as np

from configs import rubric_config as RC


def bootstrap_ci(values, n=None, seed=None, ci=None, scale=10.0):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None, None, None
    n = n or RC.BOOTSTRAP["n"]
    seed = RC.BOOTSTRAP["seed"] if seed is None else seed
    ci = ci or RC.BOOTSTRAP["ci"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1) * scale
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(v.mean() * scale), float(lo), float(hi)


def wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank p-value (normal approx, Pratt zeros dropped)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    ranks = _rank(np.abs(d))
    w_plus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (counts ** 3 - counts).sum() / 48.0
    if var <= 0:
        return 1.0
    z = (w_plus - mu - 0.5 * np.sign(w_plus - mu)) / math.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    xs = x[order]
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def holm(pvals, alpha=None):
    """pvals: {name: p} -> {name: (p_adj, reject)}."""
    alpha = alpha or RC.HOLM_ALPHA
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out, running, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        if running > alpha:
            stop = True
        out[k] = (running, not stop)
    return out


def kendall_tau(order_a, order_b):
    common = [x for x in order_a if x in order_b]
    n = len(common)
    if n < 2:
        return 1.0
    pa = {x: i for i, x in enumerate(order_a)}
    pb = {x: i for i, x in enumerate(order_b)}
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (pa[common[i]] - pa[common[j]]) * (pb[common[i]] - pb[common[j]])
            conc += s > 0
            disc += s < 0
    return (conc - disc) / (n * (n - 1) / 2)
