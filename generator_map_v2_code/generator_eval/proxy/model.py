"""Shared linear scorer: P(A beats B) = sigmoid(T * (s(A) - s(B))). No intercept, so A/B swap is exact."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .thresholds import C_GRID


class LinearPref:
    kind = "linear"

    def __init__(self, C=0.01, n_pca=128, seed=0, col_w=None):
        self.C, self.n_pca, self.seed, self.col_w = C, n_pca, seed, col_w
        self.T = 1.0

    def _z(self, X):
        z = (X - self.mu) / self.sd
        if self.col_w is not None:
            z = z * self.col_w
        return self.pca.transform(z)

    def fit_pre(self, X, used):
        """Standardise and project, fitted on the clips in `used` only."""
        self.mu, self.sd = X[used].mean(0), X[used].std(0) + 1e-6
        z = (X[used] - self.mu) / self.sd
        if self.col_w is not None:
            z = z * self.col_w
        self.pca = PCA(min(self.n_pca, len(used) - 1, X.shape[1]), random_state=self.seed).fit(z)
        return self

    def fit(self, X, ia, ib, p, w):
        """X: clip-view features. ia, ib: rows of X. p: target P(A wins). w: pair weights."""
        self.fit_pre(X, np.unique(np.concatenate([ia, ib])))
        Z = self._z(X)
        D = Z[ia] - Z[ib]
        x = np.vstack([D, D])
        y = np.r_[np.ones(len(D)), np.zeros(len(D))]
        sw = np.r_[w * p, w * (1 - p)]
        keep = sw > 0
        m = LogisticRegression(C=self.C, fit_intercept=False, max_iter=2000)
        self.coef = m.fit(x[keep], y[keep], sample_weight=sw[keep]).coef_.ravel()
        return self

    def score(self, X):
        return self._z(X) @ self.coef

    def prob(self, xa, xb):
        return expit(self.T * (self.score(xa) - self.score(xb)))


def _nll(delta, p, w, t):
    q = np.clip(expit(t * delta), 1e-6, 1 - 1e-6)
    return -(w * (p * np.log(q) + (1 - p) * np.log(1 - q))).sum()


def fit_cv(X, ia, ib, p, w, groups, C_grid=C_GRID, n_pca=128, folds=5, seed=0, col_w=None, n_jobs=None):
    """Sentence-grouped CV. Scaler and PCA are refitted inside every fold. Each candidate C is independent
    of the others, so the grid runs on a thread pool. Returns (best C, out-of-fold score differences for it)."""
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        raise ValueError(f"need at least 3 sentences to cross-validate, got {n_groups}")
    folds = min(folds, n_groups)

    def one_C(C):
        oof = np.zeros(len(ia))
        for tr, te in GroupKFold(folds).split(ia, groups=groups):
            m = LinearPref(C, n_pca, seed, col_w).fit(X, ia[tr], ib[tr], p[tr], w[tr])
            oof[te] = m.score(X[ia[te]]) - m.score(X[ib[te]])
        return C, oof, _nll(oof, p, w, fit_temperature(oof, p, w))

    with ThreadPoolExecutor(max_workers=n_jobs or len(C_grid)) as ex:
        best = min(ex.map(one_C, C_grid), key=lambda r: r[2])
    return best[0], best[1]


def fit_temperature(delta, p, w):
    """Calibrate on out-of-fold score differences only."""
    ts = np.exp(np.linspace(-3, 3, 121))
    def nll(t):
        q = np.clip(expit(t * delta), 1e-6, 1 - 1e-6)
        return -(w * (p * np.log(q) + (1 - p) * np.log(1 - q))).sum()
    return float(min(ts, key=nll))


def fit_alpha(mean_delta, human_cmos):
    """Line through the origin: predicted CMOS = alpha * mean score difference."""
    x, y = np.asarray(mean_delta, float), np.asarray(human_cmos, float)
    return float((x @ y) / (x @ x + 1e-12))


def save_model(m, path, extras: dict | None = None):
    """Everything needed to score: scaler, projection, coefficients/weights, T, a kind tag (linear/mlp)
    so load_model knows which to rebuild, and any extras (alpha, DSP percentiles)."""
    pre = m.pre if m.kind == "mlp" else m
    base = dict(kind=m.kind, col_w=np.ones_like(pre.mu) if pre.col_w is None else pre.col_w,
                mu=pre.mu, sd=pre.sd, pmean=pre.pca.mean_, pcomp=pre.pca.components_, T=m.T)
    if m.kind == "mlp":
        base.update({f"net_{k}": v.detach().cpu().numpy() for k, v in m.net.state_dict().items()})
    else:
        base["coef"] = m.coef
    np.savez(path, **base, **{f"x_{k}": np.asarray(v) for k, v in (extras or {}).items()})


def load_model(path):
    """Returns (model ready to score/prob, extras dict). kind (saved by save_model) picks LinearPref or MLPPref."""
    z = np.load(path)
    extras = {k[2:]: z[k] for k in z.files if k.startswith("x_")}
    pre = LinearPref()
    pre.mu, pre.sd, pre.col_w = z["mu"], z["sd"], z["col_w"]
    pre.pca = SimpleNamespace(transform=lambda a, mean=z["pmean"], comp=z["pcomp"]: (a - mean) @ comp.T)
    kind = str(z["kind"]) if "kind" in z.files else "linear"
    if kind != "mlp":
        pre.coef, pre.T = z["coef"], float(z["T"])
        return pre, extras

    state = {k[4:]: torch.tensor(z[k]) for k in z.files if k.startswith("net_")}
    net = MLPPref(state["f.0.weight"].shape[1], state["f.0.weight"].shape[0])
    net.load_state_dict(state)
    net.eval()

    def score(Xn):
        with torch.no_grad():
            return net.f(torch.tensor(pre._z(Xn), dtype=torch.float32)).squeeze(-1).numpy()
    m = SimpleNamespace(score=score, T=float(z["T"]), kind="mlp")
    m.prob = lambda xa, xb: expit(m.T * (score(xa) - score(xb)))
    return m, extras


class MLPPref(nn.Module):
    """SPEC 7.2: one shared f, so f(A) - f(B) is antisymmetric and the A/B swap is exact."""
    def __init__(self, d, h=256, drop=0.3):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 1, bias=False))

    def forward(self, a, b):
        return (self.f(a) - self.f(b)).squeeze(-1)


def fit_mlp(X, ia, ib, p, w, groups, n_pca=128, epochs=100, patience=10, bs=512, seed=0, dev_share=0.2):
    """Standardise + PCA as in LinearPref, then MLPPref with AdamW and early stopping on a
    sentence-grouped dev set. T is fitted on that dev set. Returns an object with score/prob/T."""
    pre = LinearPref(n_pca=n_pca, seed=seed).fit_pre(X, np.unique(np.concatenate([ia, ib])))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    is_dev = np.isin(groups, ids[:max(1, int(len(ids) * dev_share))])
    Z = torch.tensor(pre._z(X), dtype=torch.float32, device=dev)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    ia_t, ib_t = torch.tensor(ia, device=dev), torch.tensor(ib, device=dev)
    p_t, w_t = t(p), t(w)
    net = MLPPref(Z.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    tr, va = np.flatnonzero(~is_dev), np.flatnonzero(is_dev)
    loss = lambda i: F.binary_cross_entropy_with_logits(net(Z[ia_t[i]], Z[ib_t[i]]), p_t[i], weight=w_t[i])
    best, bad, state = np.inf, 0, None
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // bs)):
            opt.zero_grad(); loss(torch.tensor(b, device=dev)).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss(torch.tensor(va, device=dev)))
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()

    def score(Xn):
        with torch.no_grad():
            return net.f(torch.tensor(pre._z(Xn), dtype=torch.float32, device=dev)).squeeze(-1).cpu().numpy()
    m = SimpleNamespace(score=score, T=1.0, pre=pre, net=net, kind="mlp")
    m.T = fit_temperature(score(X[ia[va]]) - score(X[ib[va]]), p[va], w[va])
    m.prob = lambda xa, xb: expit(m.T * (score(xa) - score(xb)))
    return m
