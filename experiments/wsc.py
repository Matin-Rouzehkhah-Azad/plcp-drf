"""Worst-slab coverage (Cauchois, Gupta, Duchi, JMLR 22(81), eq. 24),
with the debiased split estimator popularized by Sesia's `chr` package:
the worst slab is FOUND on one part of the test data and its coverage is
EVALUATED on the rest, so selection bias doesn't masquerade as failure.
"""

from __future__ import annotations

import numpy as np


def _wsc_single(X, covered, delta, M, rng):
    """Worst slab found on (X, covered): returns (v, a, b, coverage)."""
    n, p = X.shape
    best = (None, None, None, 1.0)
    for _ in range(M):
        v = rng.standard_normal(p)
        v /= np.linalg.norm(v)
        z = X @ v
        order = np.argsort(z)
        z_s, c_s = z[order], covered[order].astype(float)
        csum = np.concatenate([[0.0], np.cumsum(c_s)])
        min_pts = max(int(np.ceil(delta * n)), 2)
        # the search is restricted to windows of the minimum length min_pts,
        # vectorized; longer windows are not searched
        cov = (csum[min_pts:] - csum[:-min_pts]) / min_pts
        lo = int(np.argmin(cov))
        if cov[lo] < best[3]:
            best = (v, z_s[lo], z_s[lo + min_pts - 1], float(cov[lo]))
    return best


def wsc_unbiased(X, covered, delta=0.1, M=1000, test_frac=0.75,
                 random_state=0):
    """Debiased worst-slab coverage: slab selected on a (1-test_frac)
    split, coverage evaluated on the held-out test_frac split."""
    X = np.asarray(X, dtype=float)
    covered = np.asarray(covered).astype(bool)
    rng = np.random.default_rng(random_state)
    n = len(X)
    perm = rng.permutation(n)
    n_sel = int(np.floor((1 - test_frac) * n))
    sel, ev = perm[:n_sel], perm[n_sel:]
    v, a, b, _ = _wsc_single(X[sel], covered[sel], delta, M, rng)
    if v is None:
        return float(covered.mean())
    z = X[ev] @ v
    mask = (z >= a) & (z <= b)
    if mask.sum() < 2:
        return float(covered[ev].mean())
    return float(covered[ev][mask].mean())
