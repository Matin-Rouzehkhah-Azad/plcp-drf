"""Diagnostics of the proximity weights (the quantities in Lemma 1 of the paper).

The localizer weight between a test point x and a calibration point X_j is
the tree-averaged in-leaf frequency

    phi(x, X_j) = (1/T) * sum_t  1{X_j in L_t(x)} / |L_t(x) ∩ D_cal| ,

normalized over the calibration points j. The calibrator itself uses the
pooled-set version, which also counts the test point (calibrate.py). Weights
depend on the features only, never on responses or scores.

Diagnostics reported in the paper:
  - ess(W): effective sample size per test point, 1 / sum_j w_j^2
  - mass_radius(W, ...): smallest radius around x holding >= q of the weight
"""

from __future__ import annotations

import numpy as np

from .forest import _leaf_groups


def proximity_weights(forest, X_cal: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Row-stochastic localizer weights, shape (n_test, n_cal).

    Works with any fitted backend exposing leaf_ids(). The reference set
    populating leaves is the calibration set itself.
    """
    X_cal = np.asarray(X_cal, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    cal_leaves = forest.leaf_ids(X_cal)     # (m, T)
    test_leaves = forest.leaf_ids(X_test)   # (q, T)
    m, T = cal_leaves.shape
    q = test_leaves.shape[0]
    W = np.zeros((q, m))
    for t in range(T):
        groups = _leaf_groups(cal_leaves[:, t])
        col = test_leaves[:, t]
        for i, leaf in enumerate(col):
            members = groups.get(int(leaf))
            if members is not None and len(members) > 0:
                W[i, members] += 1.0 / (T * len(members))
    s = W.sum(axis=1, keepdims=True)
    s[s == 0.0] = 1.0
    return W / s


def ess(W: np.ndarray) -> np.ndarray:
    """Effective sample size per test point: 1 / sum_j w_j^2."""
    W = np.asarray(W, dtype=float)
    return 1.0 / np.maximum((W ** 2).sum(axis=1), 1e-300)


def mass_radius(W: np.ndarray, X_cal: np.ndarray, X_test: np.ndarray,
                q: float = 0.9, norm: str = "inf") -> np.ndarray:
    """Smallest radius r(x) such that calibration points within r carry
    at least q of the localizer mass. The empirical face of Lemma 1(i)."""
    W = np.asarray(W, dtype=float)
    X_cal = np.asarray(X_cal, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    out = np.empty(W.shape[0])
    for i in range(W.shape[0]):
        diff = X_cal - X_test[i]
        d = (np.abs(diff).max(axis=1) if norm == "inf"
             else np.linalg.norm(diff, axis=1))
        order = np.argsort(d)
        cum = np.cumsum(W[i, order])
        k = int(np.searchsorted(cum, q, side="left"))
        k = min(k, len(d) - 1)
        out[i] = d[order][k]
    return out
