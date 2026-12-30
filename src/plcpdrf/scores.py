"""Nonconformity scores for distributional (weighted-sample) predictions.

All scores are computable directly from the forest's weighted empirical
measure P-hat_x = sum_i w_i * delta_{Y_i}; nothing here fits an auxiliary
generative model (paper Section 3.3).

  - energy_score:   paper eq. (3); its sublevel sets are convex.
  - ball_score:     PCP-style min-distance to weighted resamples; non-convex
                    union-of-balls sets.
  - mahalanobis_score: ellipsoids from the weighted local moments (ablation).

Set tooling: `in_set` thresholds any score; `volume_mc` estimates set volume
by Monte Carlo over a bounding box.
"""

from __future__ import annotations

import numpy as np


def _pairdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix, shape (len(A), len(B)). Pure numpy."""
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.atleast_2d(np.asarray(B, dtype=float))
    aa = (A * A).sum(axis=1)[:, None]
    bb = (B * B).sum(axis=1)[None, :]
    sq = np.maximum(aa + bb - 2.0 * A @ B.T, 0.0)
    return np.sqrt(sq)


def energy_constant(support: np.ndarray, w: np.ndarray) -> float:
    """The y-independent term 0.5 * sum_{i,j} w_i w_j ||Y_i - Y_j||.
    Compute once per test point x (paper: kappa(x))."""
    w = np.asarray(w, dtype=float)
    D = _pairdist(support, support)
    return 0.5 * float(w @ D @ w)


def energy_score(Y_query: np.ndarray, support: np.ndarray, w: np.ndarray,
                 const: float | None = None) -> np.ndarray:
    """Energy score of each query point against the weighted sample.

    s(y) = sum_i w_i ||Y_i - y||  -  0.5 sum_{i,j} w_i w_j ||Y_i - Y_j||.

    Strictly proper (Gneiting-Raftery 2007); equals the squared MMD to
    delta_y under the distance kernel (Sejdinovic et al. 2013, Thm 22).
    """
    w = np.asarray(w, dtype=float)
    if const is None:
        const = energy_constant(support, w)
    D = _pairdist(Y_query, support)          # (q, k)
    return D @ w - const


def resample(support: np.ndarray, w: np.ndarray, K: int,
             rng: np.random.Generator) -> np.ndarray:
    """K weighted draws (with replacement) from the weighted sample."""
    support = np.atleast_2d(np.asarray(support, dtype=float))
    w = np.asarray(w, dtype=float)
    idx = rng.choice(len(w), size=K, replace=True, p=w / w.sum())
    return support[idx]


def ball_score(Y_query: np.ndarray, resamples: np.ndarray) -> np.ndarray:
    """PCP-style score: distance to the nearest of K resampled points.
    Sublevel sets are unions of balls around the resamples (non-convex)."""
    return _pairdist(Y_query, resamples).min(axis=1)


def weighted_moments(support: np.ndarray, w: np.ndarray,
                     ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and (ridged) covariance of the weighted sample."""
    support = np.atleast_2d(np.asarray(support, dtype=float))
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    mu = w @ support
    Z = support - mu
    Sigma = (Z * w[:, None]).T @ Z
    Sigma += ridge * np.trace(Sigma) / max(Sigma.shape[0], 1) * np.eye(Sigma.shape[0])
    return mu, Sigma


def mahalanobis_score(Y_query: np.ndarray, mu: np.ndarray,
                      Sigma: np.ndarray) -> np.ndarray:
    """Mahalanobis distance to the weighted local mean (ellipsoidal sets)."""
    Y_query = np.atleast_2d(np.asarray(Y_query, dtype=float))
    L = np.linalg.cholesky(Sigma)
    Z = np.linalg.solve(L, (Y_query - mu).T).T
    return np.sqrt((Z * Z).sum(axis=1))


def in_set(score_values: np.ndarray, t_hat: float) -> np.ndarray:
    """Boolean membership: score <= threshold."""
    return np.asarray(score_values) <= t_hat


def bounding_box(support: np.ndarray, margin: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box around the support, inflated by `margin` of the range."""
    support = np.atleast_2d(np.asarray(support, dtype=float))
    lo, hi = support.min(axis=0), support.max(axis=0)
    pad = margin * np.maximum(hi - lo, 1e-12)
    return lo - pad, hi + pad


def volume_mc(score_fn, t_hat: float, lo: np.ndarray, hi: np.ndarray,
              n_mc: int = 20000, rng: np.random.Generator | None = None) -> float:
    """Monte Carlo volume of {y : score_fn(y) <= t_hat} inside [lo, hi]."""
    rng = rng or np.random.default_rng(0)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    U = rng.uniform(lo, hi, size=(n_mc, len(lo)))
    frac = float(np.mean(np.asarray(score_fn(U)) <= t_hat))
    return frac * float(np.prod(hi - lo))
