"""Methods compared in the experiments, with a common interface.

Interface every method implements:
    fit(X_tr, Y_tr)                      -> self
    calibrate(X_cal, Y_cal)              -> self   (no-op where not needed)
    covers(X_te, Y_te, alpha)            -> bool array
    member_fn(x, alpha)                  -> callable, set membership at x
    unbounded(X, alpha)                  -> bool array, set equal to R^d?
    name                                 -> str

native_baselines() at the end of the file lists the eight methods of the study.
"""

from __future__ import annotations

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from plcpdrf import PracticeForest, TheoryForest
from plcpdrf.plcp import PLCP
from plcpdrf.scores import _pairdist


# ---------------------------------------------------------------------------
# PLCP-DRF, its ablations, and the global split baseline
# ---------------------------------------------------------------------------
class PLCPMethod:
    """PLCP-DRF (recalibrated) or its naive/global ablations."""

    def __init__(self, score="energy", variant="recalibrated",
                 n_estimators=200, seed=0, forest="practice"):
        """forest='theory' uses the honest subsampled TheoryForest
        (s_n = n^0.7, kappa = 5) at the same tree count; the
        method name then carries the suffix '-theory'."""
        self.name = f"plcp-{score}-{variant}" + ("-theory" if forest == "theory" else "")
        self.variant = variant
        if forest == "theory":
            f = TheoryForest(n_estimators=n_estimators, random_state=seed)
        elif forest == "practice":
            f = PracticeForest(n_estimators=n_estimators, random_state=seed)
        else:
            raise ValueError(f"forest must be 'practice' or 'theory', got {forest!r}")
        self.model = PLCP(f, score=score, random_state=seed)

    def fit(self, X, Y):
        self.model.fit(X, Y)
        return self

    def calibrate(self, Xc, Yc):
        self.model.calibrate(Xc, Yc)
        return self

    def covers(self, Xte, Yte, alpha):
        return self.model.covers(Xte, Yte, alpha, variant=self.variant)

    def member_fn(self, x, alpha):
        """Callable Y-batch -> bool: membership in the set at x (for TRUE
        conditional-coverage evaluation against a generator's oracle)."""
        t = float(self.model.thresholds(np.atleast_2d(x), alpha,
                                        variant=self.variant)[0])
        return lambda Y: self.model.score_at(x, np.atleast_2d(Y)) <= t

    def unbounded(self, X, alpha):
        """Boolean per row of X: is the prediction set all of R^d, i.e. is
        the threshold +inf?"""
        return np.isposinf(self.model.thresholds(np.atleast_2d(X), alpha,
                                                 variant=self.variant))


class PLCPAdaptive:
    """PLCP with tuned localization strength lam (0 = global split,
    1 = full localization), selected on a tuning half of the calibration
    data (see PLCP.calibrate_adaptive)."""

    def __init__(self, score="energy", n_estimators=200, seed=0):
        self.name = f"plcp-{score}-adaptive"
        self.model = PLCP(PracticeForest(n_estimators=n_estimators,
                                         random_state=seed),
                          score=score, random_state=seed)
        self._alpha_used = 0.1

    def fit(self, X, Y):
        self.model.fit(X, Y)
        return self

    def calibrate(self, Xc, Yc):
        self.model.calibrate_adaptive(Xc, Yc, alpha=self._alpha_used)
        return self

    def covers(self, Xte, Yte, alpha):
        return self.model.covers(Xte, Yte, alpha, variant="recalibrated")

    def member_fn(self, x, alpha):
        t = float(self.model.thresholds(np.atleast_2d(x), alpha,
                                        variant="recalibrated")[0])
        return lambda Y: self.model.score_at(x, np.atleast_2d(Y)) <= t

    def unbounded(self, X, alpha):
        """Boolean per row of X: is the prediction set all of R^d, i.e. is
        the threshold +inf?"""
        return np.isposinf(self.model.thresholds(np.atleast_2d(X), alpha,
                                                 variant="recalibrated"))

    @property
    def lam(self):
        return self.model.lam_


class GlobalSplit:
    """Global split conformal with the SAME score family as ours: the
    localization ablation. Threshold = ceil((1-alpha)(m+1))/m empirical
    quantile of calibration scores (exact finite-sample marginal)."""

    def __init__(self, score="energy", n_estimators=200, seed=0):
        self.name = f"global-split-{score}"
        self.model = PLCP(PracticeForest(n_estimators=n_estimators,
                                         random_state=seed),
                          score=score, random_state=seed)
        self.t_hat = None

    def fit(self, X, Y):
        self.model.fit(X, Y)
        return self

    def calibrate(self, Xc, Yc):
        Yc = np.asarray(Yc, dtype=float)
        Yc = Yc if Yc.ndim > 1 else Yc[:, None]
        V = self.model._scores_batch(np.asarray(Xc, dtype=float), Yc)
        self._V = np.sort(V)
        return self

    def covers(self, Xte, Yte, alpha):
        t = self._threshold(alpha)
        Yte = np.asarray(Yte, dtype=float)
        Yte = Yte if Yte.ndim > 1 else Yte[:, None]
        Vte = self.model._scores_batch(np.atleast_2d(np.asarray(Xte, float)), Yte)
        return Vte <= t

    def _threshold(self, alpha):
        m = len(self._V)
        k = int(np.ceil((1 - alpha) * (m + 1)))
        return self._V[k - 1] if k <= m else np.inf

    def member_fn(self, x, alpha):
        t = self._threshold(alpha)
        return lambda Y: self.model.score_at(x, np.atleast_2d(Y)) <= t

    def unbounded(self, X, alpha):
        return np.full(len(np.atleast_2d(X)),
                       bool(np.isposinf(self._threshold(alpha))))


# ---------------------------------------------------------------------------
# Forest-native interval baselines
# ---------------------------------------------------------------------------
class QRFRectangle:
    """Per-coordinate weighted-quantile intervals from the forest weights
    (Meinshausen-style), Bonferroni-combined across coordinates for a joint
    rectangle. No conformal correction: coverage is whatever the forest's
    conditional-CDF estimate earns."""

    def __init__(self, n_estimators=200, seed=0):
        self.name = "qrf-rectangle"
        self.forest = PracticeForest(n_estimators=n_estimators,
                                     random_state=seed)

    def fit(self, X, Y):
        self.forest.fit(X, Y)
        return self

    def calibrate(self, Xc, Yc):
        return self

    def covers(self, Xte, Yte, alpha):
        Xte = np.atleast_2d(np.asarray(Xte, dtype=float))
        Yte = np.asarray(Yte, dtype=float)
        Yte = Yte if Yte.ndim > 1 else Yte[:, None]
        d = Yte.shape[1]
        a = alpha / d                              # Bonferroni
        W = self.forest.output_weights(Xte)        # (q, n_tr)
        out = np.empty(len(Xte), dtype=bool)
        for i in range(len(Xte)):
            lo, hi = self._rect(W[i], a)
            out[i] = ((Yte[i] >= lo) & (Yte[i] <= hi)).all()
        return out

    def _rect(self, w, a):
        S = self.forest.Y_train_
        d = S.shape[1]
        lo = np.empty(d); hi = np.empty(d)
        for j in range(d):
            order = np.argsort(S[:, j])
            cum = np.cumsum(w[order])
            lo[j] = S[order][int((cum < a / 2).sum())][j]
            hi_idx = min(int((cum < 1 - a / 2).sum()), len(order) - 1)
            hi[j] = S[order][hi_idx][j]
        return lo, hi

    def member_fn(self, x, alpha):
        d = self.forest.Y_train_.shape[1]
        w = self.forest.output_weights(np.atleast_2d(x))[0]
        lo, hi = self._rect(w, alpha / d)
        return lambda Y: ((np.atleast_2d(Y) >= lo) &
                          (np.atleast_2d(Y) <= hi)).all(axis=1)

    def unbounded(self, X, alpha):
        return np.zeros(len(np.atleast_2d(X)), dtype=bool)


class OOBInterval:
    """Zhang-et-al-style out-of-bag error intervals: constant width from the
    OOB error quantiles, centered at the forest prediction. Scalar-response
    concept; extended per-coordinate with Bonferroni for d>1."""

    def __init__(self, n_estimators=200, seed=0):
        self.name = "oob-interval"
        self.forest = PracticeForest(n_estimators=n_estimators,
                                     random_state=seed)
        self._resid = None

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        Y2 = Y if Y.ndim > 1 else Y[:, None]
        self.forest.fit(X, Y)
        # Proxy, not true OOB: we take leave-self-out forest-weighted
        # residuals.  With leaf-incidence weights, deleting the self weight
        # approximates an out-of-bag prediction but does not reproduce it,
        # because the remaining weight still comes from in-bag trees.  The
        # paper's Table 1 caption states this.
        W = self.forest.output_weights(X)
        np.fill_diagonal(W, 0.0)
        s = W.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        pred = (W / s) @ self.forest.Y_train_
        self._resid = Y2 - pred
        return self

    def calibrate(self, Xc, Yc):
        return self

    def covers(self, Xte, Yte, alpha):
        Xte = np.atleast_2d(np.asarray(Xte, dtype=float))
        Yte = np.asarray(Yte, dtype=float)
        Yte = Yte if Yte.ndim > 1 else Yte[:, None]
        d = Yte.shape[1]
        a = alpha / d
        lo = np.quantile(self._resid, a / 2, axis=0)
        hi = np.quantile(self._resid, 1 - a / 2, axis=0)
        W = self.forest.output_weights(Xte)
        pred = W @ self.forest.Y_train_
        return ((Yte >= pred + lo) & (Yte <= pred + hi)).all(axis=1)

    def member_fn(self, x, alpha):
        d = self.forest.Y_train_.shape[1]
        a = alpha / d
        lo = np.quantile(self._resid, a / 2, axis=0)
        hi = np.quantile(self._resid, 1 - a / 2, axis=0)
        pred = (self.forest.output_weights(np.atleast_2d(x))
                @ self.forest.Y_train_)[0]
        return lambda Y: ((np.atleast_2d(Y) >= pred + lo) &
                          (np.atleast_2d(Y) <= pred + hi)).all(axis=1)

    def unbounded(self, X, alpha):
        return np.zeros(len(np.atleast_2d(X)), dtype=bool)


def native_baselines(seed=0, n_estimators=200):
    return [
        PLCPAdaptive("energy", n_estimators=n_estimators, seed=seed),
        PLCPMethod("energy", "recalibrated", n_estimators=n_estimators, seed=seed),
        PLCPMethod("energy", "recalibrated", n_estimators=n_estimators, seed=seed,
                   forest="theory"),
        PLCPMethod("energy", "naive", n_estimators=n_estimators, seed=seed),
        PLCPMethod("ball", "recalibrated", n_estimators=n_estimators, seed=seed),
        GlobalSplit("energy", n_estimators=n_estimators, seed=seed),
        QRFRectangle(n_estimators=n_estimators, seed=seed),
        OOBInterval(n_estimators=n_estimators, seed=seed),
    ]
