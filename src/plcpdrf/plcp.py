"""PLCP-DRF estimator: the paper's Algorithm 1, end to end."""

from __future__ import annotations

import numpy as np

from .calibrate import LocalizedCalibrator
from .scores import (energy_score, energy_constant, resample, ball_score,
                     weighted_moments, mahalanobis_score)


class PLCP:
    """Proximity-localized conformal prediction on a fitted forest.

    Usage:
        model = PLCP(forest, score="energy").fit(X_tr, Y_tr)
        model.calibrate(X_cal, Y_cal)
        t = model.thresholds(X_test, alpha=0.1)              # per-point
        member = model.score_at(x, Y_candidates) <= t[i]     # set membership
    """

    def __init__(self, forest, score: str = "energy", K_ball: int = 50,
                 random_state: int | None = None,
                 cal_test_mass: str = "candidate"):
        """cal_test_mass is documented in calibrate.py ('candidate' is the
        variant Proposition 1 of the paper proves)."""
        self.forest = forest
        self.score_name = score
        self.K_ball = K_ball
        self.rng = np.random.default_rng(random_state)
        self.cal_test_mass = cal_test_mass
        self._cal: LocalizedCalibrator | None = None
        self._ball_cache: dict = {}

    def _make_calibrator(self, X_cal, V):
        return LocalizedCalibrator(self.forest, X_cal, V,
                                   cal_test_mass=self.cal_test_mass)

    # -- score machinery ---------------------------------------------------------
    def score_at(self, x: np.ndarray, Y_query: np.ndarray) -> np.ndarray:
        """Nonconformity score s(x, y) for a batch of candidate responses."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        w = self.forest.output_weights(x)[0]
        support = self.forest.Y_train_
        keep = w > 0
        sup, ww = support[keep], w[keep]
        if self.score_name == "energy":
            return energy_score(Y_query, sup, ww)
        if self.score_name == "ball":
            key = x.tobytes()
            if key not in self._ball_cache:
                self._ball_cache[key] = resample(sup, ww, self.K_ball, self.rng)
            return ball_score(Y_query, self._ball_cache[key])
        if self.score_name == "mahalanobis":
            mu, Sigma = weighted_moments(sup, ww)
            return mahalanobis_score(Y_query, mu, Sigma)
        raise ValueError(f"unknown score '{self.score_name}'")

    # -- pipeline ------------------------------------------------------------------
    def fit(self, X_tr: np.ndarray, Y_tr: np.ndarray) -> "PLCP":
        self.forest.fit(X_tr, Y_tr)
        return self

    def calibrate(self, X_cal: np.ndarray, Y_cal: np.ndarray) -> "PLCP":
        X_cal = np.asarray(X_cal, dtype=float)
        Y_cal = np.asarray(Y_cal, dtype=float)
        Y_cal = Y_cal if Y_cal.ndim > 1 else Y_cal[:, None]
        V = self._scores_batch(X_cal, Y_cal)
        self._cal = self._make_calibrator(X_cal, V)
        return self

    def _scores_batch(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Vectorized s(X_j, Y_j) for paired batches (fast path for the
        energy score; other scores fall back to the per-point route)."""
        if self.score_name != "energy":
            return np.array([self.score_at(X[j], Y[j][None, :])[0]
                             for j in range(len(X))])
        from .scores import _pairdist
        W = self.forest.output_weights(X)                  # (m, n_tr)
        S = self.forest.Y_train_                           # (n_tr, d)
        D_qs = _pairdist(Y, S)                             # (m, n_tr)
        first = (D_qs * W).sum(axis=1)
        D_ss = _pairdist(S, S)                             # (n_tr, n_tr)
        # 0.5 * w_j^T D_ss w_j for every row j; the matmul form is the
        # same sum in BLAS order (agrees with the einsum form to 2e-15)
        second = 0.5 * ((W @ D_ss) * W).sum(axis=1)
        return first - second

    def thresholds(self, X_test: np.ndarray, alpha: float = 0.1,
                   variant: str = "recalibrated",
                   lam: float | None = None) -> np.ndarray:
        if self._cal is None:
            raise RuntimeError("call calibrate() first")
        lam = self.lam_ if lam is None else lam
        return self._cal.thresholds(X_test, alpha, variant=variant, lam=lam)

    def covers(self, X_test: np.ndarray, Y_test: np.ndarray,
               alpha: float = 0.1, variant: str = "recalibrated",
               lam: float | None = None) -> np.ndarray:
        """Boolean: does the prediction set at X_test[i] contain Y_test[i]?"""
        X_test = np.atleast_2d(np.asarray(X_test, dtype=float))
        Y_test = np.asarray(Y_test, dtype=float)
        Y_test = Y_test if Y_test.ndim > 1 else Y_test[:, None]
        t = self.thresholds(X_test, alpha, variant=variant, lam=lam)
        V_test = self._scores_batch(X_test, Y_test)
        return V_test <= t

    # -- adaptive localization strength -----------------------------------------
    lam_ = 1.0   # default: full localization

    def calibrate_adaptive(self, X_cal, Y_cal, alpha=0.1,
                           lams=(0.0, 0.25, 0.5, 0.75, 1.0),
                           variant="recalibrated", k_smooth=25,
                           random_state=0):
        """Choose localization strength lam on a TUNING half of the
        calibration data (k-NN-smoothed conditional-miscoverage MSE), then
        run the final calibration on the untouched other half with the
        chosen lam. lam depends only on the tuning half, so the marginal
        guarantee of Proposition 1 holds conditionally on it. lam=0
        recovers split conformal on the final half. There is no guarantee
        that the selected lam improves on lam=0: the tuning half is small and
        the final calibration uses only half of the calibration data."""
        X_cal = np.asarray(X_cal, dtype=float)
        Y_cal = np.asarray(Y_cal, dtype=float)
        Y_cal = Y_cal if Y_cal.ndim > 1 else Y_cal[:, None]
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(len(X_cal))
        half = len(X_cal) // 2
        tune, final = perm[:half], perm[half:]
        t_fit, t_ev = tune[: half // 2], tune[half // 2:]
        Vf = self._scores_batch(X_cal[t_fit], Y_cal[t_fit])
        inner = self._make_calibrator(X_cal[t_fit], Vf)
        V_ev = self._scores_batch(X_cal[t_ev], Y_cal[t_ev])
        from .scores import _pairdist
        D_ev = _pairdist(X_cal[t_ev], X_cal[t_ev])
        k = min(k_smooth, len(t_ev) - 1)
        nn = np.argsort(D_ev, axis=1)[:, :k]
        # lexicographic selection: coverage error first; among near-optimal
        # lambdas (within 15% of the best MSE), the smallest sets win. Size is
        # compared lexicographically: first the fraction of unbounded sets
        # (threshold +inf), then the mean of the finite thresholds, a monotone
        # within-score proxy for set size. Averaging the finite thresholds
        # alone would reward a lambda for returning unbounded sets. Coverage-
        # only selection would ignore set size.
        errs, sizes = {}, {}
        for lam in lams:
            th = inner.thresholds(X_cal[t_ev], alpha, variant=variant,
                                  lam=lam)
            cov = (V_ev <= th).astype(float)
            smooth = cov[nn].mean(axis=1)
            errs[lam] = float(np.mean((smooth - (1 - alpha)) ** 2))
            finite = th[np.isfinite(th)]
            sizes[lam] = (float(np.mean(~np.isfinite(th))),
                          float(finite.mean()) if len(finite) else np.inf)
        best_err = min(errs.values())
        admissible = [l for l in lams if errs[l] <= best_err * 1.15 + 1e-12]
        self.lam_ = float(min(admissible, key=lambda l: sizes[l]))
        Vfin = self._scores_batch(X_cal[final], Y_cal[final])
        self._cal = self._make_calibrator(X_cal[final], Vfin)
        return self
