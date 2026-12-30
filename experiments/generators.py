"""Synthetic generators G1 to G4 with a known conditional law.

Every generator knows its own conditional law P(Y | X = x), so TRUE
conditional coverage of any prediction set is measurable by Monte Carlo:

    cov(x) = mean over draws Y ~ P(.|x) of 1{Y in C(x)}.

API per generator:
    sample(n, rng)                -> (X, Y) training-style draws
    sample_conditional(x, k, rng) -> k draws from P(Y | X = x)
    oracle_membership(x, Y, alpha)-> bool array: is Y inside the ORACLE
                                     (1-alpha)-HPD region at x?  Analytic
                                     for the Gaussian generators (chi2
                                     ellipsoids); density-threshold MC for
                                     the mixture (G2).

X ~ U[0,1]^p throughout. Response dimension d=2 by default (d=3,5 variants
for G1/G3 via the `d` argument where supported).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
class G1LocationScale:
    """Heteroscedastic Gaussian location-scale. Diagonal covariance whose
    scale rises sharply in x0: the canonical failure case for globally
    calibrated sets."""

    name = "G1"

    def __init__(self, p: int = 5, d: int = 2):
        self.p, self.d = p, d

    def _mean(self, X):
        X = np.atleast_2d(X)
        cols = [np.sin(2 * np.pi * X[:, 0]),
                X[:, 1 % self.p] ** 2]
        while len(cols) < self.d:
            j = len(cols)
            cols.append(np.cos(2 * np.pi * X[:, j % self.p]))
        return np.column_stack(cols[: self.d])

    def _scale(self, X):
        X = np.atleast_2d(X)
        base = 0.2 + 1.5 * X[:, 0]
        return np.repeat(base[:, None], self.d, axis=1)

    def sample(self, n, rng):
        X = rng.uniform(size=(n, self.p))
        Y = self._mean(X) + self._scale(X) * rng.standard_normal((n, self.d))
        return X, Y

    def sample_conditional(self, x, k, rng):
        x = np.atleast_2d(x)
        mu, sc = self._mean(x)[0], self._scale(x)[0]
        return mu + sc * rng.standard_normal((k, self.d))

    def oracle_membership(self, x, Y, alpha):
        x = np.atleast_2d(x)
        mu, sc = self._mean(x)[0], self._scale(x)[0]
        q = stats.chi2.ppf(1 - alpha, df=self.d)
        z2 = (((np.atleast_2d(Y) - mu) / sc) ** 2).sum(axis=1)
        return z2 <= q


# ---------------------------------------------------------------------------
class G2MultimodalSwitch:
    """Two-component Gaussian mixture whose mixing weight and separation
    vary with x. Oracle HPD regions are non-convex where separation is
    large: quantifies the convexity cost of the energy score."""

    name = "G2"

    def __init__(self, p: int = 5, d: int = 2, sigma: float = 0.25):
        self.p, self.d, self.sigma = p, d, sigma

    def _params(self, x):
        x = np.atleast_2d(x)[0]
        pi = 0.3 + 0.4 * x[1 % self.p]                  # mixing weight
        sep = 0.5 + 3.0 * x[0]                          # separation
        mu1 = np.full(self.d, -0.5 * sep)
        mu2 = np.full(self.d, +0.5 * sep)
        mu1[0] += np.sin(2 * np.pi * x[2 % self.p])
        mu2[0] += np.sin(2 * np.pi * x[2 % self.p])
        return pi, mu1, mu2

    def sample(self, n, rng):
        X = rng.uniform(size=(n, self.p))
        Y = np.empty((n, self.d))
        for i in range(n):
            Y[i] = self.sample_conditional(X[i], 1, rng)[0]
        return X, Y

    def sample_conditional(self, x, k, rng):
        pi, mu1, mu2 = self._params(x)
        pick = rng.uniform(size=k) < pi
        Y = np.where(pick[:, None], mu1, mu2) + \
            self.sigma * rng.standard_normal((k, self.d))
        return Y

    def log_density(self, x, Y):
        pi, mu1, mu2 = self._params(x)
        Y = np.atleast_2d(Y)
        l1 = stats.multivariate_normal.logpdf(Y, mu1, self.sigma ** 2 * np.eye(self.d))
        l2 = stats.multivariate_normal.logpdf(Y, mu2, self.sigma ** 2 * np.eye(self.d))
        return np.logaddexp(np.log(pi) + l1, np.log1p(-pi) + l2)

    def oracle_membership(self, x, Y, alpha, n_mc=20000, rng=None):
        """HPD region via a density threshold set on an INDEPENDENT MC
        sample (no analytic form for mixture HPD)."""
        rng = rng or np.random.default_rng(123)
        ref = self.sample_conditional(x, n_mc, rng)
        thr = np.quantile(self.log_density(x, ref), alpha)
        return self.log_density(x, Y) >= thr


# ---------------------------------------------------------------------------
class G3DependenceRotation:
    """Fixed margins, x-varying correlation: pure dependence heterogeneity,
    invisible to per-coordinate methods (d=2)."""

    name = "G3"

    def __init__(self, p: int = 5, scale: float = 0.4):
        self.p, self.d, self.scale = p, 2, scale

    def _cov(self, x):
        x = np.atleast_2d(x)[0]
        rho = 0.9 * (2 * x[0] - 1)
        C = self.scale ** 2 * np.array([[1.0, rho], [rho, 1.0]])
        return C

    def _mean(self, x):
        x = np.atleast_2d(x)[0]
        return np.array([np.sin(2 * np.pi * x[1 % self.p]),
                         x[2 % self.p] ** 2])

    def sample(self, n, rng):
        X = rng.uniform(size=(n, self.p))
        Y = np.empty((n, 2))
        for i in range(n):
            Y[i] = rng.multivariate_normal(self._mean(X[i]), self._cov(X[i]))
        return X, Y

    def sample_conditional(self, x, k, rng):
        return rng.multivariate_normal(self._mean(x), self._cov(x), size=k)

    def oracle_membership(self, x, Y, alpha):
        mu, C = self._mean(x), self._cov(x)
        q = stats.chi2.ppf(1 - alpha, df=2)
        Z = np.atleast_2d(Y) - mu
        m2 = np.einsum("qi,ij,qj->q", Z, np.linalg.inv(C), Z)
        return m2 <= q


# ---------------------------------------------------------------------------
class G4SharpTransition:
    """Near-discontinuous conditional law: mean and scale jump at x0 = 0.5.
    Stress test of the smoothness assumption on the conditional law."""

    name = "G4"

    def __init__(self, p: int = 5, d: int = 2):
        self.p, self.d = p, d

    def _mean(self, X):
        X = np.atleast_2d(X)
        jump = (X[:, 0] > 0.5).astype(float)
        cols = [np.sin(2 * np.pi * X[:, 1 % self.p]) + 2.0 * jump,
                X[:, 2 % self.p] ** 2 - 1.0 * jump]
        while len(cols) < self.d:
            cols.append(np.cos(2 * np.pi * X[:, len(cols) % self.p]))
        return np.column_stack(cols[: self.d])

    def _scale(self, X):
        X = np.atleast_2d(X)
        base = np.where(X[:, 0] > 0.5, 1.2, 0.2)
        return np.repeat(base[:, None], self.d, axis=1)

    sample = G1LocationScale.sample
    sample_conditional = G1LocationScale.sample_conditional
    oracle_membership = G1LocationScale.oracle_membership


GENERATORS = {g.name: g for g in
              (G1LocationScale, G2MultimodalSwitch,
               G3DependenceRotation, G4SharpTransition)}


# ---------------------------------------------------------------------------
def conditional_coverage(membership_fn, gen, x, n_mc: int = 10000,
                         rng=None) -> float:
    """TRUE conditional coverage of an arbitrary set at x: MC over the
    generator's known conditional law. membership_fn(Y) -> bool array."""
    rng = rng or np.random.default_rng(0)
    draws = gen.sample_conditional(x, n_mc, rng)
    return float(np.mean(membership_fn(draws)))
