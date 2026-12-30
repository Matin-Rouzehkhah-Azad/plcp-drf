"""Localized conformal calibration on the pooled feature set.

Localizer.  For the pooled set P = {X_1, ..., X_m, x} (m calibration points
plus one test point) and a forest with trees t = 1..T,

    H(x, x') = (1/T) * sum_t 1{x' in L_t(x)} / |L_t(x) ∩ P|,

so every row of the (m+1) x (m+1) localizer matrix sums to one, H(x, x) is the
own-leaf mass of x, and H is a function of the unordered pooled set (it is
unchanged by relabeling the m+1 points).  This is the condition on the
localizer in Theorem 2.1 of Guan (2023, Biometrika).  Counting calibration
points only in the occupancy would violate it.

Rank rule.  Let need = ceil((1 - alpha)(m + 1)).  For a candidate test score
v define, on the pooled set with the test score placed at v,

    c_i(v)    = row-i mass strictly below V_i            (i = 1..m),
    c_test(v) = test-row mass strictly below v.

The candidate v is accepted iff

    #{i <= m : c_i(v) < c_test(v)} + 1 <= need.                       (R)

This is Guan's Lemma 3.1 (split version): the smallest level alpha-tilde(v)
whose localized quantiles cover at least need of the m+1 pooled scores is the
need-th smallest of {c_1(v), ..., c_m(v), c_test(v)}, and v is accepted iff
c_test(v) does not exceed it.  Since H is a function of the unordered pooled
set and the score function is fixed, (c_1(v), ..., c_m(v), c_test(v))
evaluated at v = V_test is exchangeable, so the rank of c_test is at most
need with probability at least need/(m+1) >= 1 - alpha.

c_test(v) is nondecreasing and every c_i(v) is nonincreasing in v, so the
accepted set is an initial segment of the real line.  ``threshold_recalibrated``
returns the supremum of that segment (its closure is (-inf, threshold]) and
``PLCP.covers`` tests V_test <= threshold; the closure can only add a null
set of boundary points.

Blending.  For lam in [0, 1] the localizer is lam * H + (1 - lam) * U with U
the uniform localizer on the pooled set (every entry 1/(m+1)), again a
function of the unordered pooled set.  lam = 0 recovers split conformal
exactly: the threshold is V_(need).

cal_test_mass (placement of the test atom in the calibration rows):
  "candidate"    rule (R) as stated: the test atom sits at v.  This is the
                 variant Proposition 1 of the paper proves.
  "conservative" the test atom is counted below every V_i (placed at -inf in
                 the calibration rows).  Then c_i is replaced by an upper
                 bound that does not depend on v, the accepted set contains
                 the "candidate" set (hence is also valid), and the rule
                 collapses to c_test(v) <= alpha-tilde with alpha-tilde the
                 need-th smallest of the m bounds.

naive variant: plain weighted (1 - alpha)-quantile of the test row over the
calibration scores; no finite-sample guarantee (Guan 2023, Props. 2.4-2.5).
It uses the pooled-set row without the test atom.
"""

from __future__ import annotations

import numpy as np

from .forest import _leaf_groups


def phi_raw(forest, X_ref: np.ndarray, X_query: np.ndarray) -> np.ndarray:
    """Unnormalized localizer mass phi(query, ref): tree-averaged in-leaf
    frequency, occupancy-normalized by |leaf ∩ ref|.  Shape (n_query, n_ref).
    With X_query == X_ref this is the localizer matrix of the set X_ref, and
    every row sums to one."""
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    ref_leaves = forest.leaf_ids(X_ref)
    query_leaves = forest.leaf_ids(X_query)
    nq, T = query_leaves.shape
    W = np.zeros((nq, X_ref.shape[0]))
    for t in range(T):
        groups = _leaf_groups(ref_leaves[:, t])
        col = query_leaves[:, t]
        for i, leaf in enumerate(col):
            members = groups.get(int(leaf))
            if members is not None and len(members) > 0:
                W[i, members] += 1.0 / (T * len(members))
    return W


class LocalizedCalibrator:
    """Per-test-point localized thresholds from calibration scores."""

    def __init__(self, forest, X_cal: np.ndarray, V_cal: np.ndarray,
                 cal_test_mass: str = "candidate"):
        if cal_test_mass not in ("candidate", "conservative"):
            raise ValueError("cal_test_mass must be 'candidate' or "
                             f"'conservative', got {cal_test_mass!r}")
        self.forest = forest
        self.cal_test_mass = cal_test_mass
        self.X_cal = np.asarray(X_cal, dtype=float)
        self.V = np.asarray(V_cal, dtype=float)
        self.m = len(self.V)
        self.order = np.argsort(self.V, kind="stable")
        self.V_sorted = self.V[self.order]
        # localizer matrix of the calibration set alone; every row sums to 1
        self.Phi_cc = phi_raw(forest, self.X_cal, self.X_cal)      # (m, m)
        self._Phi_off = self.Phi_cc.copy()
        np.fill_diagonal(self._Phi_off, 0.0)
        # strict-below indicator B[i,k] = 1{V_k < V_i}, shared by all tests
        self._B = (self.V[None, :] < self.V[:, None])
        # calibration-only quantities that the pooled construction corrects
        self._below0 = (self._Phi_off * self._B).sum(axis=1)       # (m,)
        self._ranks = self._B.sum(axis=1).astype(float)             # (m,)
        # per-tree leaf structures
        self._cal_leaves = forest.leaf_ids(self.X_cal)             # (m, T)
        self.T = int(self._cal_leaves.shape[1])
        self._groups = [_leaf_groups(self._cal_leaves[:, t])
                        for t in range(self.T)]
        # nb[i, t] = number of leaf-mates j != i of i in tree t with V_j < V_i
        nb = np.zeros((self.m, self.T))
        for t, groups in enumerate(self._groups):
            for M in groups.values():
                if len(M) > 1:
                    nb[M, t] = self._B[np.ix_(M, M)].sum(axis=1)
        self._nb = nb
        # indices k in {0, ..., m} whose open interval (V_(k), V_(k+1)) is
        # nonempty (V_(0) = -inf, V_(m+1) = +inf); the rank rule is constant
        # on each such interval
        Vs = self.V_sorted
        inner = [k for k in range(1, self.m) if Vs[k - 1] < Vs[k]]
        self._gaps = np.array([0] + inner + [self.m], dtype=int)

    # -- pooled-set masses for one test point --------------------------------------
    def _pooled_masses(self, x: np.ndarray, t_leaves: np.ndarray | None = None):
        """Localizer masses on the pooled set {X_1..X_m, x}.

        Returns (row, self_mass, below) where
          row[i]    = H(x, X_i) = H(X_i, x)   (occupancy is symmetric),
          self_mass = H(x, x),
          below[i]  = row-i mass strictly below V_i over the m calibration
                      atoms, i.e. c_i(v) minus the test atom's contribution.
        row.sum() + self_mass == 1 and below[i] + row[i] + (own mass of i)
        + (row-i mass at or above V_i) == 1 for every i.
        t_leaves (the T leaf ids of x) may be passed to avoid a per-point
        forest.leaf_ids call.
        """
        if t_leaves is None:
            x = np.atleast_2d(np.asarray(x, dtype=float))
            t_leaves = self.forest.leaf_ids(x)[0]                   # (T,)
        match = self._cal_leaves == t_leaves[None, :]              # (m, T)
        k = match.sum(axis=0).astype(float)                        # (T,)
        w = 1.0 / (self.T * (k + 1.0))                              # (T,)
        row = match @ w                                             # (m,)
        self_mass = float(w.sum())
        # joining the leaf lowers every mate's per-mate mass from 1/(T k) to
        # 1/(T (k+1)); the difference is 1/(T k (k+1)) per mate below V_i
        d = np.where(k > 0, 1.0 / (self.T * np.maximum(k, 1.0) * (k + 1.0)), 0.0)
        below = self._below0 - (match * self._nb) @ d
        return row, self_mass, below

    def localizer_row(self, x: np.ndarray) -> np.ndarray:
        """Test row of the pooled-set localizer restricted to the calibration
        points and renormalized to sum to one (for diagnostics)."""
        row, _, _ = self._pooled_masses(x)
        s = row.sum()
        return row / s if s > 0 else np.full(self.m, 1.0 / self.m)

    # -- rank rule (R) ------------------------------------------------------------------
    def _count(self, row_below: float, n_below: int, lt: np.ndarray,
               row: np.ndarray, below: np.ndarray, lam: float) -> int:
        """#{i <= m : c_i < c_test} for a candidate with test-row localized
        mass ``row_below`` strictly below it, ``n_below`` calibration scores
        strictly below it, and calibration-row indicators ``lt`` (1 where the
        test atom counts as strictly below V_i)."""
        if self.cal_test_mass == "conservative":
            lt = np.ones(self.m)
        c_cal = (lam * (below + row * lt)
                 + (1.0 - lam) * (self._ranks + lt) / (self.m + 1))
        c_test = lam * row_below + (1.0 - lam) * n_below / (self.m + 1)
        return int((c_cal < c_test).sum())

    def accepts(self, x: np.ndarray, v: float, alpha: float,
                lam: float = 1.0) -> bool:
        """Rule (R) evaluated directly at the candidate score v (no threshold
        search).  Differs from V_test <= threshold only on the boundary point
        of the accepted segment."""
        need = int(np.ceil((1.0 - alpha) * (self.m + 1)))
        row, _, below = self._pooled_masses(x)
        lt_v = (self.V > v).astype(float)          # test atom at v below V_i
        n_below = int((self.V < v).sum())
        cnt = self._count(float(row[self.V < v].sum()), n_below, lt_v,
                          row, below, lam)
        return cnt + 1 <= need

    # -- variants -------------------------------------------------------------------
    def threshold_recalibrated(self, x: np.ndarray, alpha: float,
                               lam: float = 1.0,
                               t_leaves: np.ndarray | None = None) -> float:
        """Supremum of the accepted set of rule (R) at localization strength
        lam (lam = 1 full proximity localization, lam = 0 split conformal)."""
        need = int(np.ceil((1.0 - alpha) * (self.m + 1)))
        if need > self.m:
            return np.inf
        row, _, below = self._pooled_masses(x, t_leaves)
        row_cum = np.concatenate([[0.0], np.cumsum(row[self.order])])   # (m+1,)
        gaps = self._gaps

        def count_at(k: int) -> int:
            # candidate v in the open interval (V_(k), V_(k+1)): exactly k
            # calibration scores lie below v, and the test atom is below V_i
            # iff at least k calibration scores are below V_i
            lt = (self._ranks >= k).astype(float)
            return self._count(float(row_cum[k]), k, lt, row, below, lam)

        # count_at is nondecreasing along gaps and count_at(0) == 0 <= need-1,
        # so binary search for the last interval that rule (R) accepts
        lo, hi = 0, len(gaps) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_at(int(gaps[mid])) + 1 <= need:
                lo = mid
            else:
                hi = mid - 1
        k_star = int(gaps[lo])
        return float(self.V_sorted[k_star]) if k_star < self.m else np.inf

    def threshold_naive(self, x: np.ndarray, alpha: float,
                        lam: float = 1.0,
                        t_leaves: np.ndarray | None = None) -> float:
        """Pure weighted quantile of the test row over calibration scores,
        no test atom (ablation).  lam blends toward the uniform quantile."""
        row, _, _ = self._pooled_masses(x, t_leaves)
        total = row.sum()
        if total <= 0:
            return np.inf
        cum_loc = np.cumsum(row[self.order]) / total
        cum_uni = np.arange(1, self.m + 1) / self.m
        cum = lam * cum_loc + (1.0 - lam) * cum_uni
        idx = int((cum < (1.0 - alpha)).sum())
        return float(self.V_sorted[idx]) if idx < self.m else np.inf

    def thresholds(self, X_test: np.ndarray, alpha: float,
                   variant: str = "recalibrated",
                   lam: float = 1.0) -> np.ndarray:
        X_test = np.atleast_2d(np.asarray(X_test, dtype=float))
        fn = (self.threshold_recalibrated if variant == "recalibrated"
              else self.threshold_naive)
        leaves = self.forest.leaf_ids(X_test)                       # (n, T)
        return np.array([fn(X_test[q], alpha, lam=lam, t_leaves=leaves[q])
                         for q in range(len(X_test))])
