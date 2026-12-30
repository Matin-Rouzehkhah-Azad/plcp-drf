"""Forest backends for PLCP-DRF.

Two modes, as in the paper's method section:

- PracticeForest: bootstrapped sklearn forest with a small minimum leaf size
  (5 by default, so trees are not grown to purity), as used in practice. The
  paper claims no theorem on conditional coverage for this mode; the
  concentration of the localizer is measured by the diagnostics in
  `localizer.py`.

- TheoryForest: alpha-regular double-sample forest, the construction
  the paper's Lemma 1 and Theorem 1 address (DRF conditions (P1)-(P5)).
  Native Python implementation on sklearn trees with CART splits on
  (possibly multivariate) responses. It implements the
  forest-construction assumptions (sample splitting, subsampling,
  leaf-size bracket, feature subsampling); it uses sklearn's multi-output
  CART criterion rather than DRF's MMD splitting criterion. The paper's
  theory does not depend on the splitting criterion beyond the forest
  conditions it states. The reference R `drf` package is not used.

Both expose the same interface:
    fit(X, Y)
    leaf_ids(X)      -> (n_points, n_trees) leaf-membership matrix used by
                        the localizer, restricted to VALID trees per point
                        (theory mode: only estimation-half populated trees).
    output_weights(X)-> row-stochastic weights over the training responses,
                        i.e. the DRF-style weighted empirical measure P-hat_x.
    Y_train_         -> responses the output weights point at.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


def _leaf_groups(leaf_col: np.ndarray) -> dict:
    """Map leaf_id -> array of row indices, for one tree's leaf column."""
    order = np.argsort(leaf_col, kind="stable")
    sorted_leaves = leaf_col[order]
    boundaries = np.flatnonzero(np.diff(sorted_leaves)) + 1
    groups = np.split(order, boundaries)
    # g holds original row indices, so the leaf id of the group is read from
    # the original column (leaf_col[g[0]]), not from sorted_leaves.
    return {int(leaf_col[g[0]]): g for g in groups}


class PracticeForest:
    """Default bootstrapped forest (practice mode)."""

    def __init__(self, n_estimators: int = 500, min_samples_leaf: int = 5,
                 max_features: str | int | float = "sqrt",
                 random_state: int | None = None, n_jobs: int = -1):
        self.rf = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.Y_train_: np.ndarray | None = None
        self._train_leaves: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "PracticeForest":
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.rf.fit(X, Y if Y.ndim > 1 else Y.ravel())
        self.Y_train_ = Y if Y.ndim > 1 else Y[:, None]
        self._train_leaves = self.rf.apply(X)  # (n_train, T)
        # cache per-tree leaf groups: output_weights is called per test point
        self._train_groups = [_leaf_groups(self._train_leaves[:, t])
                              for t in range(self._train_leaves.shape[1])]
        return self

    @property
    def n_trees(self) -> int:
        return self.rf.n_estimators

    def leaf_ids(self, X: np.ndarray) -> np.ndarray:
        """(n, T) leaf ids; all trees valid for all points in practice mode."""
        return self.rf.apply(np.asarray(X, dtype=float))

    def output_weights(self, X: np.ndarray) -> np.ndarray:
        """DRF-style weights over training points: average of per-tree
        in-leaf frequencies (Lin-Jeon / QRF weights). Rows sum to 1."""
        test_leaves = self.leaf_ids(X)                        # (q, T)
        n_train = self._train_leaves.shape[0]
        W = np.zeros((test_leaves.shape[0], n_train))
        T = test_leaves.shape[1]
        for t in range(T):
            groups = self._train_groups[t]
            col = test_leaves[:, t]
            for i, leaf in enumerate(col):
                members = groups.get(int(leaf))
                if members is not None and len(members) > 0:
                    W[i, members] += 1.0 / (T * len(members))
        # normalize (a test point can fall in empty leaves)
        s = W.sum(axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        return W / s


class TheoryForest:
    """Alpha-regular double-sample forest (theory mode).

    Construction per tree:
      1. draw a subsample of size s = ceil(n**beta) WITHOUT replacement (P1);
      2. split it in half: structure half fits the tree (splits), estimation
         half populates the leaves (sample splitting, P2);
      3. leaf-size bracket via min_samples_leaf=kappa on the structure half
         (alpha-regularity, P3, enforced on structure points; estimation-half
         occupancy is what the theory then lower-bounds);
      4. feature subsampling (max_features) gives every coordinate positive
         split probability (random-split, P5); symmetry (P4) holds by iid
         subsampling.
    """

    def __init__(self, n_estimators: int = 500, beta: float = 0.7,
                 kappa: int = 5, max_features: str | int | float = "sqrt",
                 random_state: int | None = None):
        self.n_estimators = n_estimators
        self.beta = beta
        self.kappa = kappa
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)
        self.trees_: list[DecisionTreeRegressor] = []
        self.est_idx_: list[np.ndarray] = []   # estimation-half indices per tree
        self.Y_train_: np.ndarray | None = None
        self._X_train: np.ndarray | None = None

    @property
    def n_trees(self) -> int:
        return len(self.trees_)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "TheoryForest":
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.Y_train_ = Y if Y.ndim > 1 else Y[:, None]
        self._X_train = X
        n = X.shape[0]
        s = max(2 * self.kappa + 2, int(np.ceil(n ** self.beta)))
        s = min(s, n)
        self.trees_, self.est_idx_ = [], []
        for _ in range(self.n_estimators):
            sub = self.rng.choice(n, size=s, replace=False)
            half = s // 2
            struct, est = sub[:half], sub[half:]
            tree = DecisionTreeRegressor(
                min_samples_leaf=self.kappa,
                max_features=self.max_features,
                random_state=int(self.rng.integers(2**31 - 1)),
            )
            Ys = self.Y_train_[struct]
            tree.fit(X[struct], Ys if Ys.shape[1] > 1 else Ys.ravel())
            self.trees_.append(tree)
            self.est_idx_.append(est)
        # cache per-tree estimation-half leaf groups
        self._est_groups = [
            _leaf_groups(tree.apply(X[est]))
            for tree, est in zip(self.trees_, self.est_idx_)
        ]
        return self

    def leaf_ids(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.column_stack([t.apply(X) for t in self.trees_])

    def output_weights(self, X: np.ndarray) -> np.ndarray:
        """Double-sample DRF-style weights: leaves populated by ESTIMATION halves
        only (never the structure points that placed the splits)."""
        X = np.asarray(X, dtype=float)
        n_train = self._X_train.shape[0]
        W = np.zeros((X.shape[0], n_train))
        T = len(self.trees_)
        for tree, est, groups in zip(self.trees_, self.est_idx_,
                                     self._est_groups):
            col = tree.apply(X)
            for i, leaf in enumerate(col):
                members = groups.get(int(leaf))
                if members is not None and len(members) > 0:
                    W[i, est[members]] += 1.0 / (T * len(members))
        s = W.sum(axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        return W / s
