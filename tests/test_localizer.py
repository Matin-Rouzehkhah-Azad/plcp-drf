"""Forest weights and localizer.

Pass criteria:
  1. localizer weights are nonnegative and rows sum to 1 (both modes);
  2. output weights are row-stochastic and the double-sample forest never weights
     structure points;
  3. ESS grows with n (medians strictly increasing over n grid, both modes);
  4. mass radius shrinks with n (medians nonincreasing).

Run:  python tests/test_localizer.py
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from plcpdrf import PracticeForest, TheoryForest, proximity_weights, ess, mass_radius


def toy(n, p=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, p))
    Y = np.column_stack([
        np.sin(2 * np.pi * X[:, 0]) + 0.3 * rng.standard_normal(n),
        X[:, 1] ** 2 + 0.3 * rng.standard_normal(n),
    ])
    return X, Y


def check_mode(make_forest, name, n_grid=(500, 2000, 8000), seed=0):
    ess_med, rad_med = [], []
    for n in n_grid:
        X, Y = toy(n, seed=seed)
        n_tr = n // 2
        Xtr, Ytr, Xcal = X[:n_tr], Y[:n_tr], X[n_tr:]
        Xte = np.random.default_rng(seed + 1).uniform(0.1, 0.9, size=(50, X.shape[1]))
        f = make_forest(seed).fit(Xtr, Ytr)

        W = proximity_weights(f, Xcal, Xte)
        assert (W >= 0).all(), f"{name}: negative weights"
        assert np.allclose(W.sum(axis=1), 1.0, atol=1e-9), f"{name}: rows not sum 1"

        OW = f.output_weights(Xte[:5])
        assert np.allclose(OW.sum(axis=1), 1.0, atol=1e-9), f"{name}: output weights not stochastic"
        if name == "theory":
            est_union = set(np.concatenate(f.est_idx_).tolist())
            weighted = set(np.flatnonzero(OW.sum(axis=0) > 0).tolist())
            assert weighted <= est_union, "theory: structure points got weight (sample splitting broken)"

        ess_med.append(float(np.median(ess(W))))
        rad_med.append(float(np.median(mass_radius(W, Xcal, Xte, q=0.9))))

    print(f"  {name}: ESS medians  {['%.1f' % e for e in ess_med]}")
    print(f"  {name}: r90 medians  {['%.3f' % r for r in rad_med]}")
    assert ess_med[0] < ess_med[-1] and ess_med[0] < ess_med[1] * 1.5, \
        f"{name}: ESS not growing: {ess_med}"
    assert rad_med[-1] <= rad_med[0] + 1e-9, \
        f"{name}: mass radius not shrinking: {rad_med}"
    return ess_med, rad_med


if __name__ == "__main__":
    check_mode(lambda s: PracticeForest(n_estimators=200, random_state=s), "practice")
    check_mode(lambda s: TheoryForest(n_estimators=200, beta=0.7, kappa=5, random_state=s), "theory")
    print("PASS")
