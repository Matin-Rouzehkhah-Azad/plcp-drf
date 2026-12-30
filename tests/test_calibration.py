"""The pooled-set calibrator against a brute-force computation.

Checks, on one fitted forest (paper configuration: n = 2000, m = 666,
200 trees, min_samples_leaf = 5) and on a small-leaf stress forest:

  1. Pooled masses.  For a batch of test points, the delta-corrected masses
     of LocalizedCalibrator._pooled_masses agree with a brute-force
     localizer matrix of the (m+1)-point pooled set built by phi_raw:
     row, own mass, and the strictly-below mass of every calibration row at
     every candidate placement of the test atom (max abs error < 1e-12).
     Every row of the pooled matrix sums to one.
  2. Rank rule vs threshold.  accepts(x, v) evaluated directly at v = V_test
     agrees with V_test <= threshold_recalibrated(x) on every test point
     except boundary ties (none expected for continuous scores).
  3. lam = 0 is split conformal: threshold == V_(need) for every test point.
  4. Conservative placement contains the candidate set: threshold_cons >=
     threshold_cand for every test point.

Run:  python tests/test_calibration.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, ".."))

from plcpdrf import PracticeForest                     # noqa: E402
from plcpdrf.plcp import PLCP                          # noqa: E402
from plcpdrf.calibrate import LocalizedCalibrator, phi_raw   # noqa: E402
from experiments.generators import GENERATORS          # noqa: E402

ALPHA = 0.10
N, N_CAL, N_TEST, TREES = 2000, 666, 400, 200
N_CHECK = 40          # test points for the brute-force comparison


def fit(gen_name, seed, min_samples_leaf, cal_test_mass="candidate"):
    gen = GENERATORS[gen_name]()
    rng = np.random.default_rng(seed)
    X, Y = gen.sample(N + N_CAL + N_TEST, rng)
    Xtr, Ytr = X[:N], Y[:N]
    Xc, Yc = X[N:N + N_CAL], Y[N:N + N_CAL]
    Xte, Yte = X[N + N_CAL:], Y[N + N_CAL:]
    forest = PracticeForest(n_estimators=TREES, min_samples_leaf=min_samples_leaf,
                            random_state=seed)
    model = PLCP(forest, score="energy", random_state=seed,
                 cal_test_mass=cal_test_mass)
    model.fit(Xtr, Ytr).calibrate(Xc, Yc)
    Vte = model._scores_batch(np.asarray(Xte, float), np.asarray(Yte, float))
    return model, Xc, Xte, Vte


def check_pooled_masses(model, Xc, Xte, Vte):
    cal = model._cal
    m, V = cal.m, cal.V
    worst_row = worst_self = worst_below = worst_sum = 0.0
    for q in range(N_CHECK):
        row, self_mass, below = cal._pooled_masses(Xte[q])
        Xp = np.vstack([Xc, Xte[q:q + 1]])
        Phi = phi_raw(model.forest, Xp, Xp)                     # (m+1, m+1)
        worst_sum = max(worst_sum, float(np.abs(Phi.sum(axis=1) - 1.0).max()))
        worst_row = max(worst_row, float(np.abs(Phi[m, :m] - row).max()),
                        float(np.abs(Phi[:m, m] - row).max()))
        worst_self = max(worst_self, abs(float(Phi[m, m]) - self_mass))
        # strictly-below mass of calibration row i over the m calibration
        # atoms only (the test atom is added by the rule, indicator by v)
        Boff = (V[None, :] < V[:, None]).astype(float)
        np.fill_diagonal(Boff, 0.0)
        below_bf = (Phi[:m, :m] * Boff).sum(axis=1)
        worst_below = max(worst_below, float(np.abs(below_bf - below).max()))
        # and with the test atom at three placements
        for v in (float(np.min(V)) - 1.0, float(np.median(V)), float(np.max(V)) + 1.0):
            lt = (V > v).astype(float)
            full_bf = below_bf + Phi[:m, m] * lt
            full = below + row * lt
            worst_below = max(worst_below, float(np.abs(full_bf - full).max()))
        row_below_bf = float(Phi[m, :m][V < Vte[q]].sum())
        row_below = float(row[V < Vte[q]].sum())
        worst_below = max(worst_below, abs(row_below_bf - row_below))
    print(f"  pooled masses vs brute force over {N_CHECK} test points: "
          f"max|row| {worst_row:.2e}  max|own| {worst_self:.2e}  "
          f"max|below| {worst_below:.2e}  max|rowsum-1| {worst_sum:.2e}")
    assert max(worst_row, worst_self, worst_below, worst_sum) < 1e-12


def check_rule_vs_threshold(model, Xte, Vte):
    cal = model._cal
    th = cal.thresholds(Xte, ALPHA, "recalibrated", lam=1.0)
    direct = np.array([cal.accepts(Xte[q], float(Vte[q]), ALPHA, 1.0)
                       for q in range(len(Xte))])
    via = Vte <= th
    dis = int((direct != via).sum())
    print(f"  rule (R) at v = V_test vs V_test <= threshold: "
          f"{dis} disagreements of {len(Xte)}; coverage {via.mean():.4f}")
    assert dis == 0
    return float(via.mean())


def check_split_at_lam0(model, Xte):
    cal = model._cal
    need = int(np.ceil((1 - ALPHA) * (cal.m + 1)))
    th = cal.thresholds(Xte, ALPHA, "recalibrated", lam=0.0)
    target = cal.V_sorted[need - 1] if need <= cal.m else np.inf
    print(f"  lam = 0: max|threshold - V_(need)| = {np.abs(th - target).max():.2e}")
    assert np.all(th == target)


def check_conservative_superset(model, Xc, Xte):
    cal = model._cal
    cons = LocalizedCalibrator(model.forest, Xc, cal.V, cal_test_mass="conservative")
    th_c = cal.thresholds(Xte, ALPHA, "recalibrated", lam=1.0)
    th_k = cons.thresholds(Xte, ALPHA, "recalibrated", lam=1.0)
    n_lt = int((th_k < th_c).sum())
    print(f"  conservative >= candidate threshold: violations {n_lt} of {len(Xte)}; "
          f"strictly larger on {int((th_k > th_c).sum())}")
    assert n_lt == 0


def main():
    seed = 0
    for label, msl in (("paper config (min_samples_leaf=5)", 5),
                       ("stress config (min_samples_leaf=1)", 1)):
        print(f"[{label}] G1 seed {seed}")
        model, Xc, Xte, Vte = fit("G1", seed, msl)
        check_pooled_masses(model, Xc, Xte, Vte)
        check_rule_vs_threshold(model, Xte, Vte)
        check_split_at_lam0(model, Xte)
        check_conservative_superset(model, Xc, Xte)
    print("PASS")


if __name__ == "__main__":
    main()
