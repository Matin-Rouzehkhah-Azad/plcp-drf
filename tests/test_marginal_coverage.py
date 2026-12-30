"""Marginal coverage of the recalibrated method (Proposition 1).

On iid data the recalibrated variant must achieve marginal coverage
>= 1 - alpha, up to Monte Carlo noise, across seeds.

Two configurations are run, both asserted:
  default  min_samples_leaf = 5 (the paper's leaf size)
  stress   min_samples_leaf = 1: tiny leaves, so a large share of the test
           point's leaves hold no calibration point

The naive variant, which has no guarantee, is reported but not asserted.

Run:  python tests/test_marginal_coverage.py [n_seeds]
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from plcpdrf import PracticeForest
from plcpdrf.plcp import PLCP

ALPHA = 0.10
N_TR, N_CAL, N_TEST = 600, 400, 200
SE = float(np.sqrt(ALPHA * (1 - ALPHA) / N_TEST))   # ~0.021
CONFIGS = {"default": dict(min_samples_leaf=5),
           "stress": dict(min_samples_leaf=1)}


def hetero_gen(n, p=4, d=2, seed=0):
    """Heteroscedastic multivariate generator (G1-style)."""
    r = np.random.default_rng(seed)
    X = r.uniform(size=(n, p))
    scale = 0.2 + 1.5 * X[:, 0]
    Y = np.column_stack([
        np.sin(2 * np.pi * X[:, 1]) + scale * r.standard_normal(n),
        X[:, 2] ** 2 + scale * r.standard_normal(n),
    ])
    return X, Y


def one_seed(seed, min_samples_leaf=5):
    X, Y = hetero_gen(N_TR + N_CAL + N_TEST, seed=seed)
    Xtr, Ytr = X[:N_TR], Y[:N_TR]
    Xcal, Ycal = X[N_TR:N_TR + N_CAL], Y[N_TR:N_TR + N_CAL]
    Xte, Yte = X[N_TR + N_CAL:], Y[N_TR + N_CAL:]
    model = PLCP(PracticeForest(n_estimators=100, random_state=seed,
                                min_samples_leaf=min_samples_leaf),
                 score="energy", random_state=seed)
    model.fit(Xtr, Ytr).calibrate(Xcal, Ycal)
    cov_rec = float(model.covers(Xte, Yte, ALPHA, "recalibrated").mean())
    cov_nai = float(model.covers(Xte, Yte, ALPHA, "naive").mean())
    # share of (test point, tree) pairs whose leaf holds no calibration point
    cal = model._cal
    te_leaves = model.forest.leaf_ids(np.asarray(Xte, float))
    empty = float(np.mean([((cal._cal_leaves == te_leaves[q][None, :]).sum(0) == 0).mean()
                           for q in range(len(Xte))]))
    return cov_rec, cov_nai, empty


def run_config(name, n_seeds):
    msl = CONFIGS[name]["min_samples_leaf"]
    print(f"[{name}: min_samples_leaf={msl}]")
    rec, nai, emp = [], [], []
    for s in range(n_seeds):
        r, n, e = one_seed(s, min_samples_leaf=msl)
        rec.append(r); nai.append(n); emp.append(e)
        print(f"  seed {s}: recalibrated {r:.3f}   naive {n:.3f}   empty-leaf share {e:.3f}")
    rec, nai = np.array(rec), np.array(nai)
    # Proposition 1 is a marginal guarantee: it averages over all randomness,
    # including the calibration draw.  So the mean over seeds must reach the
    # target within Monte Carlo error, while a single seed only has to stay
    # within 3 across-seed standard deviations of it.
    mean_floor = 1 - ALPHA - 2 * SE / np.sqrt(len(rec))
    sd_seed = max(float(rec.std(ddof=1)), SE)
    seed_floor = 1 - ALPHA - 3 * sd_seed
    print(f"  recalibrated: mean {rec.mean():.4f} (floor {mean_floor:.4f})  "
          f"min {rec.min():.3f} (alarm {seed_floor:.3f}, across-seed sd {sd_seed:.4f})  "
          f"mean empty-leaf share {np.mean(emp):.3f}")
    print(f"  naive       : mean {nai.mean():.4f}  min {nai.min():.3f}")
    ok = rec.mean() >= mean_floor and (rec >= seed_floor).all()
    print(f"  {name}: {'PASS' if ok else 'FAIL'}")
    return ok, rec.mean(), mean_floor


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    results = {name: run_config(name, n_seeds) for name in CONFIGS}
    failed = [name for name, (ok, _, _) in results.items() if not ok]
    if failed:
        for name in failed:
            _, mean, floor = results[name]
            print(f"FAIL on {name} (mean {mean:.4f} < floor {floor:.4f}"
                  f" or a seed below the alarm)")
        sys.exit(1)
    print("PASS")
