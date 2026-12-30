"""Every method of the study runs and covers as expected.

On G1, the marginal coverage of every method must fall in a wide window: above
the nominal level minus noise for the conformal methods, loose bounds for the
forest intervals without a guarantee.

Run:  python tests/test_baselines.py [n_seeds]
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from experiments.generators import G1LocationScale
from experiments.baselines import native_baselines

ALPHA = 0.10
N_TR, N_CAL, N_TEST = 600, 400, 200


def run_seed(method, seed):
    gen = G1LocationScale()
    rng = np.random.default_rng(seed)
    X, Y = gen.sample(N_TR + N_CAL + N_TEST, rng)
    Xtr, Ytr = X[:N_TR], Y[:N_TR]
    Xc, Yc = X[N_TR:N_TR + N_CAL], Y[N_TR:N_TR + N_CAL]
    Xte, Yte = X[N_TR + N_CAL:], Y[N_TR + N_CAL:]
    method.fit(Xtr, Ytr).calibrate(Xc, Yc)
    return float(method.covers(Xte, Yte, ALPHA).mean())


# expected marginal-coverage windows on G1 (loose)
WINDOWS = {
    "plcp-energy-recalibrated": (0.86, 1.00),   # guaranteed >= 0.9 marginally
    "plcp-energy-naive":        (0.80, 1.00),
    "plcp-ball-recalibrated":   (0.86, 1.00),
    "global-split-energy":      (0.86, 1.00),   # guaranteed >= 0.9 marginally
    "qrf-rectangle":            (0.75, 1.00),   # no guarantee; Bonferroni high
    "oob-interval":             (0.75, 1.00),   # no guarantee
}

if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ok = True
    for method in native_baselines(seed=0):
        covs = [run_seed(method, s) for s in range(n_seeds)]
        mean = float(np.mean(covs))
        lo, hi = WINDOWS.get(method.name, (0.70, 1.00))
        status = "OK" if lo <= mean <= hi else "FAIL"
        print(f"  {method.name:28s} mean coverage {mean:.3f} "
              f"(window {lo:.2f}-{hi:.2f}) {status}")
        ok &= (lo <= mean <= hi)
    assert ok, "a method is outside its window"
    print("PASS")
