"""Synthetic generators and the conditional-coverage estimator.

The oracle (1-alpha)-HPD region of each generator, evaluated by the
conditional_coverage estimator on independent draws, must have coverage
0.90 +/- tolerance at every test point.

  - G1/G3/G4: analytic chi-square regions -> tolerance 0.010 (pure MC noise,
    10k draws => 3*SE ~ 0.009).
  - G2: density threshold itself is set by MC on a separate sample ->
    tolerance 0.015 (two-sample noise).

Run:  python tests/test_generators.py
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from experiments.generators import (G1LocationScale, G2MultimodalSwitch,
                                    G3DependenceRotation, G4SharpTransition,
                                    conditional_coverage)

ALPHA = 0.10
N_MC = 10000
N_POINTS = 20

if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    specs = [
        (G1LocationScale(), 0.010),
        (G3DependenceRotation(), 0.010),
        (G4SharpTransition(), 0.010),
        (G2MultimodalSwitch(), 0.015),
    ]
    for gen, tol in specs:
        worst = 0.0
        for j in range(N_POINTS):
            x = rng.uniform(size=gen.p)
            cov = conditional_coverage(
                lambda Y: gen.oracle_membership(x, Y, ALPHA),
                gen, x, n_mc=N_MC,
                rng=np.random.default_rng(10_000 + j))
            worst = max(worst, abs(cov - (1 - ALPHA)))
        status = "OK" if worst <= tol else "FAIL"
        print(f"  {gen.name}: worst |cov - 0.90| = {worst:.4f} "
              f"(tol {tol}) {status}")
        assert worst <= tol, f"{gen.name} oracle coverage off by {worst:.4f}"
    print("PASS")
