"""Nonconformity scores and Monte Carlo volume.

Pass criteria:
  1. vectorized energy score == brute-force double loop (1e-10);
  2. energy sublevel sets are convex (midpoint check on random pairs);
  3. ball score is 0 exactly at resample points; positive elsewhere;
  4. mahalanobis matches a direct inverse-covariance computation;
  5. volume_mc recovers a known area (disc in 2d) within 3%.

Run:  python tests/test_scores.py
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from plcpdrf.scores import (energy_score, energy_constant, resample,
                            ball_score, weighted_moments, mahalanobis_score,
                            bounding_box, volume_mc)

rng = np.random.default_rng(42)

# --- fixtures: a weighted sample in d=3 -------------------------------------
k, d = 60, 3
support = rng.standard_normal((k, d))
w = rng.uniform(0.1, 1.0, size=k)
w = w / w.sum()
Yq = rng.standard_normal((40, d))

# 1. brute force agreement ----------------------------------------------------
const = energy_constant(support, w)
vec = energy_score(Yq, support, w, const=const)
brute = np.empty(len(Yq))
for a, y in enumerate(Yq):
    s1 = sum(w[i] * np.linalg.norm(support[i] - y) for i in range(k))
    s2 = 0.5 * sum(w[i] * w[j] * np.linalg.norm(support[i] - support[j])
                   for i in range(k) for j in range(k))
    brute[a] = s1 - s2
assert np.max(np.abs(vec - brute)) < 1e-10, "energy score != brute force"
print("  1. energy vs brute force: OK (max diff %.2e)" % np.max(np.abs(vec - brute)))

# 2. convexity of energy sublevel sets ----------------------------------------
pairs = rng.standard_normal((200, 2, d))
sA = energy_score(pairs[:, 0], support, w, const=const)
sB = energy_score(pairs[:, 1], support, w, const=const)
sM = energy_score(0.5 * (pairs[:, 0] + pairs[:, 1]), support, w, const=const)
assert (sM <= np.maximum(sA, sB) + 1e-12).all(), "energy score not convex"
print("  2. energy convexity (midpoint <= max of endpoints): OK")

# 3. ball score zeros at resamples ---------------------------------------------
R = resample(support, w, K=30, rng=rng)
# sqrt-cancellation in the (a+b-2ab) distance formula leaves ~1e-7 residue
assert (ball_score(R, R) < 1e-6).all(), "ball score not ~0 at resamples"
assert (ball_score(Yq + 50.0, R) > 10).all(), "ball score not positive far away"
print("  3. ball score anchors: OK")

# 4. mahalanobis against direct computation ------------------------------------
mu, Sigma = weighted_moments(support, w)
m1 = mahalanobis_score(Yq, mu, Sigma)
Sinv = np.linalg.inv(Sigma)
m2 = np.sqrt(np.einsum("qi,ij,qj->q", Yq - mu, Sinv, Yq - mu))
assert np.max(np.abs(m1 - m2)) < 1e-8, "mahalanobis mismatch"
print("  4. mahalanobis vs direct inverse: OK (max diff %.2e)" % np.max(np.abs(m1 - m2)))

# 5. volume of a known set ------------------------------------------------------
# score = distance to a single centre c in d=2; sublevel at r is a disc.
c = np.array([[0.3, -0.2]])
r = 0.8
disc_fn = lambda U: ball_score(U, c)
lo, hi = np.array([-2.0, -2.0]), np.array([2.0, 2.0])
vol = volume_mc(disc_fn, r, lo, hi, n_mc=200000, rng=np.random.default_rng(7))
true = np.pi * r ** 2
err = abs(vol - true) / true
assert err < 0.03, f"disc volume off by {err:.1%}"
print(f"  5. MC volume of disc: OK ({vol:.4f} vs {true:.4f}, err {err:.1%})")

print("PASS")
