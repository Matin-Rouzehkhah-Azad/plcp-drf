"""Localizer concentration diagnostics as a function of n (paper Figure 1d).

For generator G1 and each (n, seed): draw the data exactly as
run_synthetic.py does (n + n_cal + 400 rows, then 100 evaluation points),
fit both forest modes with 200 trees, and record the median effective
sample size and the median 90%-mass radius of the row-normalized
localizer over the evaluation points. No calibration or coverage is
computed; the JSONs feed make_fig1.py panel (d) and analysis.py.

Checkpoint per (gen, n, seed) in --out; completed cells are skipped.

Usage:
  python experiments/ess_scaling.py --n 500 1000 2000 4000 8000 \
      --seeds 0 1 2 --out results/ess_scaling
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.generators import GENERATORS
from plcpdrf import PracticeForest, TheoryForest
from plcpdrf.calibrate import phi_raw
from plcpdrf.localizer import ess as ess_fn, mass_radius


def run_cell(gen_name: str, n: int, seed: int, out_dir: pathlib.Path,
             trees: int, n_x: int) -> dict:
    tag = f"{gen_name}_n{n}_s{seed}"
    out_file = out_dir / f"{tag}.json"
    if out_file.exists():
        print(f"  [skip] {tag} (checkpoint exists)")
        return json.loads(out_file.read_text())

    gen = GENERATORS[gen_name]()
    rng = np.random.default_rng(seed)
    n_cal = min(2000, max(300, n // 3))          # as in run_synthetic.py
    n_test = 400
    X, Y = gen.sample(n + n_cal + n_test, rng)
    Xtr, Ytr = X[:n], Y[:n]
    Xc = X[n:n + n_cal]
    X_eval = rng.uniform(0.05, 0.95, size=(n_x, gen.p))

    result = {"gen": gen_name, "n": n, "seed": seed, "n_cal": int(n_cal),
              "trees": trees, "n_x": n_x, "modes": {}}
    for mode in ("practice", "theory"):
        t0 = time.time()
        forest = (PracticeForest(n_estimators=trees, random_state=seed)
                  if mode == "practice"
                  else TheoryForest(n_estimators=trees, random_state=seed))
        forest.fit(Xtr, Ytr)
        W = phi_raw(forest, Xc, X_eval)
        s = W.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        Wn = W / s
        e = ess_fn(Wn)
        r = mass_radius(Wn, Xc, X_eval, q=0.9)
        result["modes"][mode] = {
            "ess_median": float(np.median(e)),
            "ess_mean": float(np.mean(e)),
            "r90_median": float(np.median(r)),
            "wmax_median": float(np.median(Wn.max(axis=1))),
            "seconds": round(time.time() - t0, 2),
        }
        print(f"  {tag} {mode:9s} ESS med {np.median(e):7.1f} "
              f"r90 med {np.median(r):.3f} ({result['modes'][mode]['seconds']}s)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="G1", choices=list(GENERATORS))
    ap.add_argument("--n", type=int, nargs="+",
                    default=[500, 1000, 2000, 4000, 8000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/ess_scaling")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--nx", type=int, default=100)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    for n in args.n:
        for s in args.seeds:
            run_cell(args.gen, n, s, out, args.trees, args.nx)
    print("DONE")
