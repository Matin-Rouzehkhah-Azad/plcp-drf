"""Synthetic experiments with a known conditional law.

Per (generator, n, seed): fit + calibrate every method, then record
  - marginal coverage on a held-out test set;
  - TRUE conditional coverage at N_X random test points (MC against the
    generator's known conditional law): mean and worst-decile;
  - median set volume relative to the oracle set, by Monte Carlo in a
    bounding box.  An unbounded set (threshold +inf) is truncated to the box
    in vol_ratio_median and enters vol_ratio_median_ext as +inf;
  - the fraction of unbounded sets over the evaluation points and over the
    test points, and coverage restricted to the bounded sets;
  - localizer diagnostics (ESS, 90% mass radius) for the PLCP methods;
  - wall-clock per method.

Results checkpoint as one JSON per (gen, n, seed) in --out; completed cells
are skipped on rerun, so an interrupted run resumes.

Usage:
  python experiments/run_synthetic.py --gen G1 --n 2000 --seeds 0 1 2 \
      --out results/synthetic [--nx 100] [--nmc 2000] [--trees 200] [--alpha 0.1]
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
from experiments import baselines as B
from plcpdrf.calibrate import phi_raw
from plcpdrf.localizer import ess as ess_fn, mass_radius


def run_cell(gen_name: str, n: int, seed: int, out_dir: pathlib.Path,
             alpha: float, n_x: int, n_mc: int, trees: int) -> dict:
    tag = f"{gen_name}_n{n}_s{seed}"
    out_file = out_dir / f"{tag}.json"
    if out_file.exists():
        print(f"  [skip] {tag} (checkpoint exists)")
        return json.loads(out_file.read_text())

    gen = GENERATORS[gen_name]()
    rng = np.random.default_rng(seed)
    # cal size capped: the cal-x-cal localizer matrix is O(m^2) memory;
    # m=2000 keeps it ~32MB while localization quality saturates well below
    n_cal = min(2000, max(300, n // 3))
    n_test = 400
    n_vol = 1500                       # Monte Carlo draws per set volume
    box_margin = 0.25                  # of the train+cal response range
    x_range = (0.05, 0.95)             # evaluation points: uniform here
    X, Y = gen.sample(n + n_cal + n_test, rng)
    Xtr, Ytr = X[:n], Y[:n]
    Xc, Yc = X[n:n + n_cal], Y[n:n + n_cal]
    Xte, Yte = X[n + n_cal:], Y[n + n_cal:]
    X_eval = rng.uniform(*x_range, size=(n_x, gen.p))   # cond-cov points

    methods = B.native_baselines(seed=seed, n_estimators=trees)

    result = {"gen": gen_name, "n": n, "seed": seed, "alpha": alpha,
              "n_x": n_x, "n_mc": n_mc, "n_cal": n_cal, "n_test": n_test,
              "n_vol": n_vol, "box_margin": box_margin,
              "x_range": list(x_range), "trees": trees,
              "methods": {}}

    # bounding box for volume MC (shared by all methods + oracle)
    Y_all = np.vstack([Ytr, Yc])
    box_lo = Y_all.min(axis=0) - box_margin * (Y_all.max(axis=0) - Y_all.min(axis=0))
    box_hi = Y_all.max(axis=0) + box_margin * (Y_all.max(axis=0) - Y_all.min(axis=0))
    box_vol = float(np.prod(box_hi - box_lo))
    U_by_point = [np.random.default_rng(9_000 + i).uniform(
        box_lo, box_hi, size=(n_vol, Y_all.shape[1])) for i in range(n_x)]
    # oracle volume per eval point (denominator for relative volume)
    vol_oracle = np.array([
        max(float(np.mean(gen.oracle_membership(X_eval[i], U_by_point[i],
                                                alpha))) * box_vol, 1e-12)
        for i in range(n_x)])

    for method in methods:
        t0 = time.time()
        try:
            method.fit(Xtr, Ytr).calibrate(Xc, Yc)
            marg = float(method.covers(Xte, Yte, alpha).mean())
            entry = {"marginal": marg,
                     "seconds": None}
            if hasattr(method, "member_fn"):
                cond = np.empty(n_x)
                volr = np.empty(n_x)
                for i, x in enumerate(X_eval):
                    fn = method.member_fn(x, alpha)
                    draws = gen.sample_conditional(
                        x, n_mc, np.random.default_rng(7_000 + i))
                    cond[i] = float(np.mean(fn(draws)))
                    vol_m = float(np.mean(fn(U_by_point[i]))) * box_vol
                    volr[i] = vol_m / vol_oracle[i]
                entry.update({
                    "cond_mean": float(cond.mean()),
                    "cond_worst_decile": float(np.quantile(cond, 0.10)),
                    "cond_all": cond.round(4).tolist(),
                    "vol_ratio_median": float(np.median(volr)),
                })
            entry["seconds"] = round(time.time() - t0, 2)
            # unbounded sets: recorded after the timer, no random draws used
            unb_x = method.unbounded(X_eval, alpha)
            unb_te = method.unbounded(Xte, alpha)
            cov_te = method.covers(Xte, Yte, alpha)
            volr_ext = np.where(unb_x, np.inf, volr)
            med_ext = float(np.median(volr_ext))
            entry.update({
                "unbounded_eval": float(unb_x.mean()),
                "unbounded_test": float(unb_te.mean()),
                "marginal_bounded": (float(cov_te[~unb_te].mean())
                                     if (~unb_te).any() else None),
                "cond_mean_bounded": (float(cond[~unb_x].mean())
                                      if (~unb_x).any() else None),
                "vol_ratio_median_ext": (med_ext if np.isfinite(med_ext)
                                         else None),
                "unbounded_all": unb_x.astype(int).tolist(),
                "vol_ratio_all": np.round(volr, 4).tolist(),
            })
            if hasattr(method, "lam"):
                entry["lam"] = float(method.lam)
            # localizer diagnostics for our methods
            if hasattr(method, "model") and method.name.startswith("plcp"):
                W = phi_raw(method.model.forest, Xc, X_eval)
                s = W.sum(axis=1, keepdims=True); s[s == 0] = 1.0
                Wn = W / s
                entry["ess_median"] = float(np.median(ess_fn(Wn)))
                entry["r90_median"] = float(np.median(
                    mass_radius(Wn, Xc, X_eval, q=0.9)))
            result["methods"][method.name] = entry
            cm = entry.get("cond_mean")
            wd = entry.get("cond_worst_decile")
            vr = entry.get("vol_ratio_median")
            print(f"  {tag} {method.name:28s} marg {marg:.3f} "
                  f"cond {cm:.3f} worst10 {wd:.3f} vol x{vr:.2f} "
                  f"({entry['seconds']}s)" if cm is not None else
                  f"  {tag} {method.name:28s} marg {marg:.3f} "
                  f"(marginal only) ({entry['seconds']}s)")
        except Exception as e:                              # record it and go on
            result["methods"][method.name] = {"error": repr(e)}
            print(f"  {tag} {method.name}: ERROR {e!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=list(GENERATORS))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="results/synthetic")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--nx", type=int, default=100)
    ap.add_argument("--nmc", type=int, default=2000)
    ap.add_argument("--trees", type=int, default=200)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    for s in args.seeds:
        run_cell(args.gen, args.n, s, out, args.alpha,
                 args.nx, args.nmc, args.trees)
    print("DONE")
