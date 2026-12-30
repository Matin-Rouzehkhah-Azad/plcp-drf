"""Real-data experiments: Mulan multi-target suite.

Data: Mulan MTR collection (Tsoumakas et al.); the targets are the last d
columns, by the Mulan convention. Responses are z-scored per
dataset so volumes are comparable across datasets.

Per (dataset, seed): 60/20/20 train/cal/test split, with the calibration part
capped at 1500 rows and the test part at 400; the same eight methods as the
synthetic study.  Missing covariate values are replaced by column means and
responses are z-scored, both computed on the whole data set before splitting.
Metrics: marginal coverage; worst-slab coverage (delta=0.1, M=500 directions,
slab selected on 25% of the test points and evaluated on the other 75%); the
fraction of test points with an unbounded set; and for d <= 3 the median Monte
Carlo set volume over 50 test points with 3000 draws (standardized units,
unbounded sets truncated to the box).

Usage:
  python experiments/run_real.py --data enb jura --seeds 0 1 2 3 4 \
      --out results/real --arff-dir PATH/TO/arff
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.io import arff

from experiments import baselines as B
from experiments.wsc import wsc_unbiased
from plcpdrf.scores import bounding_box

MULAN_URL = "http://users.auth.gr/espyromi/mtr/mtr-datasets.zip"
TARGET_DIMS = {"enb": 2, "jura": 3, "atp1d": 6, "atp7d": 6, "oes97": 16,
               "oes10": 16, "rf1": 8, "rf2": 8, "scm1d": 16, "scm20d": 16,
               "wq": 14, "andro": 6, "edm": 2, "sf1": 3, "sf2": 3,
               "osales": 12, "slump": 3}
ROW_CAP = 20000


def _find_arff_text(name: str, zip_path: pathlib.Path | None,
                    arff_dir: pathlib.Path | None) -> str:
    """Locate {name}.arff either in a local directory tree (mirror route,
    e.g. a clone of github.com/Vekteur/multi-output-conformal-regression)
    or inside the Mulan collection zip."""
    if arff_dir is not None and arff_dir.exists():
        hits = [p for p in arff_dir.rglob("*.arff")
                if p.stem.lower() == name.lower()]
        if hits:
            return hits[0].read_text(errors="ignore")
    if zip_path is not None and zip_path.exists():
        zf = zipfile.ZipFile(zip_path)
        candidates = [f for f in zf.namelist()
                      if f.lower().endswith(".arff")
                      and pathlib.Path(f).stem.lower() == name.lower()]
        if not candidates:  # some sets ship as nested zips
            inner = [f for f in zf.namelist()
                     if f.lower().endswith(".zip")
                     and name in pathlib.Path(f).stem.lower()]
            if inner:
                zf = zipfile.ZipFile(io.BytesIO(zf.read(inner[0])))
                candidates = [f for f in zf.namelist()
                              if f.lower().endswith(".arff")]
        if candidates:
            return zf.read(candidates[0]).decode("utf-8", errors="ignore")
    raise FileNotFoundError(f"{name}.arff not found (dir={arff_dir}, "
                            f"zip={zip_path})")


def load_mulan(name: str, zip_path: pathlib.Path | None = None,
               arff_dir: pathlib.Path | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y) from a Mulan arff; numeric features only, NaNs imputed by
    column means, Y z-scored."""
    d = TARGET_DIMS[name]
    raw = _find_arff_text(name, zip_path, arff_dir)
    data, meta = arff.loadarff(io.StringIO(raw))
    cols = []
    for nm in meta.names():
        col = data[nm]
        if col.dtype.kind in "fi":
            cols.append(col.astype(float))
        else:  # nominal -> integer codes
            _, codes = np.unique(col, return_inverse=True)
            cols.append(codes.astype(float))
    A = np.column_stack(cols)
    X, Y = A[:, :-d], A[:, -d:]
    # impute NaNs with column means
    for M_ in (X, Y):
        mu = np.nanmean(M_, axis=0)
        idx = np.where(np.isnan(M_))
        M_[idx] = np.take(mu, idx[1])
    if len(X) > ROW_CAP:
        keep = np.random.default_rng(0).choice(len(X), ROW_CAP, replace=False)
        X, Y = X[keep], Y[keep]
    # z-score responses (volumes in standardized units)
    Y = (Y - Y.mean(axis=0)) / np.maximum(Y.std(axis=0), 1e-9)
    return X, Y


def run_cell(name, seed, X, Y, out_dir, alpha=0.10, trees=200):
    tag = f"{name}_s{seed}"
    out_file = out_dir / f"{tag}.json"
    if out_file.exists():
        print(f"  [skip] {tag}")
        return
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n = len(X)
    n_tr = int(0.6 * n)
    n_cal = min(1500, int(0.2 * n))   # cal-x-cal localizer is O(m^2)
    tr = perm[:n_tr]
    ca = perm[n_tr:n_tr + n_cal]
    te = perm[n_tr + n_cal:][:400]    # thresholds are O(m^2) per test point
    d = Y.shape[1]

    methods = B.native_baselines(seed=seed, n_estimators=trees)
    result = {"dataset": name, "seed": seed, "n": int(n), "d": int(d),
              "p": int(X.shape[1]), "alpha": alpha,
              "n_train": int(n_tr), "n_cal": int(n_cal),
              "n_test": int(len(te)), "trees": trees,
              "methods": {}}

    for method in methods:
        t0 = time.time()
        try:
            method.fit(X[tr], Y[tr]).calibrate(X[ca], Y[ca])
            covered = method.covers(X[te], Y[te], alpha)
            entry = {"marginal": float(np.mean(covered)),
                     "wsc": wsc_unbiased(X[te], covered, delta=0.1, M=500,
                                         random_state=seed)}
            if d <= 3 and hasattr(method, "member_fn"):
                lo, hi = bounding_box(Y[ca], margin=0.25)
                U = np.random.default_rng(1234).uniform(
                    lo, hi, size=(3000, d))
                box_vol = float(np.prod(hi - lo))
                vols = []
                for x in X[te][:50]:
                    fn = method.member_fn(x, alpha)
                    vols.append(float(np.mean(fn(U))) * box_vol)
                entry["volume_median"] = float(np.median(vols))
                entry["box_volume"] = box_vol
            if hasattr(method, "lam"):
                entry["lam"] = float(method.lam)
            entry["seconds"] = round(time.time() - t0, 2)
            # unbounded sets: recorded after the timer, no random draws used
            unb = method.unbounded(X[te], alpha)
            entry["unbounded_test"] = float(unb.mean())
            entry["marginal_bounded"] = (float(np.mean(covered[~unb]))
                                         if (~unb).any() else None)
            if "volume_median" in entry:
                entry["unbounded_volume_points"] = float(unb[:50].mean())
            result["methods"][method.name] = entry
            v = entry.get("volume_median")
            print(f"  {tag} {method.name:28s} marg {entry['marginal']:.3f} "
                  f"wsc {entry['wsc']:.3f}"
                  + (f" vol {v:.2f}" if v else "")
                  + f" ({entry['seconds']}s)")
        except Exception as e:
            result["methods"][method.name] = {"error": repr(e)}
            print(f"  {tag} {method.name}: ERROR {e!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True,
                    choices=list(TARGET_DIMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--arff-dir", default=None,
                    help="directory tree containing {name}.arff mirrors")
    ap.add_argument("--trees", type=int, default=200)
    args = ap.parse_args()

    zip_path = pathlib.Path(args.zip) if args.zip else None
    arff_dir = pathlib.Path(args.arff_dir) if args.arff_dir else None
    if zip_path is not None and not zip_path.exists() and arff_dir is None:
        print(f"downloading Mulan collection -> {zip_path}")
        urllib.request.urlretrieve(MULAN_URL, zip_path)

    out = pathlib.Path(args.out)
    for name in args.data:
        X, Y = load_mulan(name, zip_path=zip_path, arff_dir=arff_dir)
        print(f"{name}: n={len(X)}, p={X.shape[1]}, d={Y.shape[1]}")
        for s in args.seeds:
            run_cell(name, s, X, Y, out, trees=args.trees)
    print("DONE")
