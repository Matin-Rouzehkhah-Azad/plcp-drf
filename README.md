# plcp-drf

Proximity-localized conformal prediction for multi-output random forests.

The forest is a scikit-learn `RandomForestRegressor` fitted on the multi-output
response with CART splits. Its leaf-incidence weights serve twice: they localize
the calibration, and they define the forest's estimate of the conditional law,
from which the nonconformity scores are computed. The MMD split criterion of
distributional random forests (Cevid et al., 2022) is not implemented.

## Install

Exact reproduction environment (Python 3.13, versions locked in `uv.lock`):

```
uv sync --locked --extra figures
```

The same pins for pip are in `requirements-lock.txt`:

```
pip install --require-hashes -r requirements-lock.txt
pip install --no-deps -e .
```

For use as a library, `pip install -e .` installs numpy, scipy and scikit-learn
at any compatible version. The `figures` extra adds matplotlib, which only the
two figure scripts need.

The committed results were produced with Python 3.13.5, numpy 2.3.0,
scikit-learn 1.7.0 and scipy 1.15.3 on Windows 11. Other scikit-learn versions
can grow different forests from the same seed, so numbers may then differ.

## Unbounded sets

The localized procedure can return an unbounded set at a test point: when the
weight at the test point is large relative to the calibration weights, no finite
threshold satisfies the rank rule, and the threshold is `inf`. This is a
property of the method, not an error. Every result file records how often it
happens (`unbounded_eval`, `unbounded_test`), and reported volumes truncate such
sets to the bounding box.

## Usage

```python
import numpy as np
from plcpdrf import PracticeForest
from plcpdrf.plcp import PLCP

rng = np.random.default_rng(0)
X = rng.uniform(size=(1500, 3))
Y = np.column_stack([X[:, 0], X[:, 1]]) + rng.normal(scale=0.1, size=(1500, 2))

forest = PracticeForest(n_estimators=200, min_samples_leaf=5, random_state=0)
model = PLCP(forest, score="energy", random_state=0)
model.fit(X[:1000], Y[:1000]).calibrate(X[1000:1400], Y[1000:1400])
inside = model.covers(X[1400:], Y[1400:], alpha=0.1)   # one boolean per row
```

## Tests

`pytest` is not required. Each test is a script that prints PASS or FAIL:

| Script (`python tests/<name>.py`) | Checks |
|---|---|
| `test_localizer` | forest weights are nonnegative and sum to one; double-sample trees; concentration as n grows |
| `test_scores` | scores against direct computations; Monte Carlo volume of a known set |
| `test_generators` | the oracle region of every generator has the nominal conditional coverage |
| `test_calibration` | the calibration rule against a brute-force computation on the pooled set |
| `test_marginal_coverage` | marginal coverage, paper and small-leaf configurations |
| `test_baselines` | every method of the study runs and covers in its expected range |

The first three take seconds, the last three about one to three minutes each.

## Reproducing the results

Run from this directory. Each (configuration, seed) pair writes one JSON file,
and a pair whose file exists is skipped. To recompute results, pass another
`--out` directory, as below. Different generators or data sets can run in
parallel.

Synthetic study (Tables 1 and 2, Figure 1; repeat for G1, G2, G3, G4):

```
python experiments/run_synthetic.py --gen G1 --n 2000 --seeds 0 1 2 3 4 5 6 7 8 9 --out output/synthetic
```

Effective sample size against n (Figure 1d):

```
python experiments/ess_scaling.py --gen G1 --n 500 1000 2000 4000 8000 --seeds 0 1 2 --out output/ess_scaling
```

Real data (Tables 2 and 3, Figure 2):

```
python experiments/run_real.py --data enb jura atp1d atp7d rf1 scm20d --seeds 0 1 2 3 4 --out output/real --arff-dir PATH/TO/arff
```

The data are the Mulan multi-target ARFF files, which are not included here.
Pass a local copy with `--arff-dir`, or the original archive with `--zip PATH`;
if no file exists at that path, the script tries to download the archive to it.
Targets are the last d columns. Splits are 60/20/20, with the calibration part
capped at 1500 rows and the test part at 400. Responses are standardized, and
missing covariates are replaced by column means, both on the full data set
before splitting.

Tables, numbers and figures of the paper, from the committed results:

```
python experiments/analysis.py results/synthetic --real results/real --ess results/ess_scaling --emit output
python experiments/make_fig1.py
python experiments/make_fig2.py
```

Everything is written to `output/`:

| File | Content |
|---|---|
| `table1.tex` | Table 1, synthetic study |
| `table3.tex` | Table 2, share of unbounded sets |
| `table2.tex` | Table 3, real data |
| `numbers.tex` | every computed number quoted in the text |
| `claims.json`, `tests.json` | the same numbers with their source, and the p-values |
| `fig1.pdf`, `fig2.pdf` | Figures 1 and 2 |

## Layout

```
src/plcpdrf/    forest.py, localizer.py, scores.py, calibrate.py, plcp.py
experiments/    generators, compared methods, runners, analysis, figures
tests/          test scripts
results/        result files used in the paper: synthetic, real, ess_scaling
```

The field `skipped_external` in the result files names two published methods
(coverforest CV+ and LCP-RF) that are not part of the comparison.

## License

MIT, see `LICENSE`.
