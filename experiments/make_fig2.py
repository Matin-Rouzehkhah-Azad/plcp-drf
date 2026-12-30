"""Figure 2 of the paper, built from result JSONs only.

Panels:
  (a) worst-slab coverage on all six data sets, four methods
  (b) median set volume on the two data sets with d <= 3, normalized to the
      largest method on that data set, absolute values printed in the bars

Every number is read from results/real. Nothing is hard coded.  Volumes
truncate unbounded sets to the evaluation box.  The figure is drawn at its
printed size.

Usage:
  python experiments/make_fig2.py --real results/real --out output
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8,
                     "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5})
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from experiments.analysis import (DATASET_NAME, DATASETS, LABEL, load_real,
                                  series)

SHOWN = [
    ("plcp-energy-recalibrated", "#0072B2"),
    ("plcp-ball-recalibrated", "#CC79A7"),
    ("global-split-energy", "#D55E00"),
    ("qrf-rectangle", "#E69F00"),
]
VOL_SETS = ["enb", "jura"]


def panel_wsc(ax, real):
    width = 0.2
    x = np.arange(len(DATASETS))
    for k, (m, color) in enumerate(SHOWN):
        mean, err = [], []
        for ds in DATASETS:
            v = series(real[ds], m, "wsc")
            mean.append(v.mean())
            err.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
        ax.bar(x + (k - 1.5) * width, mean, width, color=color, label=LABEL[m],
               yerr=err, ecolor="0.35", capsize=2, error_kw={"lw": .8})
    ax.axhline(0.9, color="gray", lw=.9, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(["\n".join(DATASET_NAME[ds]) +
                        f"\n(d={real[ds][0]['d']})" for ds in DATASETS])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("worst-slab coverage")
    ax.set_title("(a) worst-slab coverage")


def panel_vol(ax, real):
    width = 0.2
    x = np.arange(len(VOL_SETS))
    scale = {}
    for ds in VOL_SETS:
        scale[ds] = max(series(real[ds], m, "volume_median").mean()
                        for m, _ in SHOWN)
    for k, (m, color) in enumerate(SHOWN):
        vals, abs_vals = [], []
        for ds in VOL_SETS:
            v = series(real[ds], m, "volume_median").mean()
            abs_vals.append(v)
            vals.append(v / scale[ds])
        pos = x + (k - 1.5) * width
        ax.bar(pos, vals, width, color=color)
        for xi, rel, av in zip(pos, vals, abs_vals):
            ax.text(xi, rel / 2, f"{av:.2f}" if av < 10 else f"{av:.1f}",
                    ha="center", va="center", fontsize=7, rotation=90,
                    color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(["\n".join(DATASET_NAME[ds]) +
                        f"\n(d={real[ds][0]['d']})" for ds in VOL_SETS])
    ax.set_ylabel("median volume / largest method")
    ax.set_title("(b) set volume")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="results/real")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    real = load_real(pathlib.Path(args.real))
    missing = [ds for ds in DATASETS if ds not in real]
    if missing:
        raise SystemExit(f"missing data sets in {args.real}: {missing}")

    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0),
                            gridspec_kw={"width_ratios": [1.85, 1.0]})
    panel_wsc(axs[0], real)
    panel_vol(axs[1], real)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               columnspacing=1.0, handletextpad=.4, handlelength=1.2)
    fig.tight_layout(rect=(0, .07, 1, 1))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig2.pdf")
    print(f"wrote {out / 'fig2.pdf'} from {args.real}")
