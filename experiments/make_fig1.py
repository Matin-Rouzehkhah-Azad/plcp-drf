"""Figure 1 of the paper, built from result JSONs only.

Panels:
  (a) varying noise: worst-decile conditional coverage against median volume
      ratio
  (b) two modes: the same view
  (c) abrupt change: per-seed median volume ratios, global calibration against
      the recalibrated localized set
  (d) varying noise: median effective calibration sample size against n, both
      forests

Every number is read from results/synthetic and results/ess_scaling.
Nothing is hard coded.  Volume ratios are per-run medians with unbounded sets
truncated to the evaluation box.  The figure is drawn at its printed size.

Usage:
  python experiments/make_fig1.py --synth results/synthetic \
      --ess results/ess_scaling --out output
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

from experiments.analysis import LABEL, load, load_ess, series

# Wong colorblind-safe palette; the recalibrated energy set on the two forests
# shares a hue and is separated by marker shape.
STYLE = {
    "plcp-energy-recalibrated": ("#0072B2", "o"),
    "plcp-energy-recalibrated-theory": ("#0072B2", "^"),
    "plcp-energy-naive": ("#56B4E9", "o"),
    "plcp-energy-adaptive": ("#009E73", "D"),
    "plcp-ball-recalibrated": ("#CC79A7", "s"),
    "global-split-energy": ("#D55E00", "s"),
    "qrf-rectangle": ("#E69F00", "v"),
    "oob-interval": ("#000000", "P"),
}
ORDER = list(STYLE)


def panel_scatter(ax, runs, title):
    for m in ORDER:
        cov = series(runs, m, "cond_worst_decile")
        vol = series(runs, m, "vol_ratio_median")
        if len(cov) == 0 or len(vol) == 0:
            continue
        color, marker = STYLE[m]
        ax.scatter(vol.mean(), cov.mean(), color=color, marker=marker, s=34,
                   zorder=3, edgecolor="white", linewidth=.5, label=LABEL[m])
    ax.axhline(0.9, color="gray", lw=.8, ls=":")
    ax.axvline(1.0, color="gray", lw=.8, ls=":")
    ax.set_xlabel("median volume / oracle volume")
    ax.set_ylabel("worst-decile coverage")
    ax.set_title(title)


def panel_g4(ax, runs):
    pairs = [("global-split-energy", 0), ("plcp-energy-recalibrated", 1)]
    for m, x0 in pairs:
        v = series(runs, m, "vol_ratio_median")
        color, marker = STYLE[m]
        jitter = np.linspace(-.09, .09, len(v))
        ax.scatter(x0 + jitter, v, color=color, marker=marker, s=26,
                   edgecolor="white", linewidth=.4)
    ax.axhline(1.0, color="gray", lw=.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(-.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Global energy", "Localized energy,\nrecalibrated"])
    ax.set_ylabel("median volume / oracle volume")
    ax.set_title("(c) abrupt change: volume in each run")


def panel_ess(ax, ess_cells):
    ns = sorted(ess_cells)
    modes = [("theory", "#0072B2", "o-", "double-sample forest"),
             ("practice", "#D55E00", "s--", "default forest")]
    for mode, color, fmt, label in modes:
        mean, lo, hi = [], [], []
        for n in ns:
            v = np.array([r["modes"][mode]["ess_median"]
                          for r in ess_cells[n]], dtype=float)
            mean.append(v.mean())
            lo.append(v.min())
            hi.append(v.max())
        ax.plot(ns, mean, fmt, color=color, label=label, ms=3.5)
        ax.fill_between(ns, lo, hi, color=color, alpha=.18, linewidth=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_yticks([25, 50, 100, 200, 400])
    ax.set_yticklabels(["25", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set_xlabel("training sample size")
    ax.set_ylabel("median effective sample size")
    ax.set_title("(d) varying noise: effective sample size")
    ax.legend(loc="center right", handlelength=1.6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="results/synthetic")
    ap.add_argument("--ess", default="results/ess_scaling")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    cells = load(pathlib.Path(args.synth))
    ess_cells = load_ess(pathlib.Path(args.ess))
    by_gen = {}
    for (gen, n), runs in cells.items():
        by_gen.setdefault(gen, []).extend(runs)

    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.9))
    panel_scatter(axs[0, 0], by_gen["G1"], "(a) varying noise")
    panel_scatter(axs[0, 1], by_gen["G2"], "(b) two modes")
    panel_g4(axs[1, 0], by_gen["G4"])
    panel_ess(axs[1, 1], ess_cells)

    # one legend for the method colors, below all four panels
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               columnspacing=1.4, handletextpad=.3)
    fig.tight_layout(rect=(0, .10, 1, 1))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig1.pdf")
    print(f"wrote {out / 'fig1.pdf'} from {args.synth} and {args.ess}")
