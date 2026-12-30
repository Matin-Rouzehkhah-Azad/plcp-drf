"""Aggregate result checkpoints into paper numbers.

Two modes.

1. Inspection:
     python experiments/analysis.py results/synthetic
     python experiments/analysis.py results/synthetic --gen G1
   prints a markdown table per (generator, n).

2. Emission (paper build):
     python experiments/analysis.py results/synthetic \
         --real results/real --ess results/ess_scaling \
         --emit output
   writes, from the JSONs only,
     table1.tex   Table 1 body (synthetic-truth study)
     table2.tex   Table 3 body (real data)
     table3.tex   Table 2 body (share of unbounded prediction sets)
     numbers.tex  \\newcommand macros for every number quoted in the prose
     claims.json  the same numbers with provenance
     tests.json   raw and adjusted p-values

No number that reaches the paper is typed by hand: the prose uses the
macros in numbers.tex.

Unbounded sets.  A localized threshold can be infinite, in which case the
set is R^d.  `vol_ratio_median` and `volume_median` truncate such sets to the
evaluation box; `vol_ratio_median_ext` treats them as infinite.  Their
frequency is reported next to every volume.

Statistics: paired two-sided Wilcoxon signed-rank tests over seeds on
worst-decile conditional coverage, Holm-corrected inside each declared
family of comparisons (families are listed in FAMILIES below).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

try:
    from scipy.stats import wilcoxon
except Exception:                                        # pragma: no cover
    wilcoxon = None

OURS = "plcp-energy-recalibrated"

_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
           "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def mac(*parts) -> str:
    """LaTeX control sequence from name fragments: letters only, so digits
    in generator and data-set names are spelled out (G1 -> GOne)."""
    s = "".join(str(p) for p in parts)
    s = "".join(_DIGITS.get(c, c) for c in s if c.isalnum())
    return "\\" + s[0].upper() + s[1:]

# display order and labels, shared by the tables and the figures
METHODS = [
    ("plcp-energy-recalibrated",        "Localized energy, recalibrated"),
    ("plcp-energy-recalibrated-theory", "Localized energy, double-sample forest"),
    ("plcp-energy-naive",               "Localized energy, not recalibrated"),
    ("plcp-energy-adaptive",            "Localized energy, tuned"),
    ("plcp-ball-recalibrated",          "Localized ball, recalibrated"),
    ("global-split-energy",             "Global energy"),
    ("qrf-rectangle",                   "Quantile-forest rectangles"),
    ("oob-interval",                    "Out-of-bag intervals"),
]
LABEL = dict(METHODS)
# methods carrying the finite-sample marginal guarantee of Proposition 1
# (split conformal for global-split; the adaptive variant selects lambda on
# a tuning fold and calibrates on the complement, so validity is retained)
GUARANTEED = ["plcp-energy-recalibrated", "plcp-energy-recalibrated-theory",
              "plcp-energy-adaptive", "plcp-ball-recalibrated",
              "global-split-energy"]
GENS = ["G1", "G2", "G3", "G4"]
DATASETS = ["enb", "jura", "atp1d", "atp7d", "rf1", "scm20d"]
# names used in the paper, split over two lines for narrow columns
GEN_NAME = {"G1": ("Varying", "noise"), "G2": ("Two", "modes"),
            "G3": ("Varying", "correlation"), "G4": ("Abrupt", "change")}
DATASET_NAME = {"enb": ("Building", "energy"), "jura": ("Jura", "soil"),
                "atp1d": ("Airfare", "(1 day)"),
                "atp7d": ("Airfare", "(7 days)"),
                "rf1": ("River", "flow"), "scm20d": ("Supply", "chain")}

# comparison families for Holm correction: name -> (method_a, method_b)
# tested on worst-decile conditional coverage across the four generators
FAMILIES = {
    "naive_vs_recal":    ("plcp-energy-naive", "plcp-energy-recalibrated"),
    "recal_vs_global":   ("plcp-energy-recalibrated", "global-split-energy"),
    "adaptive_vs_recal": ("plcp-energy-adaptive", "plcp-energy-recalibrated"),
    "theory_vs_recal":   ("plcp-energy-recalibrated-theory",
                          "plcp-energy-recalibrated"),
    "rect_vs_recal":     ("qrf-rectangle", "plcp-energy-recalibrated"),
}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load(res_dir: pathlib.Path, gen: str | None = None):
    cells = defaultdict(list)                            # (gen, n) -> [json]
    for f in sorted(res_dir.glob("*.json")):
        r = json.loads(f.read_text())
        if gen and r["gen"] != gen:
            continue
        cells[(r["gen"], r["n"])].append(r)
    return cells


def load_real(res_dir: pathlib.Path):
    out = defaultdict(list)                              # dataset -> [json]
    for f in sorted(res_dir.glob("*.json")):
        r = json.loads(f.read_text())
        out[r["dataset"]].append(r)
    return out


def load_ess(res_dir: pathlib.Path):
    out = defaultdict(list)                              # n -> [json]
    for f in sorted(res_dir.glob("*.json")):
        r = json.loads(f.read_text())
        out[r["n"]].append(r)
    return out


def series(runs, method, key):
    """Values of `key` for `method`, ordered by seed; missing or null values
    (for example coverage on bounded sets when there are none) are skipped."""
    vals = []
    for r in sorted(runs, key=lambda r: r["seed"]):
        e = r["methods"].get(method, {})
        if "error" in e or e.get(key) is None:
            continue
        vals.append(e[key])
    return np.asarray(vals, dtype=float)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def paired_p(a, b):
    """Two-sided paired Wilcoxon signed-rank p-value, or None."""
    if wilcoxon is None or len(a) != len(b) or len(a) < 6:
        return None
    if np.allclose(a, b):
        return 1.0
    try:
        return float(wilcoxon(a, b)[1])
    except ValueError:
        return None


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni step-down adjustment inside one family."""
    items = [(k, v) for k, v in pvals.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    n = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (n - i) * p))
        adj[k] = running
    for k, v in pvals.items():
        if v is None:
            adj[k] = None
    return adj


# ---------------------------------------------------------------------------
# inspection mode
# ---------------------------------------------------------------------------
def table(cells):
    for (g, n), runs in sorted(cells.items()):
        seeds = sorted(r["seed"] for r in runs)
        print(f"\n### {g}, n={n}  ({len(seeds)} seeds)\n")
        print("| method | marginal | cond mean | cond worst-decile "
              "| vol/oracle | ESS | r90 | s/run |")
        print("|---|---|---|---|---|---|---|---|")
        names = sorted({m for r in runs for m in r["methods"]
                        if "error" not in r["methods"][m]})
        stats = {}
        for name in names:
            rows = [r["methods"][name] for r in runs
                    if "error" not in r["methods"].get(name, {"error": 1})
                    and "cond_mean" in r["methods"].get(name, {})]
            if not rows:
                continue
            marg = np.array([x["marginal"] for x in rows])
            cm = np.array([x["cond_mean"] for x in rows])
            wd = np.array([x["cond_worst_decile"] for x in rows])
            vr = [x.get("vol_ratio_median") for x in rows
                  if x.get("vol_ratio_median")]
            ess = [x.get("ess_median") for x in rows if x.get("ess_median")]
            r90 = [x.get("r90_median") for x in rows if x.get("r90_median")]
            sec = np.mean([x["seconds"] for x in rows])
            stats[name] = wd
            ess_s = f"{np.mean(ess):.0f}" if ess else "-"
            r90_s = f"{np.mean(r90):.3f}" if r90 else "-"
            vr_s = f"x{np.mean(vr):.2f}" if vr else "-"
            print(f"| {name} | {marg.mean():.3f}+-{marg.std():.3f} "
                  f"| {cm.mean():.3f} | {wd.mean():.3f}+-{wd.std():.3f} "
                  f"| {vr_s} | {ess_s} | {r90_s} | {sec:.1f} |")
        if wilcoxon and OURS in stats and len(seeds) >= 6:
            print(f"\nWilcoxon (worst-decile cond. cov.), {OURS} vs:")
            for name, wd in stats.items():
                if name == OURS or len(wd) != len(stats[OURS]):
                    continue
                p = paired_p(stats[OURS], wd)
                if p is not None:
                    print(f"  {name}: p = {p:.4f}")


# ---------------------------------------------------------------------------
# emission mode
# ---------------------------------------------------------------------------
def _cov(mean, sd):
    return (f"{mean:.3f}".lstrip("0") +
            r"{\scriptsize$\pm$" + f"{sd:.2f}".lstrip("0") + "}")


def _vol(v):
    return f"$\\times${v:.2f}"


def emit_table1(cells, out_dir):
    """Synthetic-truth table body: worst-decile coverage and volume ratio."""
    per = {}                                              # (gen, method) -> d
    for g in GENS:
        runs = cells[(g, 2000)]
        for m, _ in METHODS:
            wd = series(runs, m, "cond_worst_decile")
            vr = series(runs, m, "vol_ratio_median")
            if len(wd) == 0:
                continue
            per[(g, m)] = {"wd_mean": float(wd.mean()),
                           "wd_sd": float(wd.std(ddof=1)),
                           "vol_mean": float(vr.mean()) if len(vr) else None,
                           "n_seeds": int(len(wd))}
    # bold rules, computed not chosen: among the guaranteed methods, the
    # highest worst-decile coverage and the volume ratio closest to the
    # oracle (smallest |log ratio|)
    bold = set()
    for g in GENS:
        cand = [(m, per[(g, m)]) for m, _ in METHODS
                if m in GUARANTEED and (g, m) in per]
        if cand:
            bold.add((g, max(cand, key=lambda t: t[1]["wd_mean"])[0], "cov"))
            volc = [c for c in cand if c[1]["vol_mean"]]
            if volc:
                bold.add((g, min(volc,
                                 key=lambda t: abs(np.log(t[1]["vol_mean"])))[0],
                          "vol"))

    lines = [
        r"\begin{tabular}{l cc cc cc cc}",
        r"\toprule",
        "& " + " & ".join(r"\multicolumn{2}{c}{" + " ".join(GEN_NAME[g]) + "}"
                          for g in GENS) + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
        r"\cmidrule(lr){8-9}",
        "Method" + " & coverage & volume" * len(GENS) + r" \\",
        r"\midrule",
    ]
    for m, label in METHODS:
        cells_out = []
        for g in GENS:
            d = per.get((g, m))
            if d is None:
                cells_out += ["--", "--"]
                continue
            c = _cov(d["wd_mean"], d["wd_sd"])
            v = _vol(d["vol_mean"]) if d["vol_mean"] else "--"
            if (g, m, "cov") in bold:
                c = r"\textbf{" + f"{d['wd_mean']:.3f}".lstrip("0") + "}" + \
                    r"{\scriptsize$\pm$" + f"{d['wd_sd']:.2f}".lstrip("0") + "}"
            if (g, m, "vol") in bold and d["vol_mean"]:
                v = r"\textbf{" + _vol(d["vol_mean"]) + "}"
            cells_out += [c, v]
        lines.append(f"{label} & " + " & ".join(cells_out) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table1.tex").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    return per


def emit_table2(real, out_dir):
    per = {}                                              # (ds, method) -> d
    meta = {}
    for ds in DATASETS:
        runs = real[ds]
        if not runs:
            continue
        meta[ds] = {"n": runs[0]["n"], "p": runs[0]["p"], "d": runs[0]["d"],
                    "seeds": len(runs)}
        for m, _ in METHODS:
            mg = series(runs, m, "marginal")
            ws = series(runs, m, "wsc")
            vl = series(runs, m, "volume_median")
            if len(mg) == 0:
                continue
            per[(ds, m)] = {"marginal": float(mg.mean()),
                            "wsc": float(ws.mean()) if len(ws) else None,
                            "volume": float(vl.mean()) if len(vl) else None,
                            "n_seeds": int(len(mg))}
    # bold: best worst-slab coverage among guaranteed methods on the two
    # data sets large enough for the proxy to resolve (rf1, scm20d), and
    # smallest volume among guaranteed methods where volume is measured
    bold = set()
    for ds in ("rf1", "scm20d"):
        cand = [(m, per[(ds, m)]) for m, _ in METHODS
                if m in GUARANTEED and (ds, m) in per and per[(ds, m)]["wsc"]]
        if cand:
            bold.add((ds, max(cand, key=lambda t: t[1]["wsc"])[0], "wsc"))
    for ds in ("enb", "jura"):
        cand = [(m, per[(ds, m)]) for m, _ in METHODS
                if m in GUARANTEED and (ds, m) in per and per[(ds, m)]["volume"]]
        if cand:
            bold.add((ds, min(cand, key=lambda t: t[1]["volume"])[0], "vol"))

    lines = [
        r"\begin{tabular}{l cc cc c c c c}",
        r"\toprule",
        "& " + " & ".join(
            (r"\multicolumn{2}{c}{" if ds in ("enb", "jura") else "{") +
            r"\shortstack{" + r"\\".join(DATASET_NAME[ds]) +
            rf"\\($d{{=}}{meta[ds]['d']}$)" + "}}"
            for ds in DATASETS) + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}"
        r"\cmidrule(lr){7-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}",
        "Method" + " & coverage & volume" * 2 + " & coverage" * 4 + r" \\",
        r"\midrule",
    ]
    for m, label in METHODS:
        row = []
        for ds in DATASETS:
            d = per.get((ds, m))
            if d is None:
                row.append("--")
                if ds in ("enb", "jura"):
                    row.append("--")
                continue
            ws = f"{d['wsc']:.3f}".lstrip("0") if d["wsc"] is not None else "--"
            if (ds, m, "wsc") in bold:
                ws = r"\textbf{" + ws + "}"
            row.append(f"{d['marginal']:.3f}".lstrip("0") + "/" + ws)
            if ds in ("enb", "jura"):
                v = f"{d['volume']:.2f}" if d["volume"] is not None else "--"
                if (ds, m, "vol") in bold:
                    v = r"\textbf{" + v + "}"
                row.append(v)
        lines.append(f"{label} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table2.tex").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    return per, meta


def _share(v):
    """Percentage for the table of unbounded sets: whole numbers, '<1' for a small positive."""
    p = 100 * v
    if p == 0:
        return "0"
    return "$<$1" if p < 0.5 else f"{p:.0f}"


def emit_table3(cells, real, out_dir):
    """Share of unbounded prediction sets, in percent, mean over seeds:
    evaluation points on the synthetic study, test points on real data."""
    per = {}
    for m, _ in METHODS:
        for g in GENS:
            v = series(cells[(g, 2000)], m, "unbounded_eval")
            if len(v):
                per[(g, m)] = float(v.mean())
        for ds in DATASETS:
            v = series(real[ds], m, "unbounded_test")
            if len(v):
                per[(ds, m)] = float(v.mean())
    cols = GENS + DATASETS
    lines = [
        r"\begin{tabular}{l rrrr rrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{synthetic} "
        r"& \multicolumn{6}{c}{real data} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-11}",
        "Method & " + " & ".join(
            r"\shortstack{" + r"\\".join((GEN_NAME | DATASET_NAME)[c]) + "}"
            for c in cols) + r" \\",
        r"\midrule",
    ]
    for m, label in METHODS:
        row = [_share(per[(c, m)]) if (c, m) in per else "--" for c in cols]
        lines.append(f"{label} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table3.tex").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    return per


# ---------------------------------------------------------------------------
# claims
# ---------------------------------------------------------------------------
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten")


class Claims:
    """Collects (macro, value, formatted string, provenance) triples."""

    def __init__(self):
        self.d = {}

    def add(self, key, macro, value, fmt, prov):
        self.d[key] = {"macro": macro, "value": value, "text": fmt,
                       "provenance": prov}
        return fmt

    def num(self, key, macro, value, spec, prov, strip_zero=False):
        s = format(value, spec)
        if strip_zero and s.startswith("0."):
            s = s[1:]
        return self.add(key, macro, float(value), s, prov)

    def integer(self, key, macro, value, prov):
        return self.add(key, macro, int(value), str(int(value)), prov)

    def word(self, key, macro, value, prov):
        """A small count spelled out, for running text."""
        return self.add(key, macro, int(value), WORDS[int(value)], prov)

    def share(self, key, macro, value, total, prov):
        """'none of the four', 'one of the four', ..., 'all four'."""
        k, n = int(value), WORDS[int(total)]
        text = (f"all {n}" if k == total else
                f"{'none' if k == 0 else WORDS[k]} of the {n}")
        return self.add(key, macro, k, text, prov)

    def write(self, out_dir, sources):
        (out_dir / "claims.json").write_text(
            json.dumps({"sources": sources, "claims": self.d}, indent=1),
            encoding="utf-8")
        # the meaning of every macro is recorded in claims.json
        lines = [f"\\newcommand{{{v['macro']}}}{{{v['text']}}}"
                 for v in self.d.values()]
        (out_dir / "numbers.tex").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")


def _pval_text(p):
    if p is None:
        return "n/a"
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


def emit_claims(cells, real, ess, per1, per2, meta2, per3, out_dir, sources):
    C = Claims()
    runs = {g: cells[(g, 2000)] for g in GENS}

    # -- design ------------------------------------------------------------
    n_seeds = len(runs["G1"])
    C.integer("n_seeds", r"\NSeeds", n_seeds, "seeds per synthetic cell")
    C.integer("n_train", r"\NTrain", runs["G1"][0]["n"], "training rows")
    C.integer("n_eval", r"\NEval", runs["G1"][0]["n_x"],
              "conditional-coverage evaluation points per run")
    C.integer("n_mc", r"\NMC", runs["G1"][0]["n_mc"],
              "Monte Carlo draws per evaluation point")
    r0 = runs["G1"][0]
    C.integer("m_cal", r"\MCal", r0["n_cal"], "calibration rows")
    C.integer("n_test", r"\NTest", r0["n_test"],
              "test points per run, used for marginal coverage")
    C.integer("n_vol", r"\NVol", r0["n_vol"],
              "uniform draws per evaluation point for the set volume")
    C.num("box_margin_pct", r"\BoxMarginPct", 100 * r0["box_margin"], ".0f",
          "margin added on each side of the volume box, percent of the range")
    C.num("x_lo", r"\EvalLo", r0["x_range"][0], ".2f",
          "lower end of the evaluation-point range")
    C.num("x_hi", r"\EvalHi", r0["x_range"][1], ".2f",
          "upper end of the evaluation-point range")

    # -- marginal coverage over guaranteed method-runs ----------------------
    marg = []
    for g in GENS:
        for m in GUARANTEED:
            marg += list(series(runs[g], m, "marginal"))
    marg = np.asarray(marg)
    C.integer("marg_runs", r"\MargRuns", len(marg),
              "method-runs carrying the finite-sample guarantee "
              "(5 methods x 4 generators x seeds)")
    C.num("marg_min", r"\MargMin", marg.min(), ".3f",
          "smallest per-run marginal coverage among those runs",
          strip_zero=True)
    C.num("marg_max", r"\MargMax", marg.max(), ".3f",
          "largest per-run marginal coverage among those runs",
          strip_zero=True)
    C.num("marg_mean", r"\MargMean", marg.mean(), ".3f",
          "mean per-run marginal coverage among those runs", strip_zero=True)
    C.integer("marg_in_band", r"\MargInBand",
              int(((marg >= 0.88) & (marg <= 0.92)).sum()),
              "guaranteed method-runs with marginal coverage in [0.88, 0.92]")
    # per-method pooled marginal, the Proposition 1 check
    for m, tag in [("plcp-energy-recalibrated", "Recal"),
                   ("plcp-ball-recalibrated", "Ball"),
                   ("global-split-energy", "Global")]:
        v = np.concatenate([series(runs[g], m, "marginal") for g in GENS])
        C.num(f"marg_pooled_{m}", mac("MargPooled", tag), v.mean(), ".4f",
              f"pooled marginal coverage of {m} over all four generators "
              f"({len(v)} runs)", strip_zero=True)
        C.num(f"marg_se_{m}", mac("MargSE", tag), v.std(ddof=1) / np.sqrt(len(v)),
              ".4f", f"standard error of the pooled marginal coverage of {m}",
              strip_zero=True)

    # -- G1 ----------------------------------------------------------------
    for g in GENS:
        for m, tag in [("plcp-energy-recalibrated", "Recal"),
                       ("plcp-energy-naive", "Naive"),
                       ("plcp-energy-adaptive", "Adapt"),
                       ("plcp-ball-recalibrated", "Ball"),
                       ("global-split-energy", "Global"),
                       ("qrf-rectangle", "Rect"),
                       ("oob-interval", "Oob"),
                       ("plcp-energy-recalibrated-theory", "Theory")]:
            d = per1.get((g, m))
            if d is None:
                continue
            C.num(f"{g}_cov_{m}", mac(g, "Cov", tag), d["wd_mean"], ".3f",
                  f"mean over {d['n_seeds']} seeds of worst-decile conditional "
                  f"coverage, {m}, {g}", strip_zero=True)
            if d["vol_mean"]:
                C.num(f"{g}_vol_{m}", mac(g, "Vol", tag), d["vol_mean"], ".2f",
                      f"mean over {d['n_seeds']} seeds of the per-seed median "
                      f"volume ratio to the oracle region, {m}, {g}")

    g1_extra = (per1[("G1", "global-split-energy")]["vol_mean"] /
                per1[("G1", "plcp-energy-recalibrated")]["vol_mean"] - 1) * 100
    C.num("G1_global_extra_pct", r"\GOneGlobalExtraPct", g1_extra, ".0f",
          "percentage extra volume of global split over the recalibrated "
          "method on G1, from the two mean volume ratios")

    # -- unbounded sets ----------------------------------------------------
    pct = lambda v: 100 * float(v)                       # noqa: E731
    for m, tag in [("plcp-energy-recalibrated", "Recal"),
                   ("plcp-energy-adaptive", "Adapt"),
                   ("plcp-ball-recalibrated", "Ball"),
                   ("plcp-energy-recalibrated-theory", "Theory"),
                   ("plcp-energy-naive", "Naive"),
                   ("global-split-energy", "Global")]:
        ev = {g: series(runs[g], m, "unbounded_eval") for g in GENS}
        te = {g: series(runs[g], m, "unbounded_test") for g in GENS}
        for g in GENS:
            C.num(f"{g}_inf_{m}", mac(g, "Inf", tag), pct(ev[g].mean()), ".0f",
                  f"percent of evaluation points with an unbounded set, mean "
                  f"over seeds, {m}, {g}")
        mu = [pct(ev[g].mean()) for g in GENS]
        mt = [pct(te[g].mean()) for g in GENS]
        C.num(f"inf_min_{m}", mac("Inf", tag, "Min"), min(mu), ".0f",
              f"smallest of the four mean percentages, {m}")
        C.num(f"inf_max_{m}", mac("Inf", tag, "Max"), max(mu), ".0f",
              f"largest of the four mean percentages, {m}")
        C.num(f"inf_run_max_{m}", mac("Inf", tag, "RunMax"),
              pct(max(ev[g].max() for g in GENS)), ".0f",
              f"largest single-run percentage of evaluation points, {m}")
        C.num(f"inf_test_min_{m}", mac("InfTest", tag, "Min"), min(mt), ".0f",
              f"smallest mean percentage over test points, {m}")
        C.num(f"inf_test_max_{m}", mac("InfTest", tag, "Max"), max(mt), ".0f",
              f"largest mean percentage over test points, {m}")
        mb = np.concatenate([series(runs[g], m, "marginal_bounded")
                             for g in GENS])
        C.num(f"marg_bounded_{m}", mac("MargBounded", tag), mb.mean(), ".3f",
              f"marginal coverage on test points with a bounded set, mean "
              f"over runs, {m}", strip_zero=True)
        n_inf = sum(r["methods"][m].get("vol_ratio_median_ext") is None
                    for g in GENS for r in runs[g])
        C.integer(f"n_median_infinite_{m}", mac("NMedianInf", tag), n_inf,
                  f"runs in which at least half of the evaluation points have "
                  f"an unbounded set, so the median volume is infinite, {m}")
        ch = 0
        for g in GENS:
            for r in runs[g]:
                e = r["methods"][m]
                if e.get("vol_ratio_median_ext") is not None:
                    ch = max(ch, abs(e["vol_ratio_median_ext"] /
                                     e["vol_ratio_median"] - 1))
        C.num(f"median_ext_change_{m}", mac("MedianExtChange", tag),
              100 * ch, ".1f",
              f"largest relative change (percent) of a finite per-run median "
              f"volume when unbounded sets count as infinite, {m}")
    for m, tag in [("plcp-energy-recalibrated", "Recal"),
                   ("plcp-energy-adaptive", "Adapt"),
                   ("plcp-ball-recalibrated", "Ball"),
                   ("plcp-energy-recalibrated-theory", "Theory")]:
        v = [pct(per3[(ds, m)]) for ds in DATASETS]
        C.num(f"inf_real_min_{m}", mac("InfReal", tag, "Min"), min(v), ".0f",
              f"smallest mean percentage of unbounded sets over the real "
              f"data sets, {m}")
        C.num(f"inf_real_max_{m}", mac("InfReal", tag, "Max"), max(v), ".0f",
              f"largest mean percentage of unbounded sets over the real "
              f"data sets, {m}")
        for ds in DATASETS:
            C.num(f"{ds}_inf_{m}", mac("Inf", ds, tag), pct(per3[(ds, m)]),
                  ".0f", f"percent of test points with an unbounded set, "
                         f"mean over seeds, {m}, {ds}")
            mb = series(real[ds], m, "marginal_bounded")
            C.num(f"{ds}_marg_bounded_{m}", mac("MrgBounded", ds, tag),
                  mb.mean(), ".3f",
                  f"marginal coverage on test points with a bounded set, "
                  f"mean over seeds, {m}, {ds}", strip_zero=True)

    # -- QRF rectangle against the recalibrated method ---------------------
    wd = {g: per1[(g, "qrf-rectangle")]["wd_mean"] - per1[(g, OURS)]["wd_mean"]
          for g in GENS}
    vx = {g: 100 * (per1[(g, "qrf-rectangle")]["vol_mean"] /
                    per1[(g, OURS)]["vol_mean"] - 1) for g in GENS}
    C.integer("n_rect_ahead", r"\NRectAhead", sum(v > 0 for v in wd.values()),
              "generators on which the QRF rectangle has the higher mean "
              "worst-decile conditional coverage")
    C.share("rect_ahead_of", r"\RectAheadOf", sum(v > 0 for v in wd.values()),
            len(GENS), "n_rect_ahead as text")
    C.num("rect_margin_min", r"\RectMarginMin", min(wd.values()), ".3f",
          "smallest rectangle-minus-recalibrated worst-decile difference",
          strip_zero=True)
    C.num("rect_margin_max", r"\RectMarginMax", max(wd.values()), ".3f",
          "largest rectangle-minus-recalibrated worst-decile difference",
          strip_zero=True)
    C.num("rect_vol_extra_min", r"\RectVolExtraMin", min(vx.values()), ".0f",
          "smallest extra mean volume ratio of the rectangle, percent")
    C.num("rect_vol_extra_max", r"\RectVolExtraMax", max(vx.values()), ".0f",
          "largest extra mean volume ratio of the rectangle, percent")
    for g in GENS:
        C.num(f"{g}_rect_marg", mac(g, "RectMarg"),
              float(series(runs[g], "qrf-rectangle", "marginal").mean()),
              ".3f", f"mean marginal coverage of the QRF rectangle on {g}",
              strip_zero=True)

    # -- G4 per-seed spread ------------------------------------------------
    g4_global = series(runs["G4"], "global-split-energy", "vol_ratio_median")
    g4_recal = series(runs["G4"], "plcp-energy-recalibrated",
                      "vol_ratio_median")
    C.num("G4_global_seed_min", r"\GFourGlobalSeedMin", g4_global.min(), ".2f",
          "smallest per-seed median volume ratio of global split on G4")
    C.num("G4_global_seed_max", r"\GFourGlobalSeedMax", g4_global.max(), ".2f",
          "largest per-seed median volume ratio of global split on G4")
    C.num("G4_global_seed_median", r"\GFourGlobalSeedMedian",
          float(np.median(g4_global)), ".2f",
          "median across seeds of the per-seed median volume ratio, "
          "global split, G4")
    C.integer("G4_global_seeds_above_two", r"\GFourGlobalSeedsAboveTwo",
              int((g4_global > 2).sum()),
              "seeds on which the global-split per-seed median volume ratio "
              "exceeds 2")
    C.num("G4_recal_seed_min", r"\GFourRecalSeedMin", g4_recal.min(), ".2f",
          "smallest per-seed median volume ratio of the recalibrated method "
          "on G4")
    C.num("G4_recal_seed_max", r"\GFourRecalSeedMax", g4_recal.max(), ".2f",
          "largest per-seed median volume ratio of the recalibrated method "
          "on G4")

    # -- G2 ball against convex sets ---------------------------------------
    ball = per1[("G2", "plcp-ball-recalibrated")]["vol_mean"]
    for m, tag in [("global-split-energy", "Global"),
                   ("plcp-energy-recalibrated", "Recal"),
                   ("qrf-rectangle", "Rect")]:
        C.num(f"G2_ball_ratio_{m}", mac("GTwoBallRatio", tag),
              per1[("G2", m)]["vol_mean"] / ball, ".1f",
              f"ratio of the mean volume ratio of {m} to that of the "
              f"localized ball score on G2")
    conv = [per1[("G2", m)]["vol_mean"] for m in
            ["plcp-energy-recalibrated", "plcp-energy-recalibrated-theory",
             "plcp-energy-naive", "global-split-energy", "qrf-rectangle"]]
    C.num("G2_convex_min", r"\GTwoConvexMin", min(conv), ".1f",
          "smallest mean volume ratio among the convex-set methods on G2")
    C.num("G2_convex_max", r"\GTwoConvexMax", max(conv), ".1f",
          "largest mean volume ratio among the convex-set methods on G2")
    C.num("G2_rect_marginal", r"\GTwoRectMarginal",
          float(series(runs["G2"], "qrf-rectangle", "marginal").mean()), ".3f",
          "mean marginal coverage of the QRF rectangle on G2",
          strip_zero=True)

    # -- lambda selection --------------------------------------------------
    lam_all = []
    for g in GENS:
        lam = series(runs[g], "plcp-energy-adaptive", "lam")
        lam_all += list(lam)
        C.integer(f"{g}_lam_one", mac(g, "LamOne"), int((lam == 1.0).sum()),
                  f"runs on {g} in which the adaptive selector chose "
                  f"lambda = 1")
        C.integer(f"{g}_lam_zero", mac(g, "LamZero"), int((lam == 0.0).sum()),
                  f"runs on {g} in which the adaptive selector chose "
                  f"lambda = 0")
    lam_all = np.asarray(lam_all)
    C.integer("lam_runs", r"\LamRuns", len(lam_all), "adaptive runs in total")
    C.integer("lam_one_all", r"\LamOneAll", int((lam_all == 1.0).sum()),
              "adaptive runs choosing lambda = 1 across all generators")
    C.integer("lam_zero_all", r"\LamZeroAll", int((lam_all == 0.0).sum()),
              "adaptive runs choosing lambda = 0 across all generators")
    C.integer("lam_interior_all", r"\LamInteriorAll",
              int(((lam_all > 0) & (lam_all < 1)).sum()),
              "adaptive runs choosing an interior lambda")

    # -- naive minus recalibrated margins ----------------------------------
    for g in GENS:
        diff = (per1[(g, "plcp-energy-naive")]["wd_mean"] -
                per1[(g, "plcp-energy-recalibrated")]["wd_mean"])
        C.num(f"{g}_naive_margin", mac(g, "NaiveMargin"), diff, ".3f",
              f"mean worst-decile coverage of the naive variant minus that "
              f"of the recalibrated variant on {g}", strip_zero=True)
    margins = [per1[(g, "plcp-energy-naive")]["wd_mean"] -
               per1[(g, "plcp-energy-recalibrated")]["wd_mean"] for g in GENS]
    C.num("naive_margin_min", r"\NaiveMarginMin", min(margins), ".3f",
          "smallest of the four naive-minus-recalibrated margins",
          strip_zero=True)
    C.num("naive_margin_max", r"\NaiveMarginMax", max(margins), ".3f",
          "largest of the four naive-minus-recalibrated margins",
          strip_zero=True)

    # -- Wilcoxon with Holm ------------------------------------------------
    stats_out = {}
    for fam, (a, b) in FAMILIES.items():
        raw = {g: paired_p(series(runs[g], a, "cond_worst_decile"),
                           series(runs[g], b, "cond_worst_decile"))
               for g in GENS}
        adj = holm(raw)
        stats_out[fam] = {"raw": raw, "holm": adj}
        for g in GENS:
            tag = "".join(w.capitalize() for w in fam.split("_"))
            C.add(f"p_{fam}_{g}", mac("P", tag, g), adj[g], _pval_text(adj[g]),
                  f"Holm-adjusted two-sided paired Wilcoxon p-value, "
                  f"{a} against {b}, {g}, family {fam} of {len(GENS)} tests; "
                  f"raw p = {raw[g]:.4f}" if raw[g] is not None else
                  f"{a} against {b}, {g}: test not available")
    (out_dir / "tests.json").write_text(json.dumps(stats_out, indent=1),
                                        encoding="utf-8")

    # -- what the tests say, counted rather than narrated -------------------
    alpha_test = 0.05
    C.num("test_alpha", r"\TestAlpha", alpha_test, ".2f",
          "significance level applied to the Holm-adjusted p-values",
          strip_zero=True)
    C.integer("n_gens", r"\NGens", len(GENS), "synthetic generators")
    C.word("n_gens_word", r"\NGensWord", len(GENS), "n_gens as text")
    for fam, (a, b) in FAMILIES.items():
        adj = stats_out[fam]["holm"]
        tag = "".join(w.capitalize() for w in fam.split("_"))
        better = worse = 0
        for g in GENS:
            p = adj[g]
            if p is None or p >= alpha_test:
                continue
            if per1[(g, a)]["wd_mean"] > per1[(g, b)]["wd_mean"]:
                better += 1
            else:
                worse += 1
        C.integer(f"n_better_{fam}", mac("NBetter", tag), better,
                  f"generators on which {a} has significantly higher "
                  f"worst-decile conditional coverage than {b}, "
                  f"Holm-adjusted p < {alpha_test} inside family {fam}")
        C.integer(f"n_worse_{fam}", mac("NWorse", tag), worse,
                  f"generators on which {a} has significantly lower "
                  f"worst-decile conditional coverage than {b}, "
                  f"Holm-adjusted p < {alpha_test} inside family {fam}")
        C.share(f"better_of_{fam}", mac("BetterOf", tag), better, len(GENS),
                f"n_better_{fam} as text")
        C.share(f"worse_of_{fam}", mac("WorseOf", tag), worse, len(GENS),
                f"n_worse_{fam} as text")

    # -- localizer diagnostics --------------------------------------------
    for g in ["G1"]:
        for m, tag in [("plcp-energy-recalibrated", "Practice"),
                       ("plcp-energy-recalibrated-theory", "Theory")]:
            e = series(runs[g], m, "ess_median")
            C.num(f"ess_{tag}_n2000", mac("Ess", tag, "NTwoK"), float(e.mean()),
                  ".0f", f"mean over seeds of the median effective "
                         f"calibration sample size, {m}, G1, n = 2000")
    if ess:
        ns = sorted(ess)
        C.integer("ess_n_min", r"\EssNMin", ns[0],
                  "smallest n in the localizer scaling study")
        C.integer("ess_n_max", r"\EssNMax", ns[-1],
                  "largest n in the localizer scaling study")
        C.integer("ess_seeds", r"\EssSeeds", len(ess[ns[0]]),
                  "seeds per n in the localizer scaling study")
        for mode, tag in [("theory", "Theory"), ("practice", "Practice")]:
            for n, suffix in [(ns[0], "Lo"), (ns[-1], "Hi")]:
                v = np.mean([r["modes"][mode]["ess_median"] for r in ess[n]])
                C.num(f"ess_scale_{mode}_{n}", mac("EssScale", tag, suffix),
                      float(v), ".0f",
                      f"mean over seeds of the median effective calibration "
                      f"sample size, {mode} forest, G1, n = {n}")
                r9 = np.mean([r["modes"][mode]["r90_median"] for r in ess[n]])
                C.num(f"r90_scale_{mode}_{n}", mac("RNinety", tag, suffix),
                      float(r9), ".3f",
                      f"mean over seeds of the median 90 percent mass radius, "
                      f"{mode} forest, G1, n = {n}", strip_zero=True)

    # -- runtimes ----------------------------------------------------------
    sec = []
    for g in GENS:
        for m, _ in METHODS:
            sec += list(series(runs[g], m, "seconds"))
    C.num("sec_min", r"\SecMin", float(np.min(sec)), ".0f",
          "fastest method-seed on the synthetic study, seconds")
    C.num("sec_max", r"\SecMax", float(np.max(sec)), ".0f",
          "slowest method-seed on the synthetic study, seconds")
    sec_r = []
    for ds in DATASETS:
        for m, _ in METHODS:
            sec_r += list(series(real[ds], m, "seconds"))
    C.num("sec_real_max", r"\SecRealMax", float(np.max(sec_r)), ".0f",
          "slowest method-seed on the real-data study, seconds")

    # -- real data ---------------------------------------------------------
    for ds in DATASETS:
        if ds not in meta2:
            continue
        C.integer(f"{ds}_n", mac("NRows", ds), meta2[ds]["n"],
                  f"rows of {ds} after loading")
        C.integer(f"{ds}_p", mac("NCov", ds), meta2[ds]["p"],
                  f"covariates of {ds}")
        C.integer(f"{ds}_d", mac("NDim", ds), meta2[ds]["d"],
                  f"response dimension of {ds}")
        C.integer(f"{ds}_seeds", mac("Seeds", ds),
                  meta2[ds]["seeds"], f"seeds run on {ds}")
        C.integer(f"{ds}_test", mac("Test", ds),
                  real[ds][0]["n_test"], f"test rows per seed on {ds}")
        C.integer(f"{ds}_cal", mac("Cal", ds), real[ds][0]["n_cal"],
                  f"calibration rows per seed on {ds}")
    for ds, methods in [("enb", ["plcp-energy-recalibrated",
                                 "global-split-energy", "qrf-rectangle"]),
                        ("jura", ["plcp-energy-recalibrated",
                                  "global-split-energy", "qrf-rectangle"])]:
        for m in methods:
            tag = {"plcp-energy-recalibrated": "Recal",
                   "global-split-energy": "Global",
                   "qrf-rectangle": "Rect"}[m]
            C.num(f"{ds}_vol_{m}", mac("Vol", ds, tag),
                  per2[(ds, m)]["volume"], ".2f",
                  f"mean over seeds of the median set volume, {m}, {ds}, "
                  f"standardized units")
    for ds in ("rf1", "scm20d"):
        for m, tag in [("plcp-energy-recalibrated", "Recal"),
                       ("global-split-energy", "Global"),
                       ("plcp-energy-adaptive", "Adapt")]:
            C.num(f"{ds}_wsc_{m}", mac("Wsc", ds, tag),
                  per2[(ds, m)]["wsc"], ".3f",
                  f"mean over seeds of worst-slab coverage, {m}, {ds}",
                  strip_zero=True)
            C.num(f"{ds}_mrg_{m}", mac("Mrg", ds, tag),
                  per2[(ds, m)]["marginal"], ".3f",
                  f"mean over seeds of marginal coverage, {m}, {ds}",
                  strip_zero=True)
    real_marg = []
    for ds in DATASETS:
        for m in GUARANTEED:
            real_marg += list(series(real[ds], m, "marginal"))
    real_marg = np.asarray(real_marg)
    C.integer("real_marg_runs", r"\RealMargRuns", len(real_marg),
              "real-data method-runs carrying the finite-sample guarantee")
    C.num("real_marg_min", r"\RealMargMin", real_marg.min(), ".3f",
          "smallest per-run marginal coverage among those runs",
          strip_zero=True)
    C.num("real_marg_max", r"\RealMargMax", real_marg.max(), ".3f",
          "largest per-run marginal coverage among those runs",
          strip_zero=True)
    C.num("real_marg_mean", r"\RealMargMean", real_marg.mean(), ".3f",
          "mean per-run marginal coverage among those runs", strip_zero=True)
    ahead = sum(1 for ds in DATASETS
                if (ds, OURS) in per2 and (ds, "global-split-energy") in per2
                and per2[(ds, OURS)]["wsc"] is not None
                and per2[(ds, "global-split-energy")]["wsc"] is not None
                and per2[(ds, OURS)]["wsc"] >
                per2[(ds, "global-split-energy")]["wsc"])
    C.integer("n_wsc_recal_ahead", r"\NWscRecalAhead", ahead,
              "data sets on which the recalibrated method has higher mean "
              "worst-slab coverage than global split")
    C.integer("n_datasets", r"\NDatasets", len([ds for ds in DATASETS
                                                if ds in meta2]),
              "real data sets in the study")
    n_ds = len([ds for ds in DATASETS if ds in meta2])
    C.word("n_datasets_word", r"\NDatasetsWord", n_ds, "n_datasets as text")
    C.share("wsc_recal_ahead_of", r"\WscRecalAheadOf", ahead, n_ds,
            "n_wsc_recal_ahead as text")

    rect = [per2[(ds, "qrf-rectangle")]["marginal"] for ds in DATASETS
            if (ds, "qrf-rectangle") in per2]
    C.num("rect_real_min", r"\RectRealMin", min(rect), ".2f",
          "smallest mean marginal coverage of the QRF rectangle across the "
          "six data sets", strip_zero=True)
    C.num("rect_real_max", r"\RectRealMax", max(rect), ".2f",
          "largest mean marginal coverage of the QRF rectangle across the "
          "six data sets", strip_zero=True)
    small = [ds for ds in DATASETS if ds in meta2 and meta2[ds]["n"] < 500]
    if small:
        C.integer("small_test", r"\SmallTest",
                  min(real[ds][0]["n_test"] for ds in small),
                  "smallest per-seed test set among the small data sets")
    C.write(out_dir, sources)
    return C


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("res_dir")
    ap.add_argument("--gen", default=None)
    ap.add_argument("--real", default=None)
    ap.add_argument("--ess", default=None)
    ap.add_argument("--emit", default=None,
                    help="directory for table1.tex, table2.tex, table3.tex, "
                         "numbers.tex, claims.json")
    args = ap.parse_args()
    cells = load(pathlib.Path(args.res_dir), args.gen)
    if not cells:
        print("no checkpoints found")
        sys.exit(1)
    if not args.emit:
        table(cells)
        sys.exit(0)

    if not args.real:
        print("--emit requires --real")
        sys.exit(1)
    real = load_real(pathlib.Path(args.real))
    ess = load_ess(pathlib.Path(args.ess)) if args.ess else {}
    out_dir = pathlib.Path(args.emit)
    out_dir.mkdir(parents=True, exist_ok=True)
    per1 = emit_table1(cells, out_dir)
    per2, meta2 = emit_table2(real, out_dir)
    per3 = emit_table3(cells, real, out_dir)
    sources = {"synthetic": str(pathlib.Path(args.res_dir).as_posix()),
               "real": str(pathlib.Path(args.real).as_posix()),
               "ess": str(pathlib.Path(args.ess).as_posix()) if args.ess
                      else None}
    C = emit_claims(cells, real, ess, per1, per2, meta2, per3, out_dir,
                    sources)
    print(f"wrote {len(C.d)} claims, table1.tex, table2.tex, table3.tex, "
          f"numbers.tex, claims.json, tests.json to {out_dir}")
