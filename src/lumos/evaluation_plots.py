"""Figures for a lumos.evaluation.Evaluation: qualitative overlays, metrics, peak curves.

The reference Raman in grey under each prediction; LUMOS solid, baselines dashed.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

LUMOS_COLOURS = ["#D55E00", "#CC79A7", "#E69F00", "#882255", "#AA4499"]
BASELINE_COLOURS = ["#009E73", "#0072B2", "#56B4E9", "#117733"]
GRID = dict(linestyle=":", linewidth=0.5, alpha=0.4)


def set_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def colours(ev):
    """A fixed colour per entry: LUMOS runs warm, baselines cool."""
    out, n = {}, {"LUMOS": 0, "baseline": 0}
    for e in ev.entries.itertuples():
        palette = LUMOS_COLOURS if e.kind == "LUMOS" else BASELINE_COLOURS
        out[e.label] = palette[n[e.kind] % len(palette)]
        n[e.kind] += 1
    return out


def _normalise(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-10)


def qualitative(ev, store, n_examples=4, reference=None):
    """A row per entry on one store, the same spectra in every column.

    Spectra are the middle of each n_examples-quantile of the reference entry's SI-PSNR (default the first
    LUMOS run).
    """
    entries = ev.entries[ev.entries.store == store]
    gt, wn = next(v for k, v in ev.truth.items() if Path(k).name == store)
    reference = reference or entries[entries.kind == "LUMOS"].label.iloc[0]
    si = ev.scores[ev.scores.label == reference].set_index("sample")["SI-PSNR"].sort_values()
    picks = si.index.to_numpy()[((np.arange(n_examples) + 0.5) / n_examples * len(si)).astype(int)]
    colour = colours(ev)
    fig, axes = plt.subplots(
        len(entries),
        n_examples,
        figsize=(2.4 * n_examples, 1.5 * len(entries)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, e in zip(axes, entries.itertuples(), strict=True):
        r = ev.scores[ev.scores.label == e.label].set_index("sample")["Pearson"]
        for ax, i in zip(row, picks, strict=True):
            ax.plot(wn, _normalise(gt[i]), color="black", lw=1.0, alpha=0.55)
            ax.plot(
                wn,
                _normalise(ev.predictions[e.label][i]),
                color=colour[e.label],
                lw=1.2,
                ls="-" if e.kind == "LUMOS" else "--",
                alpha=0.95,
            )
            ax.text(0.98, 0.92, f"$r$ = {r[i]:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
            ax.grid(True, **GRID)
        row[0].set_ylabel(e.label, fontsize=7, rotation=0, ha="right", va="center")
    for ax, i in zip(axes[0], picks, strict=True):
        ax.set_title(f"test spectrum {i}", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    return fig


def metrics(ev, store, names=("Pearson", "SI-PSNR", "SAM")):
    """Mean and std of each metric per entry on one store, one panel per metric."""
    colour = colours(ev)
    labels = list(ev.entries[ev.entries.store == store].label)
    fig, axes = plt.subplots(1, len(names), figsize=(3.0 * len(names), 0.35 * len(labels) + 1.2), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        g = ev.scores.groupby("label")[name]
        mean, std = g.mean()[labels], g.std()[labels]
        y = np.arange(len(labels))[::-1]
        ax.errorbar(mean, y, xerr=std, fmt="none", ecolor="#999999", elinewidth=0.8, capsize=1.5)
        ax.scatter(mean, y, c=[colour[k] for k in labels], s=18, zorder=3)
        ax.set(xlabel=name + (" ↓" if name in ("SAM", "Wasserstein") else " ↑"))
        ax.grid(True, axis="x", **GRID)
    np.atleast_1d(axes)[0].set_yticks(np.arange(len(labels))[::-1], labels)
    return fig


def peak_curves(ev, store):
    """Global precision-recall and F1-recall curves of every entry on one store."""
    colour = colours(ev)
    entries = ev.entries[ev.entries.store == store]
    fig, (ax_pr, ax_f1) = plt.subplots(1, 2, figsize=(8, 3.2))
    for e in entries.itertuples():
        c = ev.curves[e.label]
        style = dict(color=colour[e.label], lw=1.5 if e.kind == "LUMOS" else 1.1, ls="-" if e.kind == "LUMOS" else "--")
        peaks = ev.peaks.loc[e.label]
        ax_pr.plot(c["recalls"], c["precisions"], label=f"{e.label} (AUPRC {peaks['AUPRC']:.2f})", **style)
        ax_f1.plot(c["recalls"], c["f1s"], label=f"{e.label} (max F1 {peaks['Max F1']:.2f})", **style)
    for ax, ylabel in [(ax_pr, "Precision"), (ax_f1, "F1")]:
        ax.set(xlabel="Recall", ylabel=ylabel, xlim=(0, 1.02), ylim=(0, 1.02))
        ax.grid(True, **GRID)
        ax.legend(frameon=False, fontsize=6)
    return fig
