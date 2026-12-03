"""The paper's evaluation protocol.

Spectra are scored against the reference Raman (counts/s) on a store's test split. Peaks: reference peaks above
a per-dataset prominence, at least PEAK_SEPARATION_CM apart; predicted peaks capped at the mean reference count
and matched within PEAK_MATCH_CM, pooled over spectra. Baselines correct one long exposure over the same frames,
with the SavGol window and order tuned by PSNR on 50 test spectra.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from pybaselines import polynomial, whittaker
from scipy.signal import savgol_filter

from lumos.metrics import (
    dataset_peak_metrics,
    optimise_savgol_window,
    pearson_r,
    psnr,
    scale_invariant_psnr,
    spectral_angle_mapper,
    wasserstein_dist,
)
from lumos.predict import decompose, load_model

SEED = 88

# Ground-truth peak prominence in counts/s, by dataset (the first word of the store name).
PEAK_PROMINENCE = {"glasgow": 5.0, "cancer": 0.1, "pharma": 0.02, "wheat": 0.02}
PEAK_SEPARATION_CM = 10.0
PEAK_MATCH_CM = 5.0

BASELINES = {
    "SavGol+iModPoly": lambda s: polynomial.imodpoly(s, poly_order=5),
    "SavGol+IarPLS": lambda s: whittaker.iarpls(s, lam=1e6),
}
SAVGOL_SEARCH = dict(windows=range(5, 82, 2), orders=(2, 3, 4, 5), n_samples=50)


def dataset_of(store) -> str:
    return Path(str(store)).stem.split("_")[0]


def load_split(store, split="test", n_frames=None):
    """One split of a store: frames [N, W, T] in counts, the reference Raman in counts/s, and what the long
    exposure needs."""
    ds = xr.open_zarr(str(store))
    idx = np.where(ds["split"].values == split)[0]

    def sel(name):  # select before .values: the stores are large
        return ds[name].isel(sample=idx)

    def frames(name):
        return (
            sel(name).transpose("sample", "wavenumber", "time").isel(time=slice(0, n_frames)).values.astype(np.float32)
        )

    fd = float(ds.attrs.get("frame_duration_s", 0.1))
    gt = "gt_raman_smoothed" if "gt_raman_smoothed" in ds else "gt_raman"
    return dict(
        store=Path(str(store)),
        dataset=dataset_of(store),
        frame=fd,
        # Reference Raman is stored in counts/frame; divide by frame duration to score in counts/s.
        wn=ds["wavenumber"].values,
        series=frames("time_series"),
        raman=sel(gt).values / fd,
        labels=sel("labels").values.astype(str),
        clean=frames("intensity_clean") if "intensity_clean" in ds else None,
        long=sel("input_long_exposure").values if "input_long_exposure" in ds else None,
        n_long=int(ds.attrs.get("n_start_frames", 0)),
        gain=float(ds.attrs.get("injected_poisson_noise_scale", ds.attrs.get("poisson_noise_scale", 1.0))),
        read_noise=float(ds.attrs.get("injected_gaussian_noise_scale", ds.attrs.get("gaussian_noise_scale", 0.0))),
    )


def spectral_scores(gt, pred, wn):
    """Per-spectrum metrics [N]."""
    pairs = list(zip(gt, pred, strict=True))
    return pd.DataFrame(
        {
            "PSNR": [psnr(g, p) for g, p in pairs],
            "SI-PSNR": [scale_invariant_psnr(g, p) for g, p in pairs],
            "Pearson": [pearson_r(g, p) for g, p in pairs],
            "SAM": [spectral_angle_mapper(g, p) for g, p in pairs],
            "Wasserstein": [wasserstein_dist(g, p, wn) for g, p in pairs],
        }
    )


def peak_scores(gt, pred, wn, dataset, curve=False):
    """Pooled peak metrics: AUPRC, Max F1, position error (cm^-1), height error (counts/s).

    With ``curve``, also the precision-recall curve ("precisions", "recalls", "f1s").
    """
    prominence = PEAK_PROMINENCE[dataset]
    distance = max(1, int(PEAK_SEPARATION_CM / abs(float(np.diff(wn).mean()))))
    m = dataset_peak_metrics(gt, pred, wn, prominence, distance, PEAK_MATCH_CM, curve=curve)
    out = {"AUPRC": m["ap"], "Max F1": m["max_f1"], "P. err": m["mean_shift"], "H. err": m["height_err"]}
    return out | ({k: m[k] for k in ("precisions", "recalls", "f1s")} if curve else {})


def long_exposure(d, n_frames, seed=SEED):
    """One exposure over the first n_frames, in counts/s.

    The store's input_long_exposure when it covers n_frames; otherwise the noise-free frames summed and
    noised once, or on measured data the frames summed.
    """
    scale = n_frames * d["frame"]
    if d["long"] is not None and n_frames == d["n_long"]:
        return d["long"].astype(np.float64) / scale
    if d["clean"] is None:
        return d["series"][:, :, :n_frames].sum(-1).astype(np.float64) / scale
    total = d["clean"][:, :, :n_frames].sum(-1).astype(np.float64)
    rng = np.random.default_rng(seed)
    shot = rng.poisson(np.maximum(total * d["gain"], 0)) / d["gain"]
    return (shot + rng.normal(0, d["read_noise"], total.shape)) / scale


def classical(summed, gt, wn, method):
    """SavGol smoothing then baseline subtraction, the window and order tuned by PSNR on the first 50 of a
    seed-88 shuffle of the spectra. Returns the corrected spectra and (window, order)."""
    fn = BASELINES[method]
    rng = np.random.default_rng(SEED)
    # Shuffled prefix of n_samples spectra so the tuning subset is fixed for a given SEED.
    subset = rng.choice(len(summed), len(summed), replace=False)[: SAVGOL_SEARCH["n_samples"]]
    w, order = optimise_savgol_window(summed[subset], gt[subset], fn, rng=rng, **SAVGOL_SEARCH)
    out = np.empty_like(summed)
    for i, s in enumerate(summed):
        s = savgol_filter(s, w, order)
        out[i] = s - fn(s)[0]
    return out, (w, order)


@dataclass
class Run:
    """One model to evaluate: a run directory (with last.ckpt) and a store to score it on."""

    label: str
    checkpoint: Path | str
    store: Path | str
    n_frames: int | None = None  # frames given at inference; default the training window
    description: str = ""


@dataclass
class Evaluation:
    """Scores and predictions of every run and of the baselines it is compared against.

    An entry is a run label or a baseline ("SavGol+iModPoly, <store> T=16"); every baseline
    is computed once per (store, frame count) and shared by the runs on that store.
    """

    entries: pd.DataFrame  # one row per entry: label, kind, store, dataset, T, description
    scores: pd.DataFrame  # one row per (entry, spectrum): the spectral metrics
    peaks: pd.DataFrame  # one row per entry: pooled peak metrics
    curves: dict  # entry -> precision-recall curve
    predictions: dict  # entry -> Raman [N, W] in counts/s, on the evaluation window
    truth: dict = field(default_factory=dict)  # store -> (true Raman [N, W], wavenumbers [W])

    @property
    def stores(self):
        return list(self.entries.store.unique())

    def summary(self, store, metrics=("PSNR", "SI-PSNR", "Pearson", "SAM", "Wasserstein")):
        """Mean and std of each spectral metric per entry on one store, with the peak metrics."""
        entries = self.entries[self.entries.store == store].set_index("label")
        g = self.scores[self.scores.label.isin(entries.index)].groupby("label", sort=False)[list(metrics)]
        table = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
        return entries[["kind", "T"]].join(table).join(self.peaks.round(3))


def evaluate(runs, baselines=tuple(BASELINES), window=(400.0, 1800.0)):
    """Score runs, and each baseline once per (store, frames), on the wavenumber window."""
    entries, scores, peaks, curves, predictions, truth, splits = [], [], [], {}, {}, {}, {}

    def add(label, kind, d, T, pred, description=""):
        gt, wn = truth[str(d["store"])]
        entries.append(
            dict(label=label, kind=kind, store=d["store"].name, dataset=d["dataset"], T=T, description=description)
        )
        scores.append(spectral_scores(gt, pred, wn).assign(label=label, sample=np.arange(len(gt))))
        p = peak_scores(gt, pred, wn, d["dataset"], curve=True)
        curves[label] = {k: p.pop(k) for k in ("precisions", "recalls", "f1s")}
        peaks.append(dict(label=label) | p)
        predictions[label] = pred

    for run in runs:
        vae = load_model(run.checkpoint)
        T = run.n_frames or vae.n_times_train
        key = (str(run.store), T)
        if key not in splits:
            splits[key] = load_split(run.store, n_frames=T)
        d = splits[key]
        mask = np.ones(len(d["wn"]), bool) if window is None else (d["wn"] >= window[0]) & (d["wn"] <= window[1])
        truth.setdefault(str(run.store), (d["raman"][:, mask], d["wn"][mask]))
        add(run.label, "LUMOS", d, T, decompose(vae, d["series"], T)["raman"][:, mask], run.description)
        for method in baselines:
            label = f"{method}, {d['store'].stem} T={T}"
            if label not in predictions:
                gt, wn = truth[str(run.store)]
                pred, setting = classical(long_exposure(d, T)[:, mask], gt, wn, method)
                add(label, "baseline", d, T, pred, f"SavGol window, order {setting}")
        del vae
        torch.cuda.empty_cache()

    return Evaluation(
        pd.DataFrame(entries),
        pd.concat(scores, ignore_index=True),
        pd.DataFrame(peaks).set_index("label"),
        curves,
        predictions,
        truth,
    )
