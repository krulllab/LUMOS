"""Write datasets in the LUMOS Zarr store layout: synthetic ones (make_store) and measured ones
(make_measured_store).

All frame variables are in counts per frame; ``*_sum`` and ``input_long_exposure`` are accumulated over the
first ``n_start_frames``. Every store has time_series, gt_raman, gt_raman_sum, gt_late_mean,
input_long_exposure, labels, split, lengths and n_early_actual; the README describes them.
"""

from dataclasses import asdict
from pathlib import Path

import numcodecs
import numpy as np
import xarray as xr
from pybaselines import whittaker
from scipy.signal import savgol_filter
from sklearn.model_selection import train_test_split

from bleachlib.cleaning import fix_bad_pixels
from bleachlib.physics import add_noise, render
from bleachlib.synthesis import SynthesisConfig, sample_parameters


def assign_splits(labels: np.ndarray, train_frac: float = 0.7, val_frac: float = 0.1, seed: int = 88) -> np.ndarray:
    """Train/val/test assignment, stratified by label at each step where every class has two members."""

    def strata(idx):
        return labels[idx] if np.unique(labels[idx], return_counts=True)[1].min() >= 2 else None

    index = np.arange(len(labels))
    train, rest = train_test_split(index, train_size=train_frac, random_state=seed, stratify=strata(index))
    val, _ = train_test_split(rest, train_size=val_frac / (1 - train_frac), random_state=seed, stratify=strata(rest))
    split = np.full(len(labels), "test", dtype="U5")
    split[train], split[val] = "train", "val"
    return split


def late_mean(late: np.ndarray, drop_fraction: float) -> np.ndarray:
    """Mean of the last frames [N, W, n_late], trimming trailing frames that fall
    more than ``drop_fraction`` below the window's median intensity.

    Matches the real-data pipeline, where the laser can switch off before the
    last frames, so synthetic and real stores define ``gt_late_mean`` alike.
    """
    profile = late.mean(axis=1)  # [N, n_late]
    above = profile >= np.median(profile, axis=1, keepdims=True) * (1 - drop_fraction)
    n_late = late.shape[2]
    # First True from the right gives the last frame above the threshold.
    keep = np.where(above.any(axis=1), n_late - np.argmax(above[:, ::-1], axis=1), n_late)
    out = np.empty(late.shape[:2], dtype=late.dtype)
    for k in np.unique(keep):
        rows = keep == k
        out[rows] = late[rows, :, :k].mean(axis=2)
    return out


def make_store(
    path: str | Path,
    raman: np.ndarray,
    shifts: np.ndarray,
    labels: np.ndarray,
    library: np.ndarray,
    library_names: np.ndarray,
    config: SynthesisConfig | None = None,
    n_samples: int | None = None,
    n_start_frames: int = 16,
    n_end_frames: int = 16,
    late_drop_fraction: float = 0.1,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    attrs: dict | None = None,
    chunk: int = 256,
) -> xr.Dataset:
    """Synthesise a dataset and write it as a Zarr (v2) store.

    Parameters
    ----------
    path : output store, overwritten if it exists.
    raman : [M, W] Raman emission rates (see ``prepare_raman``).
    shifts : [W] Raman shift axis shared by ``raman`` and ``library``.
    labels : [M] class label of each Raman spectrum, used for stratified splits.
    library : [K, W] peak-normalised fluorophore spectra (see ``resample_spectra``).
    library_names : [K] fluorophore names.
    config : defaults to ``SynthesisConfig()``.
    n_samples : number of samples; defaults to one per Raman spectrum.
    n_start_frames : frames summed into the simulated long exposure.
    n_end_frames : last frames averaged into ``gt_late_mean``.
    attrs : extra store attributes, e.g. the data sources.
    chunk : samples per Zarr chunk, and per batch held in memory.

    Returns
    -------
    The store, opened lazily.
    """
    config = config or SynthesisConfig()
    n_samples = len(raman) if n_samples is None else n_samples
    p = sample_parameters(raman, len(library), n_samples, config)
    labels = np.asarray(labels)[p.raman_index]
    split = assign_splits(labels, train_frac, val_frac, config.seed)
    times = config.frame_duration * np.arange(config.n_frames)
    n_early = min(n_start_frames, config.n_frames)
    # Separate streams, so the frames and the long exposure are reproducible independently.
    frame_rng = np.random.default_rng(config.seed + 1)
    early_sum = np.empty((n_samples, len(shifts)))
    # Every write replaces the store attributes, so each carries them.
    store_attrs = _store_attrs(config, n_start_frames, n_end_frames, late_drop_fraction, attrs)

    for start in range(0, n_samples, chunk):
        s = slice(start, min(start + chunk, n_samples))
        raman_s = raman[p.raman_index[s]]
        bases = library[p.fluorophore_index[s]].astype(np.float32)
        clean = render(raman_s, bases, p.abundances[s], p.decay_rates[s], times, config.frame_duration)
        noisy = add_noise(clean, config.gain, config.read_noise, frame_rng)
        early_sum[s] = clean[:, :, :n_early].sum(axis=2)
        # Store reference Raman as counts per frame to match time_series.
        gt_raman = (raman_s * config.frame_duration).astype(np.float32)
        n = len(raman_s)

        ds = xr.Dataset(
            {
                "time_series": (
                    ("sample", "wavenumber", "time"),
                    noisy.astype(np.float32),
                    _FRAMES,
                ),
                "intensity_clean": (
                    ("sample", "wavenumber", "time"),
                    clean.astype(np.float32),
                    _CLEAN,
                ),
                "gt_raman": (("sample", "wavenumber"), gt_raman, _GT_RAMAN),
                "gt_raman_sum": (("sample", "wavenumber"), gt_raman * n_early, _GT_RAMAN_SUM),
                "gt_late_mean": (
                    ("sample", "wavenumber"),
                    late_mean(clean[:, :, -n_end_frames:], late_drop_fraction).astype(np.float32),
                    _LATE_MEAN,
                ),
                "decay_rates_gt": (("sample", "fluorophore"), p.decay_rates[s], _RATES),
                "abundances_gt": (("sample", "fluorophore"), p.abundances[s], _ABUNDANCES),
                "fluorophore_bases_gt": (("sample", "fluorophore", "wavenumber"), bases, _BASES),
                "fluorophore_name": (
                    ("sample", "fluorophore"),
                    np.asarray(library_names)[p.fluorophore_index[s]],
                ),
                "labels": ("sample", labels[s]),
                "split": ("sample", split[s]),
                "lengths": ("sample", np.full(n, config.n_frames, dtype=np.int64)),
                "n_early_actual": ("sample", np.full(n, n_early, dtype=np.int32)),
            },
            coords={
                "sample": np.arange(s.start, s.stop),
                "wavenumber": np.asarray(shifts, dtype=np.float32),
                "time": times.astype(np.float32),
            },
            attrs=store_attrs,
        )
        if start == 0:
            ds.to_zarr(path, mode="w", zarr_format=2, encoding=_encoding(ds, chunk))
        else:
            ds.to_zarr(path, append_dim="sample", zarr_format=2)

    # One read-out for the whole exposure: read noise enters once.
    long_rng = np.random.default_rng(config.seed + 101)
    long = add_noise(early_sum, config.gain, config.read_noise, long_rng).astype(np.float32)
    ds = xr.Dataset({"input_long_exposure": (("sample", "wavenumber"), long, _LONG)}, attrs=store_attrs)
    ds.to_zarr(path, mode="a", zarr_format=2, encoding=_encoding(ds, chunk))
    return xr.open_zarr(path)


def make_measured_store(
    path: str | Path,
    frames: np.ndarray,
    lengths: np.ndarray,
    shifts: np.ndarray,
    times: np.ndarray,
    labels: np.ndarray,
    n_start_frames: int = 16,
    n_end_frames: int = 16,
    late_drop_fraction: float = 0.1,
    baseline_lam: float = 1e6,
    baseline_max_iter: int = 50,
    bad_pixel_threshold: float = 5.0,
    smoothing_window: int = 9,
    smoothing_order: int = 3,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    seed: int = 88,
    attrs: dict | None = None,
    chunk: int = 256,
) -> xr.Dataset:
    """Write measured, cleaned series as a Zarr (v2) store, with a reference Raman spectrum per series.

    The reference (gt_raman) is the mean of the last n_end_frames with bad pixels repaired and the background
    removed by IarPLS (Ye et al. 2020); gt_raman_smoothed is it after Savitzky-Golay smoothing. frames [N, W, T]
    are zero past each series' length. Returns the store, opened lazily.
    """
    n = np.asarray(lengths)
    if n.min() < n_end_frames:
        raise ValueError(f"Every series needs at least n_end_frames={n_end_frames} frames; the shortest has {n.min()}.")
    late = np.stack([f[:, k - n_end_frames : k] for f, k in zip(frames, n, strict=True)])
    late_mean_ = late_mean(late, late_drop_fraction).astype(np.float32)
    fixed = fix_bad_pixels(late_mean_, bad_pixel_threshold) if bad_pixel_threshold > 0 else late_mean_
    gt_raman = np.stack(
        [
            (y - whittaker.iarpls(y, lam=baseline_lam, max_iter=baseline_max_iter)[0]).astype(np.float32)
            for y in fixed.astype(np.float64)
        ]
    )
    gt_smoothed = savgol_filter(gt_raman, smoothing_window, smoothing_order, axis=-1).astype(np.float32)
    n_early = np.minimum(n_start_frames, n.astype(np.int32))
    early_sum = np.zeros(frames.shape[:2], dtype=np.float32)
    for k in np.unique(n_early):
        early_sum[n_early == k] = frames[n_early == k, :, :k].sum(axis=2)

    store_attrs = {
        "description": "Measured photobleaching Raman dataset (bleachlib)",
        "frame_duration_s": float(times[1] - times[0]),
        "n_start_frames": n_start_frames,
        "n_end_frames": n_end_frames,
        "baseline_method": "iarpls",
        "baseline_lam": baseline_lam,
        "baseline_max_iter": baseline_max_iter,
        "bad_pixel_threshold": bad_pixel_threshold,
        "late_end_drop_fraction": late_drop_fraction,
        "gt_smoothing_window": smoothing_window,
        "gt_smoothing_polyorder": smoothing_order,
    } | (attrs or {})
    sample = ("sample", "wavenumber")
    ds = xr.Dataset(
        {
            "time_series": (("sample", "wavenumber", "time"), frames.astype(np.float32), _MEASURED),
            "input_long_exposure": (sample, early_sum, _LONG_MEASURED),
            "gt_late_mean": (sample, late_mean_, _LATE_MEAN_MEASURED),
            "gt_raman": (sample, gt_raman, _GT_RAMAN_MEASURED),
            "gt_raman_sum": (sample, (gt_raman * n_early[:, None]).astype(np.float32), _GT_RAMAN_SUM),
            "gt_raman_smoothed": (sample, gt_smoothed, _GT_SMOOTHED),
            "gt_raman_sum_smoothed": (sample, (gt_smoothed * n_early[:, None]).astype(np.float32), _GT_RAMAN_SUM),
            "n_early_actual": ("sample", n_early),
            "lengths": ("sample", n),
            "labels": ("sample", np.asarray(labels)),
            "split": ("sample", assign_splits(np.asarray(labels), train_frac, val_frac, seed)),
        },
        coords={
            "sample": np.arange(len(frames)),
            "wavenumber": np.asarray(shifts, dtype=np.float32),
            "time": np.asarray(times, dtype=np.float32),
        },
        attrs=store_attrs,
    )
    ds.to_zarr(path, mode="w", zarr_format=2, encoding=_encoding(ds, min(chunk, len(frames))))
    return xr.open_zarr(path)


def _store_attrs(config, n_start_frames, n_end_frames, late_drop_fraction, extra):
    attrs = {
        "description": "Synthetic photobleaching Raman dataset (bleachlib)",
        "frame_duration_s": config.frame_duration,
        "n_start_frames": n_start_frames,
        "n_end_frames": n_end_frames,
        "late_end_drop_fraction": late_drop_fraction,
        # Noise parameters recorded for downstream evaluation (e.g. simulated long exposures).
        "noise_type": "poisson_gaussian",
        "poisson_noise_scale": config.gain,
        "gaussian_noise_scale": config.read_noise,
    }
    attrs |= {f"synthesis_{k}": list(v) if isinstance(v, tuple) else v for k, v in asdict(config).items()}
    return attrs | (extra or {})


def _encoding(ds: xr.Dataset, chunk: int) -> dict:
    compressor = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    return {
        name: {
            "chunks": tuple(chunk if d == "sample" else ds.sizes[d] for d in var.dims),
            "compressor": compressor,
        }
        for name, var in ds.data_vars.items()
    }


_FRAMES = {"description": "Noisy frames, the training input.", "units": "counts/frame"}
_CLEAN = {
    "description": "Noise-free forward model output. Reference only.",
    "units": "counts/frame",
}
_GT_RAMAN = {"description": "Raman contribution to each frame.", "units": "counts/frame"}
_GT_RAMAN_SUM = {"description": "gt_raman summed over n_early_actual frames.", "units": "counts"}
_LATE_MEAN = {
    "description": "Mean of the last n_end_frames noise-free frames.",
    "units": "counts/frame",
}
_LONG = {
    "description": "Single exposure over the first n_early_actual frames, read once.",
    "units": "counts",
}
_RATES = {"description": "Bleaching rates.", "units": "s^-1"}
_ABUNDANCES = {
    "description": "Peak emission rate of each fluorophore at t = 0.",
    "units": "counts/s",
}
_BASES = {"description": "Fluorophore emission spectra, peak-normalised."}
_MEASURED = {"description": "Dark-subtracted frames, cosmic rays removed; the training input.", "units": "counts/frame"}
_LONG_MEASURED = {"description": "The first n_early_actual frames summed.", "units": "counts"}
_LATE_MEAN_MEASURED = {"description": "Mean of the last n_end_frames frames.", "units": "counts/frame"}
_GT_RAMAN_MEASURED = {
    "description": "gt_late_mean, bad pixels repaired, IarPLS baseline removed.",
    "units": "counts/frame",
}
_GT_SMOOTHED = {"description": "gt_raman smoothed by Savitzky-Golay.", "units": "counts/frame"}
