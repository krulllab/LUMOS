"""Spectral inputs: fluorophore emission libraries and Raman references."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pybaselines.whittaker import iarpls
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


def wavelength_to_shift(wavelength_nm: np.ndarray, laser_nm: float) -> np.ndarray:
    """Raman shift (cm^-1) of light at ``wavelength_nm`` under ``laser_nm`` excitation."""
    return 1e7 / laser_nm - 1e7 / np.asarray(wavelength_nm, dtype=float)


def peak_normalise(spectra: np.ndarray) -> np.ndarray:
    """Scale each spectrum (last axis) to a peak of 1; all-zero spectra are left as is."""
    peak = spectra.max(axis=-1, keepdims=True)
    return spectra / np.where(peak > 0, peak, 1)


def read_fpbase_csv(
    path: str,
    laser_nm: float = 532.0,
    shift_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Emission spectra from an FPbase CSV export, on a Raman shift axis.

    The CSV has a wavelength column (nm) followed by one column per spectrum,
    named "<protein> em|ex|2p|ab"; only emission columns are kept.

    Returns
    -------
    spectra : [K, W] emission spectra, missing values set to zero.
    shifts : [W] ascending Raman shift (cm^-1).
    names : [K] column names.
    """
    df = pd.read_csv(path)
    names = [c for c in df.columns[1:] if c.endswith(" em") and df[c].fillna(0).any()]
    shifts = wavelength_to_shift(df.iloc[:, 0].to_numpy(), laser_nm)
    spectra = df[names].fillna(0).to_numpy(dtype=float).T

    order = np.argsort(shifts)
    shifts, spectra = shifts[order], spectra[:, order]
    if shift_range is not None:
        keep = (shifts >= shift_range[0]) & (shifts <= shift_range[1])
        shifts, spectra = shifts[keep], spectra[:, keep]
    return spectra, shifts, np.asarray(names)


def resample_spectra(
    spectra: np.ndarray,
    shifts: np.ndarray,
    target: np.ndarray,
    smooth_sigma: float = 0.0,
) -> np.ndarray:
    """Interpolate spectra onto ``target`` and peak-normalise them.

    PCHIP does not overshoot between samples, which suits smooth emission
    spectra on a coarse grid. ``smooth_sigma`` (cm^-1) applies a Gaussian
    filter after interpolation; ``target`` must be ascending and evenly spaced.
    """
    out = PchipInterpolator(shifts, spectra, axis=1, extrapolate=True)(target)
    if smooth_sigma > 0:
        out = gaussian_filter1d(out, smooth_sigma / np.diff(target).mean(), axis=1)
    return peak_normalise(np.maximum(out, 0.0))


def prepare_raman(
    spectra: np.ndarray,
    shifts: np.ndarray,
    shift_range: tuple[float, float] = (400.0, 1800.0),
    baseline_lam: float | None = None,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop, optionally baseline-correct, and peak-normalise reference Raman spectra.

    Baselines are fit with IARPLS (smoothness ``baseline_lam``) to remove
    residual fluorescence already present in the reference. Negative values are
    clipped: the forward model adds the spectrum as an emission rate, which
    cannot be negative.

    Returns
    -------
    spectra : [N, W] float32, peak 1.
    shifts : [W] float32.
    """
    keep = (shifts >= shift_range[0]) & (shifts <= shift_range[1])
    spectra = np.asarray(spectra[:, keep], dtype=np.float32)
    if baseline_lam is not None:
        spectra = np.stack(Parallel(n_jobs=n_jobs)(delayed(_subtract_baseline)(y, baseline_lam) for y in spectra))
    return peak_normalise(np.maximum(spectra, 0)), np.asarray(shifts[keep], np.float32)


def _subtract_baseline(y: np.ndarray, lam: float) -> np.ndarray:
    y = y.astype(np.float64)
    baseline, _ = iarpls(y, lam=lam, max_iter=50)
    return (y - baseline).astype(np.float32)
