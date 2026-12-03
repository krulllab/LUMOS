"""Artefact removal for measured photobleaching series: cosmic rays, spots that do not decay steadily, and
single bad detector pixels."""

import numpy as np
from scipy.ndimage import median_filter


def remove_cosmic_rays(frames, threshold=20.0, window=5):
    """Replace, in place, pixels far above a median filter along the shift axis by the filtered value.

    frames [N, W, T]. A pixel is a cosmic ray when its residual from the median exceeds threshold in robust
    z-score (median absolute deviation over the shifts of its frame). Returns the number replaced.
    """
    ref = median_filter(frames, size=(1, window, 1))
    residual = frames - ref
    med = np.median(residual, axis=1, keepdims=True)
    mad = np.median(np.abs(residual - med), axis=1, keepdims=True)
    # 0.6745 = Phi^-1(0.75) scales the MAD to a normal standard deviation.
    hit = 0.6745 * (residual - med) / (mad + 1e-8) > threshold
    frames[hit] = ref[hit]
    return int(hit.sum())


def steady_decay(frames, lengths, allowed_recovery=0.01, allowed_spike=0.01, smoothing=3):
    """Which spots bleach steadily: True unless the mean intensity ever recovers or jumps.

    Recovery: the mean intensity, smoothed over `smoothing` frames, rising above its running minimum by more
    than allowed_recovery of its range. Spike: a frame-to-frame rise above allowed_spike of the range. Flat
    profiles fail.
    """
    keep = np.ones(len(frames), dtype=bool)
    for i, n in enumerate(lengths):
        profile = frames[i, :, :n].mean(axis=0)
        span = profile.max() - profile.min()
        if span <= 0:
            keep[i] = False
            continue
        smooth = np.convolve(profile, np.ones(smoothing) / smoothing, mode="valid")
        recovery = (smooth - np.minimum.accumulate(smooth)).max() / span
        spike = np.diff(profile).max() / span
        keep[i] = recovery <= allowed_recovery and spike <= allowed_spike
    return keep


def fix_bad_pixels(spectra, threshold=5.0, window=7):
    """Spectra [N, W] with single-pixel outliers, up or down, interpolated from their neighbours.

    A pixel is an outlier when its residual from a median filter along the spectrum exceeds threshold in robust
    z-score.
    """
    spectra = spectra.copy()
    residual = spectra - median_filter(spectra, size=(1, window))
    med = np.median(residual, axis=1, keepdims=True)
    mad = np.median(np.abs(residual - med), axis=1, keepdims=True) + 1e-10
    # 1.4826 = 1 / Phi^-1(0.75) scales the MAD to a normal standard deviation.
    bad = np.abs((residual - med) / (1.4826 * mad)) > threshold
    for i in np.where(bad.any(axis=1))[0]:
        good = np.where(~bad[i])[0]
        if len(good) >= 2:
            spectra[i, bad[i]] = np.interp(np.where(bad[i])[0], good, spectra[i, good])
    return spectra
