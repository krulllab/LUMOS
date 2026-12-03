"""Forward model for photobleaching Raman time series.

Each frame n of duration T integrates a static Raman spectrum plus decaying
fluorescence:

    Y_n(nu) = S(nu) T + sum_i w_i B_i(nu) exp(-lambda_i t_n) (1 - exp(-lambda_i T)) / lambda_i

S is the Raman emission rate (counts/s), w_i the peak emission rate of fluorophore
i at t = 0, B_i its peak-normalised spectrum and lambda_i its bleaching rate
(s^-1). t_n is the start of frame n. Integrating over the frame, rather than
sampling at t_n, matters for fast fluorophores: a component with lambda T >> 1
bleaches within the first frame and contributes little to it.
"""

import numpy as np


def integration_factor(decay_rates: np.ndarray, frame_duration: float) -> np.ndarray:
    """Integral of exp(-lambda t) over one frame, (1 - exp(-lambda T)) / lambda."""
    # expm1 keeps precision when lambda T is small.
    return -np.expm1(-decay_rates * frame_duration) / decay_rates


def render(
    raman: np.ndarray,
    bases: np.ndarray,
    abundances: np.ndarray,
    decay_rates: np.ndarray,
    times: np.ndarray,
    frame_duration: float,
) -> np.ndarray:
    """Noise-free frames in counts per frame.

    Parameters
    ----------
    raman : [N, W] Raman emission rate.
    bases : [N, F, W] peak-normalised fluorophore spectra.
    abundances : [N, F] peak emission rate of each fluorophore at t = 0.
    decay_rates : [N, F] bleaching rates (s^-1).
    times : [T] frame start times (s).
    frame_duration : exposure of one frame (s).

    Returns
    -------
    [N, W, T] float64.
    """
    rates = np.asarray(decay_rates, dtype=np.float64)
    amplitude = abundances * integration_factor(rates, frame_duration)  # [N, F]
    weighted = amplitude[:, :, None] * bases  # [N, F, W]
    decay = np.exp(-rates[:, :, None] * times)  # [N, F, T]
    fluorescence = weighted.transpose(0, 2, 1) @ decay  # [N, W, T]
    return np.asarray(raman, dtype=np.float64)[:, :, None] * frame_duration + fluorescence


def add_noise(signal: np.ndarray, gain: float, read_noise: float, rng: np.random.Generator) -> np.ndarray:
    """Shot noise plus Gaussian read noise.

    ``gain`` is detected photons per count, so the shot noise variance is
    signal / gain; ``read_noise`` is the read-out standard deviation in counts.
    Negative values are kept, as a dark-subtracted detector produces them.
    """
    shot = rng.poisson(gain * np.maximum(signal, 0)) / gain
    return shot + rng.normal(0.0, read_noise, signal.shape)
