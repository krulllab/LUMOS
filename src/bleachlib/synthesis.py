"""Random draws of the per-sample forward-model parameters."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SynthesisConfig:
    """Acquisition, sampling and noise settings.

    Decay rates (s^-1) are drawn so each sample mixes timescales: with three
    fluorophores, one each from the slow, medium and fast range, in random
    order. Abundances set the fluorescence to Raman ratio at t = 0, the sum of
    fluorophore peak rates over the Raman peak rate, uniformly in ``fr_ratio``;
    ``weight_range`` sets the relative weights within that total.
    """

    n_fluorophores: int = 3
    frame_duration: float = 0.1  # s, also the frame spacing
    n_frames: int = 101
    decay_slow: tuple[float, float] = (0.05, 0.3)
    decay_medium: tuple[float, float] = (0.3, 1.0)
    decay_fast: tuple[float, float] = (1.0, 5.0)
    fr_ratio: tuple[float, float] = (3.0, 15.0)
    weight_range: tuple[float, float] = (0.5, 2.0)
    gain: float = 400.0  # detected photons per count
    read_noise: float = 0.01  # counts, standard deviation
    seed: int = 88


@dataclass(frozen=True)
class Parameters:
    """Ground truth for each synthetic sample."""

    raman_index: np.ndarray  # [N] row of the Raman library
    fluorophore_index: np.ndarray  # [N, F] rows of the fluorophore library
    decay_rates: np.ndarray  # [N, F] s^-1
    abundances: np.ndarray  # [N, F] peak emission rate at t = 0


def sample_parameters(raman: np.ndarray, n_library: int, n_samples: int, config: SynthesisConfig) -> Parameters:
    """Draw a Raman spectrum, fluorophores, decay rates and abundances per sample.

    Raman spectra are used once each in random order when ``n_samples`` equals
    the library size, otherwise drawn without replacement (fewer) or with
    replacement (more). Each sample gets ``n_fluorophores`` distinct
    fluorophores from a library of ``n_library`` peak-normalised spectra.
    """
    n_f = config.n_fluorophores
    if n_f > n_library:
        raise ValueError(f"n_fluorophores={n_f} exceeds the library size {n_library}")
    rng = np.random.default_rng(config.seed)
    n_raman = len(raman)

    if n_samples == n_raman:
        raman_index = rng.permutation(n_raman)
    else:
        raman_index = rng.choice(n_raman, n_samples, replace=n_samples > n_raman)

    # The n_f lowest of n_library uniform scores is a draw without replacement.
    # kth = n_f, not n_f - 1, reproduces the paper datasets' fluorophore order.
    scores = rng.random((n_samples, n_library))
    fluorophore_index = np.argpartition(scores, min(n_f, n_library - 1), axis=1)[:, :n_f]

    # Split n_f evenly across slow, medium and fast ranges, then permute per sample.
    counts = ((n_f + 2) // 3, (n_f + 1) // 3, n_f // 3)
    ranges = (config.decay_slow, config.decay_medium, config.decay_fast)
    columns = [rng.uniform(*r, n_samples) for r, k in zip(ranges, counts, strict=True) for _ in range(k)]
    rates = np.stack(columns, axis=1).astype(np.float32)
    decay_rates = np.take_along_axis(rates, rng.random((n_samples, n_f)).argsort(axis=1), axis=1)

    # Scale fluorophore abundances so their summed peaks equal fr_ratio times the Raman peak.
    fr_ratio = rng.uniform(*config.fr_ratio, n_samples)
    weights = rng.uniform(*config.weight_range, (n_samples, n_f))
    raman_peak = raman[raman_index].max(axis=1)
    total = np.where(raman_peak > 0, fr_ratio * raman_peak, fr_ratio)
    abundances = (weights * (total / weights.sum(axis=1))[:, None]).astype(np.float32)

    return Parameters(raman_index, fluorophore_index, decay_rates, abundances)
