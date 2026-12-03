import numpy as np
import pytest
from scipy.integrate import quad

from bleachlib import (
    SynthesisConfig,
    add_noise,
    assign_splits,
    integration_factor,
    make_store,
    render,
    resample_spectra,
    sample_parameters,
)


def _toy_inputs(n_raman=40, n_library=6, n_shifts=50, seed=0):
    rng = np.random.default_rng(seed)
    shifts = np.linspace(400, 1800, n_shifts, dtype=np.float32)
    raman = rng.random((n_raman, n_shifts)).astype(np.float32)
    raman /= raman.max(axis=1, keepdims=True)
    centres = rng.uniform(400, 1800, n_library)
    library = np.exp(-0.5 * ((shifts - centres[:, None]) / 300) ** 2)
    library /= library.max(axis=1, keepdims=True)
    labels = np.array(["a", "b"])[np.arange(n_raman) % 2]
    names = np.array([f"dye{i}" for i in range(n_library)])
    return raman, shifts, labels, library, names


def test_integration_factor_small_rate_limit():
    assert integration_factor(np.array([1e-12]), 0.1)[0] == pytest.approx(0.1)


def test_render_matches_frame_integral():
    raman = np.array([[0.3, 1.0]])
    bases = np.array([[[1.0, 0.2], [0.5, 1.0]]])
    abundances = np.array([[2.0, 5.0]])
    rates = np.array([[0.2, 30.0]])
    times = np.array([0.0, 0.1, 1.0])
    T = 0.1
    frames = render(raman, bases, abundances, rates, times, T)

    for w in range(2):
        for n, t in enumerate(times):

            def rate(s, w=w):
                return raman[0, w] + sum(abundances[0, i] * bases[0, i, w] * np.exp(-rates[0, i] * s) for i in range(2))

            assert frames[0, w, n] == pytest.approx(quad(rate, t, t + T)[0], rel=1e-10)


def test_noise_moments():
    signal = np.full(200_000, 0.5)
    noisy = add_noise(signal, gain=400.0, read_noise=0.01, rng=np.random.default_rng(1))
    assert noisy.mean() == pytest.approx(0.5, abs=1e-3)
    assert noisy.var() == pytest.approx(0.5 / 400 + 0.01**2, rel=0.02)


def test_sample_parameters():
    raman, _, _, library, _ = _toy_inputs()
    config = SynthesisConfig()
    p = sample_parameters(raman, len(library), 100, config)

    assert np.all(np.sort(p.fluorophore_index, axis=1)[:, 1:] != np.sort(p.fluorophore_index, axis=1)[:, :-1])
    rates = np.sort(p.decay_rates, axis=1)
    for band, (lo, hi) in enumerate((config.decay_slow, config.decay_medium, config.decay_fast)):
        assert np.all((rates[:, band] >= lo) & (rates[:, band] <= hi))
    ratio = p.abundances.sum(axis=1) / raman[p.raman_index].max(axis=1)
    assert np.all((ratio >= 3.0 - 1e-5) & (ratio <= 15.0 + 1e-5))

    again = sample_parameters(raman, len(library), 100, config)
    assert np.array_equal(p.abundances, again.abundances)


def test_resample_spectra_peak_normalised():
    shifts = np.linspace(0, 2000, 60)
    spectra = np.exp(-0.5 * ((shifts - 900) / 200) ** 2)[None] * 3.0
    out = resample_spectra(spectra, shifts, np.linspace(400, 1800, 200), smooth_sigma=50.0)
    assert out.max() == pytest.approx(1.0) and out.min() >= 0


def test_assign_splits_fractions():
    labels = np.repeat(["a", "b", "c", "d"], 50)
    split = assign_splits(labels)
    assert (split == "train").sum() == 140 and (split == "val").sum() == 20
    for c in "abcd":
        assert (split[labels == c] == "train").sum() == 35


def test_make_store(tmp_path):
    raman, shifts, labels, library, names = _toy_inputs()
    config = SynthesisConfig(n_frames=30)
    ds = make_store(tmp_path / "toy.zarr", raman, shifts, labels, library, names, config, chunk=16)

    n, w, t = len(raman), len(shifts), config.n_frames
    assert ds["time_series"].shape == (n, w, t)
    assert ds["fluorophore_bases_gt"].shape == (n, 3, w)
    assert ds.attrs["frame_duration_s"] == config.frame_duration
    assert ds.attrs["poisson_noise_scale"] == config.gain

    clean = ds["intensity_clean"].values
    p = sample_parameters(raman, len(library), n, config)
    expected = render(
        raman[p.raman_index],
        library[p.fluorophore_index].astype(np.float32),
        p.abundances,
        p.decay_rates,
        config.frame_duration * np.arange(t),
        config.frame_duration,
    )
    np.testing.assert_allclose(clean, expected, rtol=1e-6)
    np.testing.assert_allclose(ds["gt_raman"].values, raman[p.raman_index] * config.frame_duration, rtol=1e-6)
    assert np.array_equal(ds["fluorophore_name"].values, names[p.fluorophore_index])
    # A single read-out: shot noise of the summed signal plus read noise once.
    early = clean[:, :, :16].sum(axis=2)
    z = (ds["input_long_exposure"].values - early) / np.sqrt(early / config.gain + config.read_noise**2)
    assert z.std() == pytest.approx(1.0, abs=0.05)


def test_cleaning_removes_artefacts():
    from bleachlib import fix_bad_pixels, remove_cosmic_rays, steady_decay

    rng = np.random.default_rng(0)
    t = np.arange(120)
    decay = 100 + 50 * np.exp(-t / 30)
    frames = (decay[None, None, :] + rng.normal(0, 1, (2, 80, 120))).astype(np.float32)
    frames[0, 40, 10] += 500
    assert remove_cosmic_rays(frames) >= 1 and frames[0, 40, 10] < 200
    frames[1, :, 60:] += 20  # the second spot brightens halfway
    assert steady_decay(frames, np.array([120, 120]), allowed_spike=0.2).tolist() == [True, False]
    spectrum = np.ones((1, 50)) + rng.normal(0, 0.01, (1, 50))
    spectrum[0, 25] = 0.0
    assert abs(fix_bad_pixels(spectrum)[0, 25] - 1) < 0.05
