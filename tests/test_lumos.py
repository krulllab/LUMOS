import numpy as np
import pytest
import torch
from scipy.signal import fftconvolve

import bleachlib
from lumos.evaluation import dataset_of
from lumos.metrics import dataset_peak_metrics, scale_invariant_psnr
from lumos.physics import render
from lumos.predict import decompose, load_model
from lumos.vae_module import VAEModule


def test_render_matches_bleachlib():
    rng = np.random.default_rng(0)
    raman, bases = rng.random((3, 20)), rng.random((3, 4, 20))
    abundances, rates = rng.random((3, 4)) * 10, rng.uniform(0.01, 30, (3, 4))
    times, frame = np.arange(16) * 0.1, 0.1
    expected = bleachlib.render(raman, bases, abundances, rates, times, frame)
    amplitudes = abundances * bleachlib.integration_factor(rates, frame)
    got = render(*(torch.as_tensor(a, dtype=torch.float64) for a in (raman, bases, amplitudes, rates, times)), frame)
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-10)


def _module(W=64, T=24):
    wn = np.linspace(400, 1800, W)
    return VAEModule(
        n_wavenumbers=W,
        n_times_train=16,
        n_full_timepoints=T,
        time_values=np.arange(T) * 0.1,
        wavenumbers=wn,
        dataset_std=2.0,
        n_raman_peaks=20,
    )


def test_every_parameter_in_one_group():
    m = _module()
    ids = [id(p) for g in m._param_groups() for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))


def test_forward_shapes_and_loss():
    m = _module()
    x = torch.rand(5, 64, 24)
    recon, mu, logvar, rates, amplitudes, raman, bases = m.model(x[:, :, :16])
    assert recon.shape == (5, 64, 16) and raman.shape == (5, 64) and bases.shape == (16, 64)
    assert (rates > 0).all() and (raman >= 0).all()
    m.log_dict = m.log = lambda *a, **k: None
    m.optimizers = lambda: type("O", (), {"param_groups": [{"lr": 0.0}]})()
    assert torch.isfinite(m.training_step(x, 0))


def test_window_longer_than_training_is_rejected():
    with pytest.raises(ValueError):
        _module().model(torch.rand(2, 64, 17))


def test_perfect_prediction_scores():
    wn = np.linspace(400, 1800, 400)
    gt = np.stack([np.exp(-0.5 * ((wn - c) / 4) ** 2) for c in (600, 900, 1200)]).sum(0)[None].repeat(3, 0)
    m = dataset_peak_metrics(gt, gt, wn, prominence=0.1, distance=3)
    assert m["ap"] == pytest.approx(1.0) and m["max_f1"] == pytest.approx(1.0) and m["mean_shift"] == 0.0
    assert scale_invariant_psnr(gt[0], 3 * gt[0] + 1) > 100


def test_line_matches_voigt():
    wn = np.linspace(400, 1800, 1401)
    m = _module(W=1401).model
    with torch.no_grad():
        m.peak_positions_raw.fill_(0.5)
        m.log_fwhm_L.fill_(np.log(np.expm1(2.0)))  # 3 cm^-1 with the one-channel floor
        m.log_fwhm_G.fill_(np.log(np.expm1(5.0)))  # 6 cm^-1
        amplitudes = torch.zeros(1, 20, dtype=torch.float32)
        amplitudes[0, 0] = 1.0
        got = m.raman(amplitudes)[0].double().numpy()
    fine = np.linspace(1000, 1200, 200001)  # brute-force convolution on a 0.001 cm^-1 grid
    gamma, sigma = 1.5, 6.0 / (2 * np.sqrt(2 * np.log(2)))
    lorentz = gamma / ((fine - 1100) ** 2 + gamma**2)
    gauss = np.exp(-0.5 * ((fine - 1100) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    conv = fftconvolve(lorentz, gauss, mode="same") * (fine[1] - fine[0])
    expected = np.interp(wn, fine, conv)
    window = (wn > 1050) & (wn < 1150)
    np.testing.assert_allclose(got[window], expected[window], atol=2e-4 * expected.max())


def test_checkpoint_roundtrip_and_decompose(tmp_path):
    m = _module()
    ckpt = tmp_path / "last.ckpt"
    torch.save({"hyper_parameters": dict(m.hparams), "state_dict": m.state_dict()}, ckpt)
    loaded = load_model(tmp_path, device="cpu")
    series = np.random.default_rng(0).random((4, 64, 24)).astype(np.float32)
    out = decompose(loaded, series)
    assert out["raman"].shape == (4, 64) and out["decay"].shape == (4, 16) and out["amplitude"].shape == (4, 16)
    with torch.no_grad():
        ref = m.model.eval()(torch.as_tensor(series[:, :, :16]) / m.model.dataset_std, sample=False)
    np.testing.assert_allclose(out["raman"], ref.raman.numpy(), rtol=1e-6)

    bad = tmp_path / "conv.ckpt"
    hp = dict(m.hparams)
    hp.pop("raman_shape")
    torch.save({"hyper_parameters": hp, "state_dict": m.state_dict()}, bad)
    with pytest.raises(ValueError, match="raman_shape"):
        load_model(bad, device="cpu")


def test_dataset_of():
    assert dataset_of("data/glasgow_16_trimmed_smoothed.zarr") == "glasgow"
    assert dataset_of("glasgow.zarr") == "glasgow"
