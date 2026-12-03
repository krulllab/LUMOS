"""The LUMOS VAE. The encoder maps the first frames to a latent; the decoder maps it to the parameters of the
forward model (physics.render), which reconstructs the frames.

Per sample: the Raman peak amplitudes, and each fluorophore's amplitude and bleaching rate. Shared across the
dataset: the peak positions and widths, and the fluorophore spectra.
"""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from lumos.physics import render

_EPS = 1e-4
_MOG_SCALE_FLOOR = 0.3  # minimum fluorophore Gaussian std in normalised [-1, 1] shift units
_POOLED_CHANNELS = 16  # encoder features are pooled to this many wavenumber bins


def _weideman_coefficients(n=32):
    """Coefficients of Weideman's (1994) rational approximation to the Faddeeva function."""
    m = 2 * n
    k = torch.arange(-m + 1, m, dtype=torch.float64)
    scale = math.sqrt(n / math.sqrt(2))
    t = scale * torch.tan(k * math.pi / (2 * m))
    f = torch.cat([torch.zeros(1, dtype=torch.float64), torch.exp(-(t**2)) * (scale**2 + t**2)])
    a = torch.fft.fft(torch.fft.fftshift(f, dim=0)).real / (2 * m)
    return scale, a[1 : n + 1].flip(0).tolist()


_WEIDEMAN = _weideman_coefficients()


def faddeeva(z):
    """w(z) = exp(-z^2) erfc(-iz) for Im z >= 0, to about 1e-6 in single precision."""
    scale, coeffs = _WEIDEMAN
    denom = scale - 1j * z
    ratio = (scale + 1j * z) / denom
    poly = torch.zeros_like(ratio)
    for c in coeffs:
        poly = poly * ratio + c
    return 2 * poly / denom**2 + (1 / math.sqrt(math.pi)) / denom


class Output(NamedTuple):
    frames: torch.Tensor  # [B, W, T] reconstruction, dataset-std units
    mu: torch.Tensor  # [B, latent] posterior mean
    logvar: torch.Tensor  # [B, latent] posterior log variance
    rates: torch.Tensor  # [B, F] bleaching rates, s^-1
    amplitudes: torch.Tensor  # [B, F] fluorophore amplitudes, counts per frame
    raman: torch.Tensor  # [B, W] Raman spectrum, counts/s
    bases: torch.Tensor  # [F, W] fluorophore spectra, L2-normalised


def _inverse_softplus(x):
    return math.log(math.expm1(max(x, _EPS)))


class VAE(nn.Module):
    """Inputs and frames are in units of the dataset std; the Raman output is in counts/s.

    time_values: frame start times (s) of at least n_times_train frames. wavenumbers: the store's axis (cm^-1).
    """

    def __init__(
        self,
        n_wavenumbers,
        n_times_train,
        time_values=None,
        wavenumbers=None,
        frame_duration=0.1,
        dataset_std=1.0,
        latent_dim=128,
        hidden_dim=512,
        decoder_dim=256,
        conv_channels="64,128,256,512",
        n_fluorophores=16,
        n_gaussian_components=3,
        n_raman_peaks=300,
        lambda_min=0.001,
    ):
        super().__init__()
        self.frame_duration = frame_duration
        self.dataset_std = dataset_std
        self.lambda_min = lambda_min
        self.n_times_train = n_times_train

        # Placeholders when loading a checkpoint.
        t = (
            torch.zeros(n_times_train)
            if time_values is None
            else torch.as_tensor(time_values, dtype=torch.float32)[:n_times_train]
        )
        wn = (
            torch.linspace(400, 1800, n_wavenumbers)
            if wavenumbers is None
            else torch.as_tensor(wavenumbers, dtype=torch.float32)
        )
        self.register_buffer("t", t)
        self.register_buffer("wavenumbers", wn)
        # Coordinates scaled to [-1, 1] for the encoder and the fluorophore spectra.
        self.register_buffer("wn_norm", 2.0 * (wn - wn.min()) / (wn.max() - wn.min() + 1e-8) - 1.0)
        self.register_buffer("t_norm_full", 2.0 * (t - t[0]) / (t[-1] - t[0] + 1e-8) - 1.0)

        # Raman peaks start evenly spaced, as wide as their spacing, with a 4-channel Gaussian
        # (line_widths adds a one-channel floor).
        span = float(wn.max() - wn.min())
        spacing = float(torch.diff(wn).abs().max())
        self.peak_positions_raw = nn.Parameter(torch.linspace(0.0, 1.0, n_raman_peaks))
        self.log_fwhm_L = nn.Parameter(torch.full((n_raman_peaks,), _inverse_softplus(span / n_raman_peaks - spacing)))
        self.log_fwhm_G = nn.Parameter(torch.tensor(_inverse_softplus(3.0 * spacing)))

        # Fluorophore spectra: mixtures of Gaussians on the normalised axis.
        centres = torch.linspace(-1.0, 1.0, n_fluorophores)
        share = 2.0 / n_fluorophores
        offsets = (
            torch.zeros(1)
            if n_gaussian_components == 1
            else torch.linspace(-share / 2, share / 2, n_gaussian_components)
        )
        self.mog_means = nn.Parameter(centres[:, None] + offsets[None, :])
        self.mog_log_scales = nn.Parameter(torch.zeros(n_fluorophores, n_gaussian_components))
        self.mog_logits = nn.Parameter(torch.zeros(n_fluorophores, n_gaussian_components))

        channels = (
            tuple(int(c) for c in conv_channels.split(",")) if isinstance(conv_channels, str) else tuple(conv_channels)
        )
        self.encoder = Encoder(hidden_dim, latent_dim, channels)
        self.decoder = Decoder(latent_dim, decoder_dim, n_fluorophores, n_raman_peaks)

        # Initial rates log-spaced from one per window to one per frame; invert softplus + lambda_min for the bias.
        t_span = float(t[-1] - t[0]) if n_times_train > 1 else frame_duration
        rates = torch.logspace(
            math.log10(1.0 / max(t_span, frame_duration)), math.log10(1.0 / frame_duration), n_fluorophores
        )
        self.decoder.head_lambda.bias.data.copy_(torch.log(torch.expm1((rates - lambda_min).clamp(min=_EPS))))

    @property
    def bases(self):
        """Fluorophore spectra [F, W], L2-normalised."""
        weights = F.softmax(self.mog_logits, dim=-1)
        scales = self.mog_log_scales.exp() + _MOG_SCALE_FLOOR
        diff = self.wn_norm[None, None, :] - self.mog_means[:, :, None]
        bases = (weights[:, :, None] * torch.exp(-0.5 * (diff / scales[:, :, None]) ** 2)).sum(1)
        return bases / bases.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def line_widths(self):
        """Lorentzian FWHM per peak and the shared Gaussian FWHM, in cm^-1, at least one channel."""
        floor = torch.diff(self.wavenumbers).abs().max()
        return F.softplus(self.log_fwhm_L) + floor, F.softplus(self.log_fwhm_G) + floor

    def raman(self, amplitudes, wavenumbers=None):
        """Raman spectrum [B, W]: one Voigt line per peak (a Lorentzian convolved with the shared Gaussian),
        evaluated exactly at each wavenumber (default the store's axis). Each line has area pi per unit
        amplitude."""
        wn = self.wavenumbers
        x0 = wn.min() + (wn.max() - wn.min()) * self.peak_positions_raw.clamp(0.0, 1.0)
        at = wn if wavenumbers is None else torch.as_tensor(wavenumbers, dtype=wn.dtype, device=wn.device)
        fwhm_L, fwhm_G = self.line_widths()
        sigma = fwhm_G / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        # Voigt profile V(dx; sigma, gamma) = Re[w((dx + i*gamma) / (sigma*sqrt(2)))] / (sigma*sqrt(2*pi));
        # scaled by pi so each line has area pi per unit amplitude.
        z = ((at[None, :] - x0[:, None]) + 1j * (fwhm_L / 2.0)[:, None]) / (sigma * math.sqrt(2.0))
        profile = faddeeva(z).real * (math.pi / (sigma * math.sqrt(2.0 * math.pi)))
        return amplitudes @ profile.to(amplitudes.dtype)

    def forward(self, x, sample=None) -> Output:
        """x [B, W, T] in dataset-std units, T <= n_times_train. The latent is sampled in training, the posterior
        mean otherwise, unless `sample` says which."""
        T = x.shape[-1]
        if self.n_times_train < T:
            raise ValueError(f"Got {T} frames; the model encodes at most {self.n_times_train}.")
        mu, logvar = self.encoder(x, self.wn_norm, self.t_norm_full[:T])
        sample = self.training if sample is None else sample
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu

        rates_raw, raman_raw, amplitudes_raw = self.decoder(z)
        rates = F.softplus(rates_raw) + self.lambda_min
        # Decoder outputs are in dataset-std per-frame units; convert to counts/s (Raman) and counts/frame.
        raman = self.raman(F.softplus(raman_raw)) * self.dataset_std / self.frame_duration
        amplitudes = F.softplus(amplitudes_raw) * self.dataset_std
        bases = self.bases
        frames = render(raman, bases, amplitudes, rates, self.t[:T], self.frame_duration)
        # Rescale rendered counts back to dataset-std units to match the input and loss.
        return Output(frames / self.dataset_std, mu, logvar, rates, amplitudes, raman, bases)


class Encoder(nn.Module):
    """2D convolutions over (wavenumber, time) of the signal and two coordinate channels, pooled to a fixed size."""

    def __init__(self, hidden_dim, latent_dim, channels=(64, 128, 256, 512)):
        super().__init__()
        layers, c_in = [], 3
        for c_out, k, p in zip(channels, (7, 7, 5, 5), (3, 3, 2, 2), strict=True):
            layers += [nn.Conv2d(c_in, c_out, kernel_size=(k, 3), stride=(2, 1), padding=(p, 1)), nn.LeakyReLU(0.2)]
            c_in = c_out
        self.conv_net = nn.Sequential(*layers)
        self.fc_net = nn.Sequential(nn.Linear(channels[-1] * _POOLED_CHANNELS, hidden_dim), nn.LeakyReLU(0.2))
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, x, wn_norm, t_norm):
        B, W, T = x.shape
        # Clip negative dark-subtracted counts at the encoder input; the likelihood target keeps them.
        x_in = torch.cat(
            [
                F.relu(x)[:, None],
                wn_norm.view(1, 1, W, 1).expand(B, 1, W, T),
                t_norm.view(1, 1, 1, T).expand(B, 1, W, T),
            ],
            dim=1,
        )
        h = F.adaptive_avg_pool2d(self.conv_net(x_in), (_POOLED_CHANNELS, 1)).flatten(1)
        h = self.fc_net(h)
        logvar = self.fc_logvar(h)
        # Soft-clamp logvar outside [-20, 10] with slope 0.01 to keep exp(logvar) finite without zero gradients.
        logvar = torch.where(
            logvar > 10.0,
            10.0 + 0.01 * (logvar - 10.0),
            torch.where(logvar < -20.0, -20.0 + 0.01 * (logvar + 20.0), logvar),
        )
        return self.fc_mu(h), logvar


def _dense(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.LeakyReLU(0.2))


class Decoder(nn.Module):
    """A shared trunk, then one branch each for the decay rates, fluorophore amplitudes and Raman peaks."""

    def __init__(self, latent_dim, width, n_fluorophores, n_raman_peaks):
        super().__init__()
        self.trunk_shared = _dense(latent_dim, width)
        self.trunk_lambda = _dense(width, width)
        self.trunk_abundance = _dense(width, width)
        self.trunk_raman = _dense(width, width)
        self.head_lambda = nn.Linear(width, n_fluorophores)
        self.head_abundance = nn.Linear(width, n_fluorophores)
        self.head_raman_amplitudes = nn.Linear(width, n_raman_peaks)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, z):
        h = self.trunk_shared(z)
        return (
            self.head_lambda(self.trunk_lambda(h)),
            self.head_raman_amplitudes(self.trunk_raman(h)),
            self.head_abundance(self.trunk_abundance(h)),
        )
