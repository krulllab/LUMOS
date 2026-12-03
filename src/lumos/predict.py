"""Load a trained model and decompose series with it."""

import inspect
from pathlib import Path

import numpy as np
import torch

from lumos.vae_module import VAEModule

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters of the development code that this model fixes; checkpoints with other values are rejected.
_REQUIRED = {
    "raman_shape": "voigt",
    "decay": "exp",
    "pe_wn": "linear",
    "pe_t": "linear",
    "posterior_rank": 0,
    "raman_latent_dims": 0,
    "fluor_plateau": 0.0,
    "fluor_reach": 0.0,
    "fwhm_G": 0.0,
    "fwhm_G_px": 0.0,
    "pool_spectral": 16,
    "pool_time": 1,
    "fixed_bases": False,
}


def load_model(run, device=DEVICE):
    """The VAE of a run directory (its last.ckpt) or of a checkpoint file, in eval mode."""
    path = Path(run)
    path = path / "last.ckpt" if path.is_dir() else path
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    found = {k: hp.get(k, v) for k, v in _REQUIRED.items()} | {"raman_shape": hp.get("raman_shape", "conv")}
    other = {k: v for k, v in found.items() if v != _REQUIRED[k]}
    if other:
        raise ValueError(f"{path} was trained with options this code does not have: {other}")
    accepted = set(inspect.signature(VAEModule.__init__).parameters) - {"self"}
    module = VAEModule(**{k: v for k, v in hp.items() if k in accepted})
    module.load_state_dict(ckpt["state_dict"])
    return module.model.to(device).eval()


@torch.no_grad()
def decompose(vae, series, n_frames=None, batch=64):
    """Posterior-mean decomposition of the first n_frames of series [N, W, T] in counts (default: the training
    window). Returns the Raman spectrum [N, W] in counts/s, decay rates [N, F] in s^-1 and fluorophore
    amplitudes [N, F] in counts per frame."""
    n_frames = n_frames or vae.n_times_train
    device = next(vae.parameters()).device
    out = {"raman": [], "decay": [], "amplitude": []}
    for i in range(0, len(series), batch):
        # Normalise raw counts to the model's dataset-std input units.
        x = torch.as_tensor(series[i : i + batch, :, :n_frames], dtype=torch.float32, device=device) / vae.dataset_std
        o = vae(x, sample=False)
        for key, value in zip(out, (o.raman, o.rates, o.amplitudes), strict=True):
            out[key].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
