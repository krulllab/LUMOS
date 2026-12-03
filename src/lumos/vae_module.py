"""Training: the loss, the optimiser and its schedule, and validation."""

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F

from lumos.physics import render
from lumos.vae import VAE

# Learning rates relative to the base rate; all other parameters use the base rate.
LR_MULTIPLIERS = {"noise": 10.0, "raman_amplitudes": 3.0, "mog_shape": 9.0, "mog_scales": 3.0}


class VAEModule(pl.LightningModule):
    """The VAE with its noise model and objective, on frames in units of the dataset std.

    Loss: Gaussian likelihood with variance alpha * signal + beta (both learnt), KL to a standard normal, and an
    L1 prior on the Raman spectrum per frame.
    """

    def __init__(
        self,
        n_wavenumbers,
        n_times_train=16,
        n_full_timepoints=None,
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
        learning_rate=5e-4,
        kl_weight=1.0,
        raman_l1_weight=0.1,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["time_values", "wavenumbers"])
        self.hparams["raman_shape"] = "voigt"  # marks checkpoints of this line shape for predict.load_model
        self.log_alpha = nn.Parameter(torch.tensor(-4.0))
        self.log_beta = nn.Parameter(torch.tensor(-6.0))
        # Full time axis, for the extrapolation loss.
        n_full = n_full_timepoints or n_times_train
        self.register_buffer(
            "t_full", torch.zeros(n_full) if time_values is None else torch.as_tensor(time_values, dtype=torch.float32)
        )
        self.model = VAE(
            n_wavenumbers,
            n_times_train,
            time_values=time_values,
            wavenumbers=wavenumbers,
            frame_duration=frame_duration,
            dataset_std=dataset_std,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            decoder_dim=decoder_dim,
            conv_channels=conv_channels,
            n_fluorophores=n_fluorophores,
            n_gaussian_components=n_gaussian_components,
            n_raman_peaks=n_raman_peaks,
            lambda_min=lambda_min,
        )

    @property
    def noise_alpha(self):
        return F.softplus(self.log_alpha) + 1e-6

    @property
    def noise_beta(self):
        return F.softplus(self.log_beta) + 1e-6

    def _param_groups(self):
        m, lr = self.model, self.hparams.learning_rate
        special = {
            "noise": [self.log_alpha, self.log_beta],
            "raman_amplitudes": list(m.decoder.head_raman_amplitudes.parameters()),
            "mog_shape": [m.mog_means, m.mog_logits],
            "mog_scales": [m.mog_log_scales],
        }
        taken = {id(p) for ps in special.values() for p in ps}
        base = [p for p in self.parameters() if id(p) not in taken]
        return [{"params": base, "lr": lr}] + [
            {"params": ps, "lr": lr * LR_MULTIPLIERS[name]} for name, ps in special.items()
        ]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self._param_groups(), lr=self.hparams.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs, eta_min=self.hparams.learning_rate * 1e-3
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    def _nll(self, target, recon):
        """Gaussian negative log likelihood per element under the learnt noise model."""
        # Poisson-Gaussian variance alpha * mu + beta (shot + read noise); clamp guards mu >= 0.
        var = (self.noise_alpha * recon.clamp(min=0.0) + self.noise_beta).clamp(min=1e-6)
        return (0.5 * (target - recon) ** 2 / var + 0.5 * var.log()).mean()

    def _kl(self, mu, logvar, n_elements):
        """KL to the standard normal, per element of the input."""
        return -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp()) / n_elements

    def training_step(self, batch, batch_idx):
        x = batch[:, :, : self.hparams.n_times_train]
        out = self.model(x)
        nll = self._nll(x, out.frames)
        kl = self._kl(out.mu, out.logvar, x.numel())
        # Convert Raman (counts/s) to dataset-std per-frame units so the L1 weight is scale-invariant across datasets.
        l1 = (out.raman * self.model.frame_duration).mean() / self.hparams.dataset_std
        loss = nll + self.hparams.kl_weight * kl + self.hparams.raman_l1_weight * l1

        fwhm_L, fwhm_G = self.model.line_widths()
        self.log_dict(
            {
                "train_loss": loss,
                "recon_loss": nll,
                "kld_loss": kl,
                "raman_l1_penalty": l1,
                "noise_alpha": self.noise_alpha,
                "noise_beta": self.noise_beta,
                "lambda_mean": out.rates.mean(),
                "fwhm_G": fwhm_G,
                "fwhm_L_mean": fwhm_L.mean(),
                "lr": self.optimizers().param_groups[0]["lr"],
            }
        )
        return loss

    def validation_step(self, batch, batch_idx):
        T = self.hparams.n_times_train
        x = batch[:, :, :T]
        out = self.model(x)
        nll = self._nll(x, out.frames)
        self.log("val_recon_loss", nll, prog_bar=True)
        self.log("val_loss", nll + self.hparams.kl_weight * self._kl(out.mu, out.logvar, x.numel()))
        # Frames after the window; logged, not part of the loss.
        n = min(batch.shape[-1], len(self.t_full))
        if n > T:
            future = render(
                out.raman, out.bases, out.amplitudes, out.rates, self.t_full[T:n], self.model.frame_duration
            )
            self.log("val_extrap_loss", F.mse_loss(future / self.hparams.dataset_std, batch[:, :, T:n]))
