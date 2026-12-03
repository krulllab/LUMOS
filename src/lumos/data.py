"""Training data from a processed Zarr store.

Training uses the first n_times_train frames of the train and test series, validation the val series. Reference
spectra in the store are not read.
"""

import numpy as np
import pytorch_lightning as pl
import torch
import xarray as xr
from torch.utils.data import DataLoader


class ZarrDataModule(pl.LightningDataModule):
    """Series [N, W, T] divided by the std of the training frames, held on `device`."""

    def __init__(self, path, n_times_train=16, batch_size=8, device=None):
        super().__init__()
        self.path, self.n_times_train, self.batch_size, self.device = str(path), n_times_train, batch_size, device
        self.fit = None

    def setup(self, stage=None):
        if self.fit is not None:
            return
        ds = xr.open_zarr(self.path)
        split, lengths = ds["split"].values, ds["lengths"].values.astype(int)
        T = self.n_times_train
        if lengths.min() < T:
            raise ValueError(f"Every series needs at least n_times_train={T} frames; the shortest has {lengths.min()}.")
        series = ds["time_series"].transpose("sample", "wavenumber", "time")

        def load(idx, n_frames):
            return torch.from_numpy(series.isel(sample=idx, time=slice(0, n_frames)).values).float()

        # Transductive unsupervised fit on train + test frames; reference Raman is never loaded.
        fit_idx = np.where(np.isin(split, ["train", "test"]))[0]
        val_idx = np.where(split == "val")[0]
        fit = load(fit_idx, T)
        # Global std of the training window normalises inputs and targets across datasets.
        self.std = float(fit.std())
        # Val series up to the shortest one, for the extrapolation loss.
        val = load(val_idx, int(lengths[val_idx].min()))
        self.fit = (fit / (self.std + 1e-8)).to(self.device)
        self.val = (val / (self.std + 1e-8)).to(self.device)

        self.wavenumbers = ds["wavenumber"].values.copy()
        self.time_values = ds["time"].values.copy()
        self.frame_duration = float(ds.attrs.get("frame_duration_s", 0.1))
        print(f"{self.path}: fitting {len(fit_idx)} series (train + test), validating on {len(val_idx)}")

    @staticmethod
    def _loader(data, batch_size, shuffle):
        return DataLoader(
            range(len(data)),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=lambda idx: data[torch.tensor(idx, device=data.device)],
        )

    def train_dataloader(self):
        return self._loader(self.fit, self.batch_size, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val, 64, shuffle=False)
