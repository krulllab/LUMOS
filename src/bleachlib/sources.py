"""Loaders for public Raman reference datasets (needs the ``raman-data`` extra)."""

import numpy as np


def load_raman_data(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A classification dataset from the ``raman-data`` package.

    Returns
    -------
    spectra : [N, W] float32.
    shifts : [W] float32 Raman shift (cm^-1).
    labels : [N] class names.
    """
    from raman_data import TASK_TYPE, raman_data

    data = raman_data(name)
    if data.task_type != TASK_TYPE.Classification:
        raise ValueError(f"{name} is a {data.task_type} dataset; only classification is supported")
    labels = np.asarray(data.target_names)[np.asarray(data.targets, dtype=int)]
    return (
        data.spectra.astype(np.float32),
        data.raman_shifts.astype(np.float32),
        labels,
    )
