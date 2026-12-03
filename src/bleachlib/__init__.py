"""Photobleaching Raman datasets: synthetic series from real Raman and fluorophore spectra, and measured series
prepared into the same store layout."""

from bleachlib.cleaning import fix_bad_pixels, remove_cosmic_rays, steady_decay
from bleachlib.glasgow import load_spots
from bleachlib.physics import add_noise, integration_factor, render
from bleachlib.spectra import (
    peak_normalise,
    prepare_raman,
    read_fpbase_csv,
    resample_spectra,
    wavelength_to_shift,
)
from bleachlib.store import assign_splits, make_measured_store, make_store
from bleachlib.synthesis import Parameters, SynthesisConfig, sample_parameters

__all__ = [
    "Parameters",
    "SynthesisConfig",
    "add_noise",
    "assign_splits",
    "fix_bad_pixels",
    "integration_factor",
    "load_spots",
    "make_measured_store",
    "make_store",
    "peak_normalise",
    "prepare_raman",
    "read_fpbase_csv",
    "remove_cosmic_rays",
    "render",
    "resample_spectra",
    "sample_parameters",
    "steady_decay",
    "wavelength_to_shift",
]
