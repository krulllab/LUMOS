"""Build the LUMOS paper's datasets into data/.

uv run --extra data python scripts/make_datasets.py cancer      # also pharma, wheat (synthetic)
uv run python scripts/make_datasets.py glasgow --raw path/to/Cells   # the measured cells
"""

import argparse

from bleachlib import (
    SynthesisConfig,
    load_spots,
    make_measured_store,
    make_store,
    prepare_raman,
    read_fpbase_csv,
    remove_cosmic_rays,
    resample_spectra,
    steady_decay,
)

SHIFT_RANGE = (400.0, 1800.0)
LASER_NM = 532.0
SMOOTH_SIGMA = 50.0  # cm^-1

# Raman source, IarPLS baseline smoothness (None: used as published), number of samples, store.
SYNTHETIC = {
    "cancer": ("cancer_cell_nh2", None, None, "cancer_nh2_16_noisy.zarr"),
    "pharma": ("pharmaceutical_ingredients", 1e6, None, "pharma_16_noisy.zarr"),
    "wheat": ("wheat_lines", 1e8, 10_000, "wheat_16_subset_noisy.zarr"),
}
GLASGOW = "glasgow_16_trimmed_smoothed.zarr"
# Cleaning of the measured series.
COSMIC_THRESHOLD = 20.0
ALLOWED_RECOVERY = 0.01
ALLOWED_SPIKE = 0.01
MIN_FRAMES = 100


def synthetic(name, fpbase, out):
    from bleachlib.sources import load_raman_data

    source, baseline_lam, n_samples, default_out = SYNTHETIC[name]
    spectra, shifts, labels = load_raman_data(source)
    raman, shifts = prepare_raman(spectra, shifts, SHIFT_RANGE, baseline_lam)
    fluor, fluor_shifts, names = read_fpbase_csv(fpbase, LASER_NM, SHIFT_RANGE)
    library = resample_spectra(fluor, fluor_shifts, shifts, SMOOTH_SIGMA)
    attrs = {
        "raman_source": source,
        "raman_baseline_lam": baseline_lam if baseline_lam is not None else "none",
        "fluorophore_source": "FPbase emission spectra",
        "laser_nm": LASER_NM,
        "fluorophore_smooth_sigma": SMOOTH_SIGMA,
    }
    return make_store(
        out or f"data/{default_out}", raman, shifts, labels, library, names, SynthesisConfig(), n_samples, attrs=attrs
    )


def glasgow(raw, out):
    frames, shifts, times, labels, lengths = load_spots(raw, SHIFT_RANGE, min_frames=MIN_FRAMES)
    n_cosmic = remove_cosmic_rays(frames, COSMIC_THRESHOLD)
    keep = steady_decay(frames, lengths, ALLOWED_RECOVERY, ALLOWED_SPIKE)
    print(f"{len(frames)} spots, {n_cosmic} cosmic-ray pixels replaced, {keep.sum()} decay steadily")
    attrs = {
        "filter_min_frames": MIN_FRAMES,
        "filter_cosmic_threshold": COSMIC_THRESHOLD,
        "filter_allowed_global_recovery": ALLOWED_RECOVERY,
        "filter_allowed_local_spike": ALLOWED_SPIKE,
    }
    return make_measured_store(
        out or f"data/{GLASGOW}", frames[keep], lengths[keep], shifts, times, labels[keep], attrs=attrs
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("dataset", choices=[*SYNTHETIC, "glasgow"])
    parser.add_argument("--fpbase", default="data/fpbase_spectra.csv", help="FPbase spectra CSV (synthetic)")
    parser.add_argument("--raw", help="directory of the raw Glasgow measurements (Cells/)")
    parser.add_argument("--out", help="output store (default: data/ and the paper's file name)")
    args = parser.parse_args()
    if args.dataset == "glasgow":
        if not args.raw:
            parser.error("glasgow needs --raw")
        ds = glasgow(args.raw, args.out)
    else:
        ds = synthetic(args.dataset, args.fpbase, args.out)
    print(f"Wrote {ds.sizes['sample']} samples, {ds.sizes['wavenumber']} shifts, {ds.sizes['time']} frames")


if __name__ == "__main__":
    main()
