<p align="center">
  <img src="assets/hero.jpg" alt="LUMOS: Latent Un-Mixing of partially Observed Spectra" width="100%">
</p>

<h3 align="center">Unsupervised Physics Informed Decomposition of Incomplete Time-Resolved Spectroscopy</h3>

<p align="center">
  Tom Muir<sup>1</sup>, Qifeng Liu<sup>1</sup>, Mohammadrahim Kazemzadeh<sup>2</sup>, William Mills<sup>2</sup>, Aleš Leonardis<sup>1</sup>, Huabing Yin<sup>2</sup>, Alexander Krull<sup>1</sup><br>
  <sub><sup>1</sup>School of Computer Science, University of Birmingham &nbsp;&middot;&nbsp; <sup>2</sup>School of Engineering, University of Glasgow</sub>
</p>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/loc/atlanta/poster/154646"><img src="https://img.shields.io/badge/NeurIPS-2026_Poster-6b4c9a" alt="NeurIPS 2026 Poster"></a> <a href="https://github.com/krulllab/LUMOS/actions/workflows/ci.yml"><img src="https://github.com/krulllab/LUMOS/actions/workflows/ci.yml/badge.svg" alt="CI"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/Licence-MIT-blue" alt="MIT Licence"></a> <img src="https://img.shields.io/badge/Python-3.12%2B-3776ab" alt="Python 3.12+"> <a href="#data"><img src="https://img.shields.io/badge/Data-Zenodo_(pending)-2b7bba" alt="Zenodo Data"></a>
</p>

**LUMOS** (*Latent Un-Mixing of partially Observed Spectra*) separates the static Raman spectrum from decaying fluorescence backgrounds in short photobleaching time series using an unsupervised, physics-constrained variational autoencoder. Rather than waiting for autofluorescence to bleach away or fitting a single-frame polynomial baseline, LUMOS exploits temporal photobleaching dynamics across the first 16 frames (1.6 s) to recover clean Raman spectra without ground-truth supervision.

<p align="center">
  <img src="assets/decomposition.jpg" alt="LUMOS decomposes a noisy photobleaching time series into decaying fluorophore components and a time-invariant Raman spectrum" width="100%">
</p>

## Method

LUMOS pairs a 2D convolutional encoder with an explicit physical forward model and a learnt heteroscedastic Poisson-Gaussian noise model. The decoder predicts per-spectrum Raman peak amplitudes, fluorophore abundances and decay rates over shared bases: 300 analytical Voigt profiles (Faddeeva function, Weideman 1994) for Raman lines and 16 smooth Gaussian-mixture emission spectra decaying exponentially over each finite exposure window for fluorescence.

<p align="center">
  <img src="assets/architecture.jpg" alt="LUMOS VAE architecture with learnt Poisson-Gaussian noise model" width="100%">
</p>

<p align="center">
  <img src="assets/decoder.jpg" alt="Physics-informed decoder separating analytical Voigt Raman peaks from exponentially decaying fluorophores" width="100%">
</p>

## Installation

LUMOS targets Python 3.12+ on Linux with CUDA (CPU execution is also supported for inference and tests). Dependencies are managed with [uv](https://docs.astral.sh/uv/) and pinned to the versions used for the paper:

```bash
uv sync
```

Optional extras:

- `data` (`raman-data`, `ramanspy`): required only to regenerate the synthetic datasets via `scripts/make_datasets.py` or `notebooks/synthetic_data.ipynb`.
- `wandb`: optional Weights & Biases logging (`--wandb`).

```bash
uv sync --extra data          # add public Raman dataset loaders
uv sync --extra wandb         # add W&B logging
```

Run the test suite and linter to verify the installation:

```bash
uv run pytest
uv run --with ruff ruff check src scripts tests
```

## Data

<p align="center">
  <img src="assets/datasets_overview.png" alt="Representative test examples across the four benchmark datasets showing 16 noisy input frames on top and extracted Raman spectra against ground truth and IarPLS+SG below" width="100%">
</p>
<p align="center">
  <sub>Representative test examples across all four benchmark datasets: 16 noisy input photobleaching frames (top) and extracted Raman spectra compared against ground truth and SavGol+IarPLS (bottom).</sub>
</p>

### Paper datasets (Zenodo)

The four processed Zarr (v2) stores used in the paper, together with the raw Human Cells measurements, are hosted on Zenodo:

> **Zenodo archive:** Coming soon (DOI and download link will be added shortly).

Unzip each store into `data/` so the paths match `configs/*.yaml`:

```bash
unzip glasgow_16_trimmed_smoothed.zarr.zip -d data/glasgow_16_trimmed_smoothed.zarr
unzip cancer_nh2_16_noisy.zarr.zip         -d data/cancer_nh2_16_noisy.zarr
unzip pharma_16_noisy.zarr.zip             -d data/pharma_16_noisy.zarr
unzip wheat_16_subset_noisy.zarr.zip       -d data/wheat_16_subset_noisy.zarr
```

| Dataset | Store file | Series (train / val / test) | Wavenumbers | Frames | Type |
|---|---|---:|---:|---:|---|
| Human Cells (Glasgow) | `glasgow_16_trimmed_smoothed.zarr` | 266 (186 / 26 / 54) | 593 | 100 to 273 | Measured (4 cell types) |
| Cancer Cell Metabolites | `cancer_nh2_16_noisy.zarr` | 632 (442 / 63 / 127) | 1401 | 101 | Synthetic (12 classes) |
| Pharmaceutical Ingredients | `pharma_16_noisy.zarr` | 3510 (2457 / 351 / 702) | 1401 | 101 | Synthetic (32 classes) |
| Mutant Wheat | `wheat_16_subset_noisy.zarr` | 10000 (7000 / 1000 / 2000) | 1401 | 101 | Synthetic (4 classes) |

### Regenerating datasets with `bleachlib`

Synthetic datasets can be regenerated from public Raman libraries via [raman_data](https://github.com/ml-lab-htw/raman_data) and `data/fpbase_spectra.csv`:

```bash
uv run --extra data python scripts/make_datasets.py cancer
uv run --extra data python scripts/make_datasets.py pharma
uv run --extra data python scripts/make_datasets.py wheat
```

Regenerated synthetic stores match the paper's sample parameters, fluorophores and references, but use a fresh CPU noise draw (and `pharma` produces a different split order); use the Zenodo stores to reproduce the paper tables exactly. See `notebooks/synthetic_data.ipynb` for a step-by-step walk-through. Note that RRUFF mineral spectra used in the paper's additional synthetic experiments are not redistributed on Zenodo because the source database does not publish an explicit reuse licence; they can be fetched directly through `raman-data` and synthesised with `bleachlib`.

The Human Cells store is rebuilt identically from the raw `Cells/` archive (`glasgow_raw_cells.zip`):

```bash
uv run python scripts/make_datasets.py glasgow --raw path/to/Cells
```

### Human Cells (Glasgow) preprocessing

Raw recordings (`glasgow_raw_cells.zip`, 431 spots across 4 cell types) include pre-shutter dark frames and post-shutter frames. `scripts/make_datasets.py glasgow` crops to 400 to 1800 cm<sup>-1</sup>, detects the laser-on window and subtracts the dark offset, trims leading frames above a starting-intensity ceiling so extreme initial-fluorescence outliers do not dominate the dataset scale, removes cosmic rays and non-monotonic spots (266 spots kept), and builds the reference Raman spectrum from the bleached tail (last 16 frames, IarPLS baseline removal and Savitzky-Golay smoothing). Full thresholds and parameters are in `src/bleachlib/glasgow.py` and `scripts/make_datasets.py`; the raw recordings are released on Zenodo for alternative selections.

## Training

Each paper model has a YAML config in `configs/`. Training is transductive and unsupervised (fitting on the first 16 frames of the `train` and `test` splits, validating on `val`; reference Raman spectra are never read):

```bash
uv run python -m lumos.train configs/glasgow.yaml
uv run python -m lumos.train configs/cancer.yaml
uv run python -m lumos.train configs/pharma.yaml
uv run python -m lumos.train configs/wheat.yaml
```

Any setting in `DEFAULTS` (`src/lumos/train.py`) can be overridden on the command line:

```bash
uv run python -m lumos.train configs/glasgow.yaml --seed 9 --data path/to/store.zarr
uv run python -m lumos.train configs/glasgow.yaml --wandb
uv run python -m lumos.train configs/glasgow.yaml --resume checkpoints/<run_dir>
```

Checkpoints are saved to `checkpoints/<run>/last.ckpt` (together with `config.yaml`) and CSV metrics to `logs/<run>/`.

**Training times and reproducibility:** on a single NVIDIA RTX 3090 (2000 epochs, up to 200 steps/epoch), training takes roughly 30 to 40 minutes for Glasgow, 1 to 1.5 hours for Cancer, and 3 to 5 hours for Pharma and Wheat. GPU training is not bit-for-bit deterministic across runs or hardware, so individual seeds vary slightly around the paper's numbers.

## Evaluation

Open and run `notebooks/evaluation.ipynb` once the four models have finished training, or call `lumos.evaluation` directly:

```python
from lumos.evaluation import Run, evaluate

runs = [
    Run("LUMOS, Glasgow", "checkpoints/glasgow_16_trimmed_smoothed_s8_...", "data/glasgow_16_trimmed_smoothed.zarr"),
]
ev = evaluate(runs)
print(ev.summary("glasgow_16_trimmed_smoothed.zarr"))
```

For inference on raw numpy arrays (`[N, W, T]` in counts/frame):

```python
from lumos.predict import decompose, load_model

vae = load_model("checkpoints/glasgow_16_trimmed_smoothed_s8_...")
out = decompose(vae, series, n_frames=16)  # out["raman"] in counts/s, out["decay"] in s^-1, out["amplitude"]
```

**Protocol (`src/lumos/evaluation.py`):** predictions are scored in counts/s over 400 to 1800 cm<sup>-1</sup> on the `test` split using the first 16 frames. Spectral metrics (PSNR, SI-PSNR, Pearson, SAM, Wasserstein) are averaged per spectrum; peak detection metrics (AUPRC, Max F1, position error in cm<sup>-1</sup>, height error in counts/s) are pooled over spectra using per-dataset reference prominences (Glasgow 5.0, Cancer 0.1, Pharma 0.02, Wheat 0.02), 10 cm<sup>-1</sup> minimum separation, 5 cm<sup>-1</sup> match radius, and top-k capped at the mean reference peak count. Classical baselines (`SavGol+iModPoly`, `SavGol+IarPLS`) operate on one simulated long exposure over the same 16 frames with the Savitzky-Golay window and polynomial order tuned by PSNR on 50 test spectra (seed 88).

### Paper main-table reference (LUMOS, 16 frames)

| Dataset | PSNR | SI-PSNR | Pearson | SAM | AUPRC | Max F1 | P. err (cm<sup>-1</sup>) | H. err (counts/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human Cells (Glasgow) | 19.55 | 23.60 | 0.94 | 15.85 | 0.38 | 0.53 | 2.42 | 24.74 |
| Pharma | 32.82 | 33.84 | 0.97 | 10.98 | 0.68 | 0.76 | 1.21 | 0.03 |
| Cancer | 21.88 | 22.48 | 0.93 | 13.34 | 0.58 | 0.70 | 1.38 | 0.07 |
| Wheat | 28.41 | 31.73 | 0.99 | 6.49 | 0.49 | 0.60 | 1.97 | 0.04 |

## Using LUMOS on your own data

LUMOS trains directly on dark-subtracted photobleaching time series (`[N, W, T]` in counts/frame); no reference Raman spectra or bleached tails are required.

**1. Save your series as a Zarr store:**

```python
import numpy as np
import xarray as xr

# series: [N, W, T] dark-subtracted counts/frame; wn: [W] cm^-1; times: [T] seconds
ds = xr.Dataset(
    {
        "time_series": (("sample", "wavenumber", "time"), series.astype(np.float32)),
        "lengths": ("sample", np.full(len(series), series.shape[-1], dtype=np.int64)),
        "split": ("sample", splits),  # "train", "val" (at least 1 series), "test"
    },
    coords={"wavenumber": wn.astype(np.float32), "time": times.astype(np.float32)},
    attrs={"frame_duration_s": float(times[1] - times[0])},
)
ds.to_zarr("data/my_dataset.zarr", mode="w", zarr_format=2)
```

If your recordings also include a bleached tail and you want to benchmark against reference spectra with `lumos.evaluation`, `bleachlib.make_measured_store` writes the same store together with the evaluation targets (`gt_raman`, `gt_raman_smoothed`, `input_long_exposure`).

**2. Train and decompose:**

```bash
uv run python -m lumos.train configs/glasgow.yaml --data data/my_dataset.zarr --n_times_train 16
```

Then run `load_model` and `decompose` as shown in [Evaluation](#evaluation).

**Notes for experimental data:**

- Apply standard Raman preprocessing before training: subtract the detector dark offset, remove shutter-off frames, remove cosmic rays (e.g. `bleachlib.remove_cosmic_rays`), and exclude saturated recordings.
- Because LUMOS normalises globally across the store and learns shared noise and fluorophore parameters, extreme intensity outliers can degrade the fit for the rest of the dataset.
- Inspect reconstruction residuals to confirm they look like unstructured noise; systematic structure or inflated learnt `noise_alpha` / `noise_beta` (`logs/<run>/`) usually points to remaining shutter frames, cosmic rays, or laser/sample drift.

## Repository layout

```text
src/lumos/          Model (vae.py, physics.py), training (vae_module.py, data.py, train.py),
                    inference (predict.py) and evaluation (metrics.py, evaluation.py, evaluation_plots.py)
src/bleachlib/      Synthetic photobleaching generator and Glasgow raw-data preprocessing
configs/            Training configs for the four paper datasets (glasgow, cancer, pharma, wheat)
scripts/            Dataset builder (make_datasets.py)
notebooks/          Evaluation walk-through (evaluation.ipynb) and data synthesis (synthetic_data.ipynb)
data/               FPbase fluorophore emission spectra (fpbase_spectra.csv); place Zarr stores here
assets/             Figures used in this README
tests/              Unit tests for lumos and bleachlib
```

## Citation

If you use this code or the Human Cells dataset, please cite:

```bibtex
@inproceedings{muir2026lumos,
  title     = {Unsupervised Physics Informed Decomposition of Incomplete Time-Resolved Spectroscopy},
  author    = {Muir, Tom and Liu, Qifeng and Kazemzadeh, Mohammadrahim and Mills, William and Leonardis, Ale{\v{s}} and Yin, Huabing and Krull, Alexander},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/atlanta/poster/154646}
}
```

## Licence

MIT Licence. See [LICENSE](LICENSE).
