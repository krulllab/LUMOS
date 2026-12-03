"""Train LUMOS on a processed Zarr store.

    uv run python -m lumos.train configs/glasgow.yaml
    uv run python -m lumos.train configs/glasgow.yaml --seed 9 --data path/to/store.zarr

A config file sets any of DEFAULTS; flags override it. The run's weights go to checkpoints/<run>/last.ckpt and
its metrics to logs/<run>/, both under the repository.
"""

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from lumos.data import ZarrDataModule
from lumos.vae_module import VAEModule

REPO = Path(__file__).resolve().parents[2]

DEFAULTS = dict(
    data="",
    n_times_train=16,
    latent_dim=128,
    hidden_dim=512,
    decoder_dim=256,
    conv_channels="64,128,256,512",
    n_fluorophores=16,
    n_gaussian_components=3,
    n_raman_peaks=300,
    lambda_min=0.001,
    # raman_l1_weight is per frame in std units (the paper's 0.01 per second on 0.1 s frames).
    learning_rate=5e-4,
    kl_weight=1.0,
    raman_l1_weight=0.1,
    # Cosine schedule over max_epochs of at most steps_per_epoch batches.
    batch_size=8,
    max_epochs=2000,
    steps_per_epoch=200,
    seed=8,
    run_name="",
    # Run directory to resume from its last.ckpt.
    resume="",
    wandb=False,
)
MODEL_KEYS = (
    "n_times_train",
    "latent_dim",
    "hidden_dim",
    "decoder_dim",
    "conv_channels",
    "n_fluorophores",
    "n_gaussian_components",
    "n_raman_peaks",
    "lambda_min",
    "learning_rate",
    "kl_weight",
    "raman_l1_weight",
)
VAL_EVERY_STEPS = 500


def train(cfg):
    # The data are held on the GPU, so loader workers would not help.
    warnings.filterwarnings("ignore", message=".*does not have many workers.*")
    # The run directory already holds config.yaml when the checkpoint callback starts.
    warnings.filterwarnings("ignore", message=".*exists and is not empty.*")
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("medium")
    device = torch.device("cuda") if torch.cuda.is_available() else None
    dm = ZarrDataModule(cfg["data"], cfg["n_times_train"], cfg["batch_size"], device=device)
    dm.setup()
    model = VAEModule(
        n_wavenumbers=len(dm.wavenumbers),
        n_full_timepoints=len(dm.time_values),
        time_values=dm.time_values,
        wavenumbers=dm.wavenumbers,
        frame_duration=dm.frame_duration,
        dataset_std=dm.std,
        **{k: cfg[k] for k in MODEL_KEYS},
    )

    batches = min(len(dm.train_dataloader()), cfg["steps_per_epoch"])
    val_every = max(1, round(VAL_EVERY_STEPS / batches))
    if cfg["resume"]:
        target = Path(cfg["resume"])
        if target.suffix == ".ckpt" or target.is_file():
            run_dir, ckpt_path = target.parent, target
        else:
            run_dir, ckpt_path = target, target / "last.ckpt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    else:
        name = cfg["run_name"] or f"{Path(cfg['data']).stem}_s{cfg['seed']}"
        run_dir = REPO / "checkpoints" / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
        ckpt_path = None
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"{run_dir.name}: {cfg['max_epochs']} epochs x {batches} steps, validating every {val_every} epochs")

    if cfg["wandb"]:
        from pytorch_lightning.loggers import WandbLogger

        logger = WandbLogger(project="LUMOS", name=run_dir.name)
    else:
        logger = CSVLogger(REPO / "logs", name=run_dir.name)
    trainer = pl.Trainer(
        accelerator="gpu" if device else "cpu",
        devices=1,
        max_epochs=cfg["max_epochs"],
        limit_train_batches=cfg["steps_per_epoch"],
        check_val_every_n_epoch=val_every,
        gradient_clip_val=1.0,
        logger=logger,
        callbacks=[
            ModelCheckpoint(dirpath=run_dir, filename="last", every_n_epochs=val_every, enable_version_counter=False)
        ],
        enable_model_summary=False,
        enable_progress_bar=sys.stdout.isatty(),
        log_every_n_steps=min(50, batches),
    )
    trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
    trainer.save_checkpoint(run_dir / "last.ckpt")
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", help="YAML file of settings")
    for key, value in DEFAULTS.items():
        if isinstance(value, bool):
            parser.add_argument(f"--{key}", action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(f"--{key}", type=type(value))
    args = parser.parse_args(argv)
    cfg = dict(DEFAULTS)
    if args.config:
        loaded = yaml.safe_load(Path(args.config).read_text()) or {}
        unknown = set(loaded) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown settings in {args.config}: {sorted(unknown)}")
        cfg |= loaded
    cfg |= {k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}
    if not cfg["data"]:
        parser.error("give a store with --data or in the config")
    train(cfg)


if __name__ == "__main__":
    main()
