from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


@dataclass(frozen=True)
class Paths:
    brats_root: Path
    train_root: Path
    survival_csv: Path
    splits_json: Path
    seg_ckpt: Path
    ckpt_path: Path


@dataclass(frozen=True)
class SegmentationConfig:
    roi_size: tuple[int, int, int] = (96, 96, 96)
    sw_batch_size: int = 4
    overlap: float = 0.5


@dataclass(frozen=True)
class SurvivalConfig:
    target_shape: tuple[int, int, int] = (128, 128, 128)
    batch_size: int = 4
    epochs: int = 40
    lr: float = 5e-5
    weight_decay: float = 1e-4
    pct_start: float = 0.05
    grad_accum: int = 4
    seed: int = 0
    fold: int = 4

    ema_decay: float = 0.995
    ranking_margin: float = 0.5
    temperature: float = 2.0

    lambda_cox: float = 0.25
    lambda_rank: float = 0.35
    lambda_smooth: float = 0.25
    lambda_kd: float = 0.15
    kd_warmup_epochs: int = 10

    patience: int = 20
    min_improvement: float = 0.001
    stop_cindex: float = 0.70


def default_paths() -> Paths:
    brats_root = _env_path("BRATS_ROOT", "/content/drive/MyDrive/brats2020")
    train_root = _env_path(
        "BRATS_TRAIN_ROOT",
        str(brats_root / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"),
    )
    survival_csv = _env_path("BRATS_SURVIVAL_CSV", str(train_root / "survival_info.csv"))
    splits_json = _env_path("SPLITS_JSON", "/content/brats_validated.json")
    seg_ckpt = _env_path("SEG_CKPT", "/content/swinpac.pt")
    ckpt_path = _env_path("ST_CKPT", "/content/best_unified_model.pth")
    return Paths(
        brats_root=brats_root,
        train_root=train_root,
        survival_csv=survival_csv,
        splits_json=splits_json,
        seg_ckpt=seg_ckpt,
        ckpt_path=ckpt_path,
    )

