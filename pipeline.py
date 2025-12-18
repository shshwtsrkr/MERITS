from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from config import Paths, SegmentationConfig, SurvivalConfig
from data.splits import SplitConfig, create_brats2020_splits_json
from data.survival_dataset import E2EDataset, SurvivalDatasetConfig
from inference.segmentation import SegmentationPredictor, SegmentationPredictorConfig
from models.segmentation.swinpac_unetr import SwinUNETRWithCBAM
from models.survival.ema import EMAModel
from models.survival.multimodal_transformer import MultimodalTransformer
from training.segmentation import SegmentationTrainConfig, train_segmentation
from training.student_teacher import EarlyStopConfig, LossWeights, train_student_teacher
from utils.seed import set_seed


def run(paths: Paths, seg_cfg: SegmentationConfig, surv_cfg: SurvivalConfig) -> dict:
    if not paths.seg_ckpt.exists():
        train_segmentation(
            brats_root=paths.brats_root,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            cfg=SegmentationTrainConfig(
                roi_size=seg_cfg.roi_size,
                sw_batch_size=seg_cfg.sw_batch_size,
                overlap=seg_cfg.overlap,
            ),
            ckpt_path=paths.seg_ckpt,
        )

    create_brats2020_splits_json(
        survival_csv=paths.survival_csv,
        train_root=paths.train_root,
        out_json=paths.splits_json,
        split_cfg=SplitConfig(n_splits=5, seed=42),
        require_seg=True,
    )

    set_seed(surv_cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_a = SwinUNETRWithCBAM(
        spatial_dims=3,
        in_channels=4,
        out_channels=3,
        feature_size=24,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        use_checkpoint=True,
    ).to(device)
    ckpt = torch.load(str(paths.seg_ckpt), map_location=device, weights_only=False)
    model_a.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    for param in model_a.parameters():
        param.requires_grad = False
    model_a.eval()

    seg_predictor = SegmentationPredictor(
        model_a,
        device=device,
        cfg=SegmentationPredictorConfig(
            roi_size=seg_cfg.roi_size,
            sw_batch_size=seg_cfg.sw_batch_size,
            overlap=seg_cfg.overlap,
            input_shape=(155, 240, 240),
            output_shape=surv_cfg.target_shape,
        ),
    )

    ds_cfg = SurvivalDatasetConfig(target_shape=surv_cfg.target_shape, gtr_only=True)
    train_ds = E2EDataset(
        json_path=paths.splits_json,
        fold=surv_cfg.fold,
        split="train",
        seg_predictor=seg_predictor,
        mixup=True,
        label_smoothing=0.1,
        cfg=ds_cfg,
    )
    val_ds = E2EDataset(
        json_path=paths.splits_json,
        fold=surv_cfg.fold,
        split="val",
        seg_predictor=seg_predictor,
        mixup=False,
        label_smoothing=0.1,
        cfg=ds_cfg,
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=surv_cfg.batch_size, shuffle=True, num_workers=0, pin_memory=pin_mem
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=pin_mem)

    model_b = MultimodalTransformer(
        in_channels=3,
        tabular_dim=2,
        d_model=256,
        n_heads=8,
        num_layers=8,
        dropout=0.1,
    ).to(device)
    ema = EMAModel(model_b, decay=surv_cfg.ema_decay)

    optimizer = torch.optim.AdamW(model_b.parameters(), lr=surv_cfg.lr, weight_decay=surv_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=surv_cfg.lr * 10,
        epochs=surv_cfg.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=surv_cfg.pct_start,
        anneal_strategy="linear",
    )

    out = train_student_teacher(
        model_b,
        ema,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        device,
        epochs=surv_cfg.epochs,
        grad_accum=surv_cfg.grad_accum,
        temperature=surv_cfg.temperature,
        ranking_margin=surv_cfg.ranking_margin,
        weights=LossWeights(
            lambda_cox=surv_cfg.lambda_cox,
            lambda_rank=surv_cfg.lambda_rank,
            lambda_smooth=surv_cfg.lambda_smooth,
            lambda_kd=surv_cfg.lambda_kd,
            kd_warmup_epochs=surv_cfg.kd_warmup_epochs,
        ),
        early_stop=EarlyStopConfig(
            patience=surv_cfg.patience, min_improvement=surv_cfg.min_improvement, stop_cindex=surv_cfg.stop_cindex
        ),
        checkpoint_path=paths.ckpt_path,
        clip_grad_norm=0.5,
    )

    return out
