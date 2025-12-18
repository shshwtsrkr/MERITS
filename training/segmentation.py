from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete
from monai.utils.enums import MetricReduction
from tqdm import tqdm

from data.segmentation_dataloaders import make_segmentation_loaders
from models.segmentation.swinpac_unetr import SwinUNETRWithCBAM


@dataclass(frozen=True)
class SegmentationTrainConfig:
    roi_size: tuple[int, int, int] = (96, 96, 96)
    train_batch_size: int = 4
    sw_batch_size: int = 4
    overlap: float = 0.5
    feature_size: int = 24
    max_epochs: int = 50
    val_every: int = 2
    split_ratio: float = 0.8
    lr: float = 8e-4
    weight_decay: float = 1e-5
    sched_patience: int = 5
    sched_factor: float = 0.5
    num_workers: int = 8


def _save_seg_checkpoint(model: torch.nn.Module, *, epoch: int, best_acc: float, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"epoch": int(epoch), "best_acc": float(best_acc), "state_dict": model.state_dict()}
    torch.save(payload, str(path))


def _val_epoch(
    *,
    model: torch.nn.Module,
    loader,
    device: torch.device,
    roi_size: tuple[int, int, int],
    sw_batch_size: int,
    overlap: float,
) -> np.ndarray:
    model.eval()
    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(argmax=False, threshold=0.5)
    dice_acc = DiceMetric(include_background=True, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True)

    with torch.no_grad():
        pbar = tqdm(enumerate(loader), total=len(loader), leave=False)
        run_sum = None
        run_count = None
        for _, batch_data in pbar:
            data_img = batch_data["image"].to(device)
            target = batch_data["label"].to(device)
            logits = sliding_window_inference(
                inputs=data_img,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=overlap,
            )
            val_labels_list = decollate_batch(target)
            val_outputs_list = decollate_batch(logits)
            val_output_convert = [post_pred(post_sigmoid(x)) for x in val_outputs_list]
            dice_acc.reset()
            dice_acc(y_pred=val_output_convert, y=val_labels_list)
            acc, not_nans = dice_acc.aggregate()
            acc_np = acc.detach().cpu().numpy()
            not_nans_np = not_nans.detach().cpu().numpy()
            if run_sum is None:
                run_sum = acc_np * not_nans_np
                run_count = not_nans_np
            else:
                run_sum = run_sum + acc_np * not_nans_np
                run_count = run_count + not_nans_np
        if run_sum is None:
            return np.zeros(3, dtype=np.float32)
        return np.where(run_count > 0, run_sum / run_count, run_sum)


def train_segmentation(
    *,
    brats_root: str | Path,
    device: torch.device,
    cfg: SegmentationTrainConfig,
    ckpt_path: str | Path,
) -> dict:
    train_loader, val_loader = make_segmentation_loaders(
        brats_root=brats_root,
        roi_size=cfg.roi_size,
        train_batch_size=cfg.train_batch_size,
        split_ratio=cfg.split_ratio,
        num_workers=cfg.num_workers,
    )

    model = SwinUNETRWithCBAM(
        spatial_dims=3,
        in_channels=4,
        out_channels=3,
        feature_size=cfg.feature_size,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        use_checkpoint=True,
    ).to(device)

    dice_loss = DiceLoss(to_onehot_y=False, sigmoid=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=cfg.sched_patience, factor=cfg.sched_factor
    )

    best_acc = 0.0
    for epoch in range(int(cfg.max_epochs)):
        model.train()
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), leave=False)
        running = []
        for _, batch_data in pbar:
            data_img = batch_data["image"].to(device)
            target = batch_data["label"].to(device)
            optimizer.zero_grad()
            logits = model(data_img)
            loss = dice_loss(logits, target)
            loss.backward()
            optimizer.step()
            running.append(float(loss.item()))

        val_avg = 0.0
        if (epoch + 1) % int(cfg.val_every) == 0 or epoch == 0:
            val_acc = _val_epoch(
                model=model,
                loader=val_loader,
                device=device,
                roi_size=cfg.roi_size,
                sw_batch_size=cfg.sw_batch_size,
                overlap=cfg.overlap,
            )
            val_avg = float(np.mean(val_acc))
            if val_avg > best_acc:
                best_acc = val_avg
                _save_seg_checkpoint(model, epoch=epoch, best_acc=best_acc, path=ckpt_path)

        scheduler.step(val_avg)

    return {"best_dice_mean": float(best_acc), "seg_ckpt": str(ckpt_path)}
