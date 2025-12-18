from __future__ import annotations

from pathlib import Path

from monai import data, transforms


def brats2020_training_cases(brats_root: str | Path) -> list[Path]:
    brats_root = Path(brats_root)
    train_dir = brats_root / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
    return sorted([p for p in train_dir.iterdir() if p.is_dir() and p.name.startswith("BraTS20_Training_")])


def brats2020_validation_cases(brats_root: str | Path) -> list[Path]:
    brats_root = Path(brats_root)
    val_dir = brats_root / "BraTS2020_ValidationData" / "MICCAI_BraTS2020_ValidationData"
    if not val_dir.exists():
        return []
    return sorted([p for p in val_dir.iterdir() if p.is_dir() and p.name.startswith("BraTS20_Validation_")])


def build_segmentation_items(cases: list[Path], *, with_label: bool) -> list[dict]:
    items: list[dict] = []
    for folder in cases:
        case_id = folder.name
        entry = {
            "image": [
                str(folder / f"{case_id}_flair.nii"),
                str(folder / f"{case_id}_t1.nii"),
                str(folder / f"{case_id}_t1ce.nii"),
                str(folder / f"{case_id}_t2.nii"),
            ]
        }
        if with_label:
            entry["label"] = str(folder / f"{case_id}_seg.nii")
        items.append(entry)
    return items


def make_segmentation_loaders(
    *,
    brats_root: str | Path,
    roi_size: tuple[int, int, int],
    train_batch_size: int,
    split_ratio: float,
    num_workers: int,
) -> tuple[data.DataLoader, data.DataLoader]:
    all_cases = brats2020_training_cases(brats_root)
    split_idx = int(len(all_cases) * float(split_ratio))
    train_cases = all_cases[:split_idx]
    val_cases = all_cases[split_idx:]

    train_files = build_segmentation_items(train_cases, with_label=True)
    val_files = build_segmentation_items(val_cases, with_label=True)

    train_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"]),
            transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
            transforms.CropForegroundd(keys=["image", "label"], source_key="image", k_divisible=list(roi_size)),
            transforms.RandSpatialCropd(keys=["image", "label"], roi_size=list(roi_size), random_size=False),
            transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            transforms.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image", "label"]),
            transforms.ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        ]
    )

    train_ds = data.Dataset(data=train_files, transform=train_transform)
    val_ds = data.Dataset(data=val_files, transform=val_transform)

    train_loader = data.DataLoader(
        train_ds, batch_size=train_batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def make_segmentation_inference_loader(
    *,
    brats_root: str | Path,
    batch_size: int,
    num_workers: int,
) -> data.DataLoader:
    val_cases = brats2020_validation_cases(brats_root)
    test_files = build_segmentation_items(val_cases, with_label=False)
    test_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image"]),
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        ]
    )
    test_ds = data.Dataset(data=test_files, transform=test_transform)
    return data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

