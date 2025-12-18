from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SegmentationSplitConfig:
    ratio: float = 0.8


def create_brats2020_segmentation_split_json(
    *,
    brats_root: str | Path,
    out_json: str | Path,
    cfg: SegmentationSplitConfig = SegmentationSplitConfig(),
) -> Path:
    brats_root = Path(brats_root)
    train_dir = brats_root / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    all_cases = sorted([p for p in train_dir.iterdir() if p.is_dir() and p.name.startswith("BraTS20_Training_")])
    split_idx = int(len(all_cases) * float(cfg.ratio))
    train_cases = all_cases[:split_idx]
    val_cases = all_cases[split_idx:]

    def build_list(cases: list[Path]) -> list[dict]:
        out: list[dict] = []
        for folder in cases:
            case_id = folder.name
            out.append(
                {
                    "case_id": case_id,
                    "image": [
                        str(folder / f"{case_id}_flair.nii"),
                        str(folder / f"{case_id}_t1.nii"),
                        str(folder / f"{case_id}_t1ce.nii"),
                        str(folder / f"{case_id}_t2.nii"),
                    ],
                    "label": str(folder / f"{case_id}_seg.nii"),
                }
            )
        return out

    payload = {"train": build_list(train_cases), "val": build_list(val_cases), "ratio": float(cfg.ratio)}
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_json

