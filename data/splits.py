from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold


def _parse_survival_days(value: object) -> int:
    if value is None:
        return -1
    if isinstance(value, (int, float)):
        return int(value)
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else -1


@dataclass(frozen=True)
class SplitConfig:
    n_splits: int = 5
    seed: int = 42


def create_brats2020_splits_json(
    *,
    survival_csv: str | Path,
    train_root: str | Path,
    out_json: str | Path,
    split_cfg: SplitConfig = SplitConfig(),
    require_seg: bool = True,
) -> Path:
    survival_csv = Path(survival_csv)
    train_root = Path(train_root)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(survival_csv)
    df = df.dropna(subset=["Survival_days", "Age", "Extent_of_Resection"])
    entries: list[dict] = []
    for _, row in df.iterrows():
        case_id = str(row["Brats20ID"])
        seg_path = train_root / case_id / f"{case_id}_seg.nii"
        if require_seg and not seg_path.exists():
            continue
        entries.append(
            {
                "subject_id": case_id,
                "image": str(seg_path),
                "age": float(row["Age"]),
                "resection": str(row["Extent_of_Resection"]),
                "target": int(_parse_survival_days(row["Survival_days"])),
            }
        )
    if len(entries) < split_cfg.n_splits:
        raise ValueError("Too few valid entries for KFold splitting")
    df_valid = pd.DataFrame(entries)
    kf = KFold(n_splits=split_cfg.n_splits, shuffle=True, random_state=split_cfg.seed)
    all_records: list[dict] = []
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(df_valid)):
        for split_name, indices in (("train", train_idx), ("val", val_idx)):
            for i in indices:
                r = df_valid.iloc[int(i)]
                all_records.append(
                    {
                        "fold": int(fold_idx),
                        "split": split_name,
                        "subject_id": str(r["subject_id"]),
                        "image": str(r["image"]),
                        "age": float(r["age"]),
                        "resection": str(r["resection"]),
                        "target": int(r["target"]),
                    }
                )
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"data": all_records}, f, indent=2)
    return out_json

