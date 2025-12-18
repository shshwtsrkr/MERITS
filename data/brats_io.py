from __future__ import annotations

from pathlib import Path
from typing import Literal


Modality = Literal["flair", "t1", "t1ce", "t2", "seg"]


def modality_paths(case_dir: str | Path, case_id: str) -> dict[Modality, Path]:
    case_dir = Path(case_dir)
    return {
        "flair": case_dir / f"{case_id}_flair.nii",
        "t1": case_dir / f"{case_id}_t1.nii",
        "t1ce": case_dir / f"{case_id}_t1ce.nii",
        "t2": case_dir / f"{case_id}_t2.nii",
        "seg": case_dir / f"{case_id}_seg.nii",
    }


def seg_path_to_case(seg_path: str | Path) -> tuple[Path, str]:
    seg_path = Path(seg_path)
    return seg_path.parent, seg_path.name.replace("_seg.nii", "")

