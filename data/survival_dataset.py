from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import torch
from torch.utils.data import Dataset

from data.brats_io import modality_paths, seg_path_to_case


def _safe_load(path: str | Path) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    return nib.load(str(path)).get_fdata().astype(np.float32)


def _resize_vol(vol: np.ndarray, target_shape: tuple[int, int, int], order: int) -> np.ndarray:
    zoom = [t / s for t, s in zip(target_shape, vol.shape)]
    return ndi.zoom(vol, zoom, order=order)


def normalize_modality(arr: np.ndarray | None) -> np.ndarray | None:
    if arr is None:
        return None
    p1, p99 = np.percentile(arr, [1, 99])
    arr = np.clip(arr, p1, p99)
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)


def postprocess_pred(prob_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import gaussian_filter

    p = gaussian_filter(prob_np, sigma=1.0)
    p = np.clip(p, 0, 1) ** 0.8
    m = (p > 0.45).astype(np.uint8)
    m = ndi.binary_opening(m, structure=np.ones((3, 3, 3))).astype(np.uint8)
    m = ndi.binary_closing(m, structure=np.ones((3, 3, 3))).astype(np.uint8)
    lbl, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lbl, index=range(1, n + 1))
        keep = 1 + int(np.argmax(sizes))
        m = (lbl == keep).astype(np.uint8)
    p_smooth = p * m + (1 - m) * p * 0.1
    return p_smooth.astype(np.float32), m.astype(np.uint8)


@dataclass(frozen=True)
class SurvivalDatasetConfig:
    target_shape: tuple[int, int, int] = (128, 128, 128)
    gtr_only: bool = True
    age_scale: float = 100.0


class E2EDataset(Dataset):
    def __init__(
        self,
        *,
        json_path: str | Path,
        fold: int,
        split: str,
        seg_predictor,
        mixup: bool,
        label_smoothing: float,
        cfg: SurvivalDatasetConfig,
    ) -> None:
        self.cfg = cfg
        self.seg_predictor = seg_predictor
        self.mixup = bool(mixup)
        self.label_smoothing = float(label_smoothing)
        with Path(json_path).open("r", encoding="utf-8") as f:
            items = json.load(f)["data"]
        items = [x for x in items if int(x["fold"]) == int(fold) and x["split"] == split]
        items = [x for x in items if os.path.exists(x["image"])]
        if cfg.gtr_only:
            items = [x for x in items if x.get("resection", "NA") == "GTR"]
        self.items = items
        self.resection_map = {"GTR": 0.0, "STR": 1.0, "NA": 2.0}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        e = self.items[idx]
        seg_path = e["image"]
        case_dir, case_id = seg_path_to_case(seg_path)
        paths = modality_paths(case_dir, case_id)
        vols = {k: normalize_modality(_safe_load(paths[k])) for k in ("flair", "t1", "t1ce", "t2")}
        seg = nib.load(seg_path).get_fdata().astype(np.float32)
        wt_gt = (seg > 0).astype(np.float32)
        et_gt = (seg == 4).astype(np.float32)
        tc_gt = np.isin(seg, [1, 4]).astype(np.float32)
        wt_gt = _resize_vol(wt_gt, self.cfg.target_shape, order=0)
        et_gt = _resize_vol(et_gt, self.cfg.target_shape, order=0)
        tc_gt = _resize_vol(tc_gt, self.cfg.target_shape, order=0)
        wt_gt_t = torch.from_numpy(wt_gt[None]).float()
        et_gt_t = torch.from_numpy(et_gt[None]).float()
        tc_gt_t = torch.from_numpy(tc_gt[None]).float()
        if all(vols[k] is not None for k in ("flair", "t1", "t1ce", "t2")):
            case_4ch = np.stack([vols["flair"], vols["t1"], vols["t1ce"], vols["t2"]], axis=0)
            tc_pred_prob, wt_pred_prob, et_pred_prob = self.seg_predictor(case_4ch)
            wt_pred_prob, _ = postprocess_pred(wt_pred_prob)
            et_pred_prob, _ = postprocess_pred(et_pred_prob)
            tc_pred_prob, _ = postprocess_pred(tc_pred_prob)
        else:
            tc_pred_prob = tc_gt.copy()
            wt_pred_prob = wt_gt.copy()
            et_pred_prob = et_gt.copy()
        V_pred = np.stack([tc_pred_prob, wt_pred_prob, et_pred_prob], axis=0).astype(np.float32)
        V_pred_t = torch.from_numpy(V_pred).float()
        age = float(e["age"]) / self.cfg.age_scale
        resection = self.resection_map.get(str(e["resection"]), 2.0) / 2.0
        tab = torch.tensor([age, resection], dtype=torch.float32)
        time_raw = float(e["target"])
        time_log = np.log(time_raw + 1) / 10.0
        if self.mixup:
            time_log += np.random.normal(0, self.label_smoothing * 0.1)
        time = torch.tensor(time_log, dtype=torch.float32)
        event = torch.tensor(1.0, dtype=torch.float32)
        return wt_gt_t, V_pred_t, tab, time, event, time_raw, et_gt_t, tc_gt_t
