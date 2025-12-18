from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
import torch
from monai.inferers import sliding_window_inference
from monai.transforms import Activations


def _resize_vol(vol: np.ndarray, target_shape: tuple[int, int, int], order: int) -> np.ndarray:
    zoom = [t / s for t, s in zip(target_shape, vol.shape)]
    return ndi.zoom(vol, zoom, order=order)


@dataclass(frozen=True)
class SegmentationPredictorConfig:
    roi_size: tuple[int, int, int] = (96, 96, 96)
    sw_batch_size: int = 4
    overlap: float = 0.5
    input_shape: tuple[int, int, int] = (155, 240, 240)
    output_shape: tuple[int, int, int] = (128, 128, 128)


class SegmentationPredictor:
    def __init__(self, model: torch.nn.Module, device: torch.device, cfg: SegmentationPredictorConfig):
        self.model = model.eval()
        self.device = device
        self.cfg = cfg
        self.post_sigmoid = Activations(sigmoid=True)

    @torch.no_grad()
    def __call__(self, case_4ch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if case_4ch.shape[1:] != self.cfg.input_shape:
            case_4ch = np.stack(
                [_resize_vol(case_4ch[i], self.cfg.input_shape, order=1) for i in range(4)],
                axis=0,
            )
        x = torch.from_numpy(case_4ch[None]).float().to(self.device)
        logits = sliding_window_inference(
            inputs=x,
            roi_size=self.cfg.roi_size,
            sw_batch_size=self.cfg.sw_batch_size,
            predictor=self.model,
            overlap=self.cfg.overlap,
        )
        probs = self.post_sigmoid(logits)
        if probs.shape[1] == 3:
            tc, wt, et = probs[:, 0:1], probs[:, 1:2], probs[:, 2:3]
        elif probs.shape[1] >= 4:
            tc, wt, et = probs[:, 1:2], probs[:, 2:3], probs[:, 3:4]
        else:
            wt = probs.max(dim=1, keepdim=True).values
            tc = torch.zeros_like(wt)
            et = torch.zeros_like(wt)
        tc_np = _resize_vol(tc[0, 0].detach().cpu().numpy(), self.cfg.output_shape, order=1)
        wt_np = _resize_vol(wt[0, 0].detach().cpu().numpy(), self.cfg.output_shape, order=1)
        et_np = _resize_vol(et[0, 0].detach().cpu().numpy(), self.cfg.output_shape, order=1)
        return tc_np.astype(np.float32), wt_np.astype(np.float32), et_np.astype(np.float32)

