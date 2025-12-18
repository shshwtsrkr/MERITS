from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class RankingLoss(nn.Module):
    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = float(margin)

    def forward(self, risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        batch_size = risk.size(0)
        loss = risk.new_tensor(0.0)
        count = 0
        for i in range(batch_size):
            if event[i] == 0:
                continue
            for j in range(batch_size):
                if time[i] < time[j]:
                    loss = loss + torch.clamp(self.margin - (risk[i] - risk[j]), min=0)
                    count += 1
        return loss / (count + 1e-6)


class SmoothRankLoss(nn.Module):
    def __init__(self, temperature: float = 2.0):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        r = risk.view(-1)
        t = time.view(-1)
        e = event.view(-1)
        loss = risk.new_tensor(0.0)
        count = 0
        for i in range(len(r)):
            if e[i] == 0:
                continue
            for j in range(len(r)):
                if t[i] < t[j]:
                    diff = (r[j] - r[i]) / self.temperature
                    loss = loss + torch.sigmoid(diff)
                    count += 1
        return loss / (count + 1e-6)


def cox_loss_with_reg(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    temperature: float = 2.0,
    eps: float = 1e-7,
    reg_weight: float = 1e-3,
) -> torch.Tensor:
    if risk.dim() == 0:
        risk = risk.unsqueeze(0)
    if time.dim() == 0:
        time = time.unsqueeze(0)
    if event.dim() == 0:
        event = event.unsqueeze(0)
    order = torch.argsort(time, descending=True)
    r = risk[order].squeeze()
    e = event[order]
    r = r / float(temperature)
    log_cumsum_exp = torch.logcumsumexp(r, dim=0)
    loss = -(e * (r - log_cumsum_exp)).sum() / (e.sum() + eps)
    reg = float(reg_weight) * torch.mean(r**2)
    return loss + reg


def c_index(pred_risk: list[float] | np.ndarray, time: list[float] | np.ndarray, event: list[int] | np.ndarray) -> float:
    pred = np.asarray(pred_risk, dtype=float)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    num = den = 0.0
    n = len(t)
    for i in range(n):
        if e[i] == 0:
            continue
        for j in range(n):
            if t[i] < t[j]:
                den += 1
                if pred[i] > pred[j]:
                    num += 1
                elif pred[i] == pred[j]:
                    num += 0.5
    return float(num / den) if den > 0 else 0.5

