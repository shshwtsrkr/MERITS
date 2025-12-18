from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.survival.ema import EMAModel
from models.survival.losses import RankingLoss, SmoothRankLoss, c_index, cox_loss_with_reg


@dataclass(frozen=True)
class EarlyStopConfig:
    patience: int
    min_improvement: float
    stop_cindex: float


@dataclass(frozen=True)
class LossWeights:
    lambda_cox: float
    lambda_rank: float
    lambda_smooth: float
    lambda_kd: float
    kd_warmup_epochs: int


def _best_cindex(risks: list[float], raw_times: list[float], events: list[int]) -> float:
    pos = c_index(risks, raw_times, events)
    neg = c_index([-x for x in risks], raw_times, events)
    return max(pos, neg)


def train_student_teacher(
    model: torch.nn.Module,
    ema: EMAModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    grad_accum: int,
    temperature: float,
    ranking_margin: float,
    weights: LossWeights,
    early_stop: EarlyStopConfig,
    checkpoint_path: str | Path,
    clip_grad_norm: float,
) -> dict:
    ranking_loss = RankingLoss(margin=ranking_margin).to(device)
    smooth_rank_loss = SmoothRankLoss(temperature=temperature).to(device)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_c = 0.0
    patience_counter = 0
    last_epoch_loss = 0.0

    for epoch in range(int(epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: list[float] = []

        for bidx, (_, V_pred, tab, time_t, event_t, _, et_gt, _) in enumerate(
            tqdm(train_loader, desc=f"Train {epoch+1}/{epochs}", leave=False)
        ):
            V_pred = V_pred.to(device)
            et_gt = et_gt.to(device)
            tab = tab.to(device)
            time_t = time_t.to(device)
            event_t = event_t.to(device)

            student_risk = model(V_pred, et_gt, tab).squeeze()

            with torch.no_grad():
                ema.apply_shadow()
                teacher_risk = model(V_pred, et_gt, tab).squeeze()
                ema.restore()
                teacher_risk = teacher_risk.detach()

            student_risk = (student_risk - student_risk.mean()) / (student_risk.std() + 1e-6)
            teacher_risk = (teacher_risk - teacher_risk.mean()) / (teacher_risk.std() + 1e-6)

            loss_cox = cox_loss_with_reg(student_risk, time_t, event_t, temperature=temperature, reg_weight=1e-3)
            loss_rank = ranking_loss(student_risk, time_t, event_t)
            loss_smooth = smooth_rank_loss(student_risk, time_t, event_t)
            loss_distill = F.smooth_l1_loss(student_risk, teacher_risk)

            kd_weight = weights.lambda_kd * min(1.0, float(epoch) / float(weights.kd_warmup_epochs))
            loss = (
                weights.lambda_cox * loss_cox
                + weights.lambda_rank * loss_rank
                + weights.lambda_smooth * loss_smooth
                + kd_weight * loss_distill
            )

            (loss / grad_accum).backward()
            if (bidx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update()

            epoch_losses.append(float(loss.item()))

        if len(train_loader) % grad_accum != 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update()

        last_epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

        model.eval()
        ema.apply_shadow()
        risks: list[float] = []
        raw_times: list[float] = []
        events: list[int] = []
        with torch.no_grad():
            for _, V_pred, tab, _, event_v, time_raw, et_gt, _ in tqdm(
                val_loader, desc=f"Val {epoch+1}/{epochs}", leave=False
            ):
                V_pred = V_pred.to(device)
                et_gt = et_gt.to(device)
                tab = tab.to(device)
                risk = model(V_pred, et_gt, tab).squeeze()
                risks.append(float(risk.item()))
                raw_times.append(float(time_raw.item()))
                events.append(int(event_v.item()))
        ema.restore()

        cidx = _best_cindex(risks, raw_times, events)

        if cidx > best_c + early_stop.min_improvement:
            best_c = cidx
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_cindex": best_c,
                    "model_state_dict": model.state_dict(),
                    "ema_shadow": ema.shadow,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                },
                str(checkpoint_path),
            )
        else:
            patience_counter += 1

        if patience_counter >= early_stop.patience:
            break
        if best_c >= early_stop.stop_cindex:
            break

    return {"best_cindex": best_c, "final_epoch_loss": last_epoch_loss}
