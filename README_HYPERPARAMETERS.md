# Hyperparameter Table

Segmentation (SwinPAC-UNETR)

| Item | Value |
|---|---|
| Input modalities | 4 (FLAIR, T1, T1ce, T2) |
| Output channels | 3 (WT, TC, ET) |
| `feature_size` | 24 |
| Gradient checkpointing | True |
| Sliding-window patch size | (96, 96, 96) |
| Sliding-window overlap | 0.5 |
| Inference batch (`sw_batch_size`) | 4 |
| Segmentation threshold | 0.5 |
| Loss | Sigmoid Dice |
| Optimizer | AdamW |
| Learning rate | 8e-4 |
| Weight decay | 1e-5 |
| Scheduler | ReduceLROnPlateau (monitor validation Dice) |
| Scheduler patience | 5 |
| Scheduler factor | 0.5 |
| Seed | 42 |



Survival (EMA student-teacher)

| Item | Value |
|---|---|
| Volumetric input to survival | 3 channels (TC, WT, ET probability maps) |
| Target volume shape | (128, 128, 128) |
| Token grid (adaptive pooling) | 4×4×4 (64 tokens) |
| Tokens per sample | 67 = 1 [CLS] + 64 grid + 1 MGAP + 1 tabular |
| Tabular covariates | age, extent of resection |
| Age scaling | age / 100 |
| Resection encoding | map {GTR:0, STR:1, NA:2} then /2 |
| GTR-only filter | True |
| `d_model` | 256 |
| Transformer depth (`L`) | 8 |
| Attention heads | 8 |
| FFN dimension | 4×`d_model` |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 1e-4 |
| LR schedule | OneCycleLR |
| Warm-up fraction | 0.05 of steps |
| Batch size | 4 |
| Gradient accumulation | 4 |
| Mixed precision | Enabled when available |
| Gradient norm clipping | 0.5 |
| EMA decay (`mema`) | 0.995 |
| Margin ranking (`mrank`) | 0.5 |
| Smooth ranking temperature (`τ`) | 2.0 |
| Distillation loss | SmoothL1 between risks |
| Distillation coefficient (`αKD`) | 0.15 |
| Loss weights (`λcox`, `λrank`, `λsmooth`, `λkd`) | 0.25, 0.35, 0.25, 0.15 |
| Loss weights aliases in text (`λmr`, `λsr`) | 0.35, 0.25 |
| `λkd` warmup | linear ramp over 10 epochs to full `λkd` |
| Early stopping metric | validation C-index |
| Early stopping patience | 20 epochs |
| Minimum improvement | 0.001 absolute C-index |
| Stop threshold | stop if best C-index ≥ 0.70 |
| Split method | KFold(n_splits=5, shuffle=True) |
| Split seed (`random_state`) | 42 |
| Training seed | configurable, default 0 |

Published data splitting scripts

The repo includes deterministic split generation code used by the paper:

- `merits/data/splits.py`
- `merits/data/segmentation_split.py`
- `merits/scripts/create_splits_brats2020.py`
- `merits/scripts/create_segmentation_split_brats2020.py`

