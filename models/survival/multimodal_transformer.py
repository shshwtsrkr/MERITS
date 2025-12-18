from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Residual3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.skip is not None:
            identity = self.skip(identity)
        return self.relu(out + identity)


class MultimodalTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        tabular_dim: int = 2,
        d_model: int = 256,
        n_heads: int = 8,
        num_layers: int = 8,
        grid: tuple[int, int, int] = (4, 4, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.grid = grid
        self.n_image_tokens = grid[0] * grid[1] * grid[2]
        self.d_model = d_model
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, d_model // 2, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(d_model // 2),
            nn.ReLU(inplace=True),
            Residual3DBlock(d_model // 2, d_model // 2, stride=1),
            Residual3DBlock(d_model // 2, d_model, stride=2),
            Residual3DBlock(d_model, d_model, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool3d(output_size=self.grid)
        self.mgap_proj = nn.Linear(d_model, d_model)
        self.tabular_proj = nn.Sequential(
            nn.Linear(tabular_dim, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, 1 + self.n_image_tokens + 2, d_model))
        self.token_drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head_risk = nn.Linear(d_model, 1)

    def forward(self, vol: torch.Tensor, mask: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        B = vol.size(0)
        feat = self.stem(vol)
        pooled = self.pool(feat)
        vol_tokens = pooled.view(B, self.d_model, -1).permute(0, 2, 1)
        mask_resized = F.interpolate(mask, size=feat.shape[2:], mode="trilinear", align_corners=False)
        denom = mask_resized.sum(dim=(2, 3, 4)) + 1e-8
        h_tilde = (feat * mask_resized).sum(dim=(2, 3, 4)) / denom
        x_mgap = self.mgap_proj(h_tilde).unsqueeze(1)
        tab_tok = self.tabular_proj(tab).unsqueeze(1)
        cls = self.cls_token.repeat(B, 1, 1)
        tokens = torch.cat([cls, vol_tokens, x_mgap, tab_tok], dim=1)
        tokens = self.token_drop(tokens + self.pos_embedding[:, : tokens.size(1), :])
        out = self.transformer(tokens)
        cls_out = self.norm(out[:, 0])
        return self.head_risk(cls_out).squeeze(1)

