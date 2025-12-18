from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SwinUNETR


class CBAM3DRes(nn.Module):
    def __init__(self, channels: int, r: int = 16, k: int = 7, rezero_init: float = 0.1, max_groups: int = 8):
        super().__init__()
        mid = max(channels // r, 4)
        self.avg = nn.AdaptiveAvgPool3d(1)
        self.maxp = nn.AdaptiveMaxPool3d(1)
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid, channels, kernel_size=1, bias=False),
        )
        self.sigmoid_ch = nn.Sigmoid()
        p = k // 2
        self.spatial_conv = nn.Conv3d(2, 1, kernel_size=k, padding=p, bias=False)
        self.sigmoid_sp = nn.Sigmoid()

        def gn(ch: int) -> nn.GroupNorm:
            for g in (8, 4, 2, 1):
                if g <= max_groups and ch % g == 0:
                    return nn.GroupNorm(g, ch)
            return nn.GroupNorm(1, ch)

        self.post_gn = gn(channels)
        self.alpha = nn.Parameter(torch.tensor(float(rezero_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ch = self.mlp(self.avg(x)) + self.mlp(self.maxp(x))
        x_ch = x * self.sigmoid_ch(ch)
        avg = torch.mean(x_ch, dim=1, keepdim=True)
        mx = torch.max(x_ch, dim=1, keepdim=True).values
        x_sp = x_ch * self.sigmoid_sp(self.spatial_conv(torch.cat([avg, mx], dim=1)))
        x_sp = self.post_gn(x_sp)
        return x + self.alpha * x_sp


class AttentionGate3D(nn.Module):
    def __init__(self, in_skip: int, in_dec: int, inter: int | None = None):
        super().__init__()
        if inter is None:
            inter = max(8, min(in_skip, in_dec) // 2)
        self.theta_x = nn.Conv3d(in_skip, inter, kernel_size=1, bias=False)
        self.phi_g = nn.Conv3d(in_dec, inter, kernel_size=1, bias=False)
        self.bn = nn.GroupNorm(1, inter)
        self.relu = nn.ReLU(inplace=True)
        self.psi = nn.Conv3d(inter, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_skip: torch.Tensor, g_dec: torch.Tensor) -> torch.Tensor:
        if g_dec.shape[2:] != x_skip.shape[2:]:
            g_dec = F.interpolate(g_dec, size=x_skip.shape[2:], mode="trilinear", align_corners=False)
        q = self.theta_x(x_skip)
        k = self.phi_g(g_dec)
        a = self.relu(self.bn(q + k))
        attn = self.sigmoid(self.psi(a))
        return x_skip * attn


class PPM3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bins: tuple[int, ...] = (1, 2, 3, 6)):
        super().__init__()
        proj = max(in_ch // 4, 8)
        self.paths = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool3d((b, b, b)),
                    nn.Conv3d(in_ch, proj, kernel_size=1, bias=False),
                    nn.GroupNorm(1, proj),
                    nn.SiLU(inplace=True),
                )
                for b in bins
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(in_ch + proj * len(bins), out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(1, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hwd = x.shape[2:]
        feats: list[torch.Tensor] = [x]
        for p in self.paths:
            y = p(x)
            y = F.interpolate(y, size=hwd, mode="trilinear", align_corners=False)
            feats.append(y)
        return self.fuse(torch.cat(feats, dim=1))


class SwinUNETRWithCBAM(SwinUNETR):
    def __init__(self, *args, cbam_rezero: float = 0.1, **kwargs):
        self._cbam_rezero = cbam_rezero
        if "img_size" in kwargs:
            kwargs.pop("img_size")
        super().__init__(*args, **kwargs)
        self._gate_map = nn.ModuleDict()
        self._cbam_map = nn.ModuleDict()
        self._ppm = None
        self._ppm_in_ch = None

    def _get_gate(self, in_skip: int, in_dec: int, device: torch.device):
        key = f"{int(in_skip)}->{int(in_dec)}"
        if key not in self._gate_map:
            self._gate_map[key] = AttentionGate3D(int(in_skip), int(in_dec)).to(device)
        else:
            mod = self._gate_map[key]
            if next(mod.parameters()).device != device:
                mod.to(device)
        return self._gate_map[key]

    def _get_cbam(self, channels: int, k: int, device: torch.device):
        key = f"{int(channels)}|k={int(k)}"
        if key not in self._cbam_map:
            self._cbam_map[key] = CBAM3DRes(int(channels), k=int(k), rezero_init=self._cbam_rezero).to(device)
        else:
            mod = self._cbam_map[key]
            if next(mod.parameters()).device != device:
                mod.to(device)
        return self._cbam_map[key]

    def _ensure_ppm(self, channels: int, device: torch.device):
        if self._ppm is None or self._ppm_in_ch != int(channels):
            self._ppm = PPM3D(int(channels), int(channels)).to(device)
            self._ppm_in_ch = int(channels)
        elif next(self._ppm.parameters()).device != device:
            self._ppm.to(device)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        dev = x_in.device
        hs = self.swinViT(x_in, self.normalize)
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hs[0])
        enc2 = self.encoder3(hs[1])
        enc3 = self.encoder4(hs[2])
        bott = self.encoder10(hs[4])
        self._ensure_ppm(bott.shape[1], dev)
        bott = self._ppm(bott)

        hs3_g = self._get_gate(hs[3].shape[1], bott.shape[1], dev)(hs[3], bott)
        dec3 = self.decoder5(bott, hs3_g)
        dec3 = self._get_cbam(dec3.shape[1], 7, dev)(dec3)

        enc3_g = self._get_gate(enc3.shape[1], dec3.shape[1], dev)(enc3, dec3)
        dec2 = self.decoder4(dec3, enc3_g)
        dec2 = self._get_cbam(dec2.shape[1], 5, dev)(dec2)

        enc2_g = self._get_gate(enc2.shape[1], dec2.shape[1], dev)(enc2, dec2)
        dec1 = self.decoder3(dec2, enc2_g)
        dec1 = self._get_cbam(dec1.shape[1], 3, dev)(dec1)

        enc1_g = self._get_gate(enc1.shape[1], dec1.shape[1], dev)(enc1, dec1)
        dec0 = self.decoder2(dec1, enc1_g)
        dec0 = self._get_cbam(dec0.shape[1], 3, dev)(dec0)

        enc0_g = self._get_gate(enc0.shape[1], dec0.shape[1], dev)(enc0, dec0)
        out = self.decoder1(dec0, enc0_g)
        return self.out(out)

