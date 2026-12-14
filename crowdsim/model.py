from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import geometry as G

POS_SCALE = 2.0
VEL_SCALE = 1.5
CENTER = torch.tensor([C.DIVIDER_CENTER[0], C.EXIT_Y])


class MapSampler(nn.Module):
    def __init__(self, include_divider: bool):
        super().__init__()
        tiles = [torch.from_numpy(G.obstacle_raster(c, include_divider)) for c in C.CONDITIONS]
        self.register_buffer("raster", torch.cat(tiles, 1)[None, None])
        H, W = G.RASTER_SHAPE
        self.H, self.W, self.n = H, W, len(C.CONDITIONS)
        half = C.PATCH_EXTENT / 2
        off = (torch.arange(C.PATCH_SIZE) + 0.5) / C.PATCH_SIZE * C.PATCH_EXTENT - half
        gy, gx = torch.meshgrid(off, off, indexing="ij")
        self.register_buffer("offs", torch.stack([gx, gy], -1))

    def forward(self, cur: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = cur.shape[0]
        xy = cur[:, None, None, :] + self.offs
        px = (xy[..., 0] - G.RASTER_ORIGIN[0]) / C.MAP_RES + cond[:, None, None] * self.W
        py = (xy[..., 1] - G.RASTER_ORIGIN[1]) / C.MAP_RES
        gx = (px + 0.0) / (self.W * self.n) * 2 - 1
        gy = py / self.H * 2 - 1
        grid = torch.stack([gx, gy], -1).reshape(1, B * C.PATCH_SIZE, C.PATCH_SIZE, 2)
        out = F.grid_sample(self.raster, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return out.reshape(B, 1, C.PATCH_SIZE, C.PATCH_SIZE)


def track_features(hist: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    rel = (hist - ref[..., None, :]) / POS_SCALE
    vel = torch.diff(hist, dim=-2, prepend=hist[..., :1, :]) / C.SAMPLE_DT
    vel[..., 0, :] = vel[..., 1, :]
    return torch.cat([rel, vel / VEL_SCALE], -1)


class SceneSocialTransformer(nn.Module):
    def __init__(self, include_divider: bool, d: int = 128, layers: int = 4, heads: int = 4,
                 dropout: float = 0.1, use_map: bool = True):
        super().__init__()
        self.use_map = use_map
        self.sampler = MapSampler(include_divider)
        self.hist_in = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.time_emb = nn.Parameter(torch.randn(C.OBS_LEN, d) * 0.02)
        self.nbr_in = nn.Sequential(nn.Linear(C.OBS_LEN * 6 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.cls_in = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 1, 1), nn.GELU(),
            nn.Conv2d(64, d, 3, 2, 1), nn.GELU(), nn.Conv2d(d, d, 3, 2, 1))
        self.map_pos = nn.Parameter(torch.randn(16, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(),
                                  nn.Linear(2 * d, C.PRED_LEN * 2))

    def forward(self, hist, nbr_hist, nbr_mask, cond):
        cur = hist[:, -1]
        B = hist.shape[0]
        h = self.hist_in(track_features(hist, cur)) + self.time_emb + self.type_emb[1]
        cls = self.cls_in((cur - CENTER.to(cur)) / 5.0)[:, None] + self.type_emb[0]
        nf = track_features(nbr_hist, cur[:, None, :])
        rel_same = (nbr_hist - hist[:, None]) / POS_SCALE
        dist = torch.linalg.norm(nbr_hist[:, :, -1] - cur[:, None], dim=-1, keepdim=True) / POS_SCALE
        nin = torch.cat([nf.flatten(2), rel_same.flatten(2), dist], -1)
        nin = torch.nan_to_num(nin, 0.0)
        n = self.nbr_in(nin) + self.type_emb[2]
        tokens = [cls, h, n]
        pad = [torch.zeros(B, 1 + C.OBS_LEN, dtype=torch.bool, device=hist.device), ~nbr_mask]
        if self.use_map:
            patch = self.sampler(cur, cond)
            m = self.cnn(patch).flatten(2).transpose(1, 2) + self.map_pos + self.type_emb[3]
            tokens.append(m)
            pad.append(torch.zeros(B, m.shape[1], dtype=torch.bool, device=hist.device))
        x = self.encoder(torch.cat(tokens, 1), src_key_padding_mask=torch.cat(pad, 1))
        off = self.head(x[:, 0]).view(B, C.PRED_LEN, 2) * POS_SCALE
        return cur[:, None] + torch.cumsum(off, 1)


class LSTMBaseline(nn.Module):
    def __init__(self, d: int = 128):
        super().__init__()
        self.inp = nn.Linear(4, d)
        self.enc = nn.LSTM(d, d, 2, batch_first=True)
        self.out = nn.Linear(d, C.PRED_LEN * 2)
        self.abs = nn.Linear(2, d)

    def forward(self, hist, nbr_hist, nbr_mask, cond):
        cur = hist[:, -1]
        x = self.inp(track_features(hist, cur))
        x = x + self.abs((cur - CENTER.to(cur)) / 5.0)[:, None]
        _, (h, _) = self.enc(x)
        off = self.out(h[-1]).view(-1, C.PRED_LEN, 2) * POS_SCALE
        return cur[:, None] + torch.cumsum(off, 1)


def constant_velocity(hist: torch.Tensor) -> torch.Tensor:
    v = (hist[:, -1] - hist[:, -3]) / (2 * C.SAMPLE_DT)
    steps = torch.arange(1, C.PRED_LEN + 1, device=hist.device, dtype=hist.dtype) * C.SAMPLE_DT
    return hist[:, -1, None] + v[:, None] * steps[None, :, None]
