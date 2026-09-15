from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from timm.models.layers import DropPath

# Reuse the official Forecast-MAE layers that do not depend on AV2 or NATTEN.
from src.model.layers.lane_embedding import LaneEmbeddingLayer
from src.model.layers.multimodal_decoder import MultimodalDecoder
from src.model.layers.transformer_blocks import Block


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_roots(value: str) -> List[Path]:
    roots = [Path(x.strip()) for x in value.split(",") if x.strip()]
    if not roots:
        raise ValueError("--data-roots did not contain any usable paths")
    return roots


def torch_load_cpu(path: Path):
    # Compatible with both older and newer PyTorch defaults.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


# -----------------------------------------------------------------------------
# Pure-PyTorch equivalent of the old NATTEN 1-D module used by Forecast-MAE.
#
# Forecast-MAE's official AgentEmbeddingLayer imports
# natten.NeighborhoodAttention1D. Native Windows NATTEN builds are fragile.
# This module keeps the same learnable projections, relative-position bias,
# boundary-shifted K-neighborhood, softmax, and output projection. It changes
# only the execution backend, not the model's learnable architecture.
# -----------------------------------------------------------------------------

class NeighborhoodAttention1DCompat(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        dilation: Optional[int] = None,
    ) -> None:
        super().__init__()
        if kernel_size <= 1 or kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd and > 1, got {kernel_size}")
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation or 1)
        if self.dilation != 1:
            raise NotImplementedError(
                "Forecast-MAE uses dilation=1; the compatibility backend only implements that setting."
            )
        self.window_size = self.kernel_size
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rpb = nn.Parameter(torch.zeros(num_heads, 2 * kernel_size - 1))
        nn.init.trunc_normal_(self.rpb, std=0.02, mean=0.0, a=-2.0, b=2.0)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        B, original_len, C = x.shape
        L = original_len
        if L < self.window_size:
            x = F.pad(x, (0, 0, 0, self.window_size - L))
            L = x.shape[1]

        qkv = (
            self.qkv(x)
            .reshape(B, L, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]  # [B,H,L,D]

        query_idx = torch.arange(L, device=x.device)
        start = torch.clamp(
            query_idx - self.kernel_size // 2,
            min=0,
            max=L - self.kernel_size,
        )
        offsets = torch.arange(self.kernel_size, device=x.device)
        key_idx = start[:, None] + offsets[None, :]  # [L,K]

        k_neighbors = k[:, :, key_idx, :]  # [B,H,L,K,D]
        v_neighbors = v[:, :, key_idx, :]  # [B,H,L,K,D]

        attn = (q.unsqueeze(-2) * k_neighbors).sum(dim=-1)  # [B,H,L,K]
        relative_idx = key_idx - query_idx[:, None] + (self.kernel_size - 1)
        relative_bias = self.rpb[:, relative_idx]  # [H,L,K]
        attn = attn + relative_bias.unsqueeze(0)
        attn = self.attn_drop(attn.softmax(dim=-1))

        out = (attn.unsqueeze(-1) * v_neighbors).sum(dim=-2)  # [B,H,L,D]
        out = out.permute(0, 2, 1, 3).reshape(B, L, C)
        if L != original_len:
            out = out[:, :original_len]
        return self.proj_drop(self.proj(out))


class ConvTokenizer(nn.Module):
    def __init__(self, in_chans: int = 3, embed_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Conv1d(
            in_chans, embed_dim, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 1)


class ConvDownsampler(nn.Module):
    def __init__(self, dim: int, norm_layer=nn.LayerNorm) -> None:
        super().__init__()
        self.reduction = nn.Conv1d(
            dim, 2 * dim, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.norm = norm_layer(2 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduction(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.norm(x)


class LocalMlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class NATLayerCompat(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: int = 7,
        dilation: Optional[int] = None,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = NeighborhoodAttention1DCompat(
            dim=dim,
            kernel_size=kernel_size,
            dilation=dilation,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = LocalMlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class NATBlockCompat(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        kernel_size: int,
        downsample: bool,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                NATLayerCompat(
                    dim=dim,
                    num_heads=num_heads,
                    kernel_size=kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i]
                    if isinstance(drop_path, list)
                    else drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        self.downsample = (
            ConvDownsampler(dim, norm_layer)
            if downsample
            else None
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for block in self.blocks:
            x = block(x)
        if self.downsample is None:
            return x, x
        return self.downsample(x), x


class AgentEmbeddingLayerCompat(nn.Module):
    """Architecture-equivalent copy of Forecast-MAE AgentEmbeddingLayer."""

    def __init__(
        self,
        in_chans: int = 3,
        embed_dim: int = 32,
        mlp_ratio: float = 3.0,
        kernel_size=(3, 3, 5),
        depths=(2, 2, 2),
        num_heads=(2, 4, 8),
        out_indices=(0, 1, 2),
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.2,
        norm_layer=nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.embed = ConvTokenizer(in_chans, embed_dim)
        self.num_levels = len(depths)
        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_levels)]
        self.out_indices = tuple(out_indices)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.levels = nn.ModuleList()
        for i in range(self.num_levels):
            self.levels.append(
                NATBlockCompat(
                    dim=int(embed_dim * 2**i),
                    depth=depths[i],
                    num_heads=num_heads[i],
                    kernel_size=kernel_size[i],
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    norm_layer=norm_layer,
                    downsample=(i < self.num_levels - 1),
                )
            )

        for i_layer in self.out_indices:
            self.add_module(
                f"norm{i_layer}", norm_layer(self.num_features[i_layer])
            )

        out_dim = self.num_features[-1]
        self.lateral_convs = nn.ModuleList(
            [
                nn.Conv1d(self.num_features[i_layer], out_dim, 3, padding=1)
                for i_layer in self.out_indices
            ]
        )
        self.fpn_conv = nn.Conv1d(out_dim, out_dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,T]
        x = self.embed(x)
        outputs = []
        for idx, level in enumerate(self.levels):
            x, x_out = level(x)
            if idx in self.out_indices:
                norm = getattr(self, f"norm{idx}")
                outputs.append(norm(x_out).permute(0, 2, 1).contiguous())

        laterals = [
            lateral(outputs[i]) for i, lateral in enumerate(self.lateral_convs)
        ]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[-1],
                mode="linear",
                align_corners=False,
            )
        return self.fpn_conv(laterals[0])[:, :, -1]


# -----------------------------------------------------------------------------
# Dataset adapter
# -----------------------------------------------------------------------------

def resample_polyline(xy: torch.Tensor, n_points: int = 20) -> torch.Tensor:
    xy = xy.float()
    if xy.shape[0] == 0:
        return torch.zeros(n_points, 2, dtype=torch.float32)
    if xy.shape[0] == 1:
        return xy[:1].repeat(n_points, 1)

    seg = torch.linalg.norm(xy[1:] - xy[:-1], dim=-1)
    keep = torch.cat(
        [torch.ones(1, dtype=torch.bool), seg > 1e-6],
        dim=0,
    )
    xy = xy[keep]
    if xy.shape[0] == 1:
        return xy.repeat(n_points, 1)

    seg = torch.linalg.norm(xy[1:] - xy[:-1], dim=-1)
    arc = torch.cat([torch.zeros(1), torch.cumsum(seg, dim=0)])
    total = float(arc[-1].item())
    if total <= 1e-6:
        return xy[:1].repeat(n_points, 1)

    targets = torch.linspace(0.0, total, n_points)
    idx_hi = torch.searchsorted(arc, targets, right=False).clamp(1, len(arc) - 1)
    idx_lo = idx_hi - 1
    denom = (arc[idx_hi] - arc[idx_lo]).clamp_min(1e-6)
    alpha = ((targets - arc[idx_lo]) / denom).unsqueeze(-1)
    return xy[idx_lo] + alpha * (xy[idx_hi] - xy[idx_lo])


class WorkZoneForecastMAEDataset(Dataset):
    def __init__(
        self,
        roots: List[Path],
        split: str,
        fps: int = 5,
        history_steps: int = 10,
        future_steps: int = 25,
        max_agents: int = 20,
        max_lanes: int = 74,
        lane_points: int = 20,
        include_wz_as_map: bool = True,
        include_workers_as_map: bool = True,
        limit: int = 0,
    ) -> None:
        super().__init__()
        self.paths: List[Path] = []
        for root in roots:
            folder = root / f"{fps}hz" / split
            self.paths.extend(sorted(folder.glob("*.pt")))
        if limit > 0:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise RuntimeError(
                f"No .pt files found for split={split} under roots={roots}"
            )

        self.fps = int(fps)
        self.history_steps = int(history_steps)
        self.future_steps = int(future_steps)
        self.max_agents = int(max_agents)
        self.max_lanes = int(max_lanes)
        self.lane_points = int(lane_points)
        self.include_wz_as_map = bool(include_wz_as_map)
        self.include_workers_as_map = bool(include_workers_as_map)
        self.num_map_tokens = (
            self.max_lanes
            + (5 if self.include_wz_as_map else 0)
            + (2 if self.include_workers_as_map else 0)
        )

    def __len__(self) -> int:
        return len(self.paths)

    def _build_actors(self, sample: Dict) -> Dict[str, torch.Tensor]:
        ego = sample["ego_hist"].float()
        agents = sample["agent_hist"].float()
        agent_mask = sample["agent_mask"].bool()

        H = self.history_steps
        Fh = self.future_steps
        if ego.shape[0] != H:
            raise ValueError(f"Expected ego history length {H}, got {ego.shape}")
        if sample["future_xy"].shape[0] != Fh:
            raise ValueError(
                f"Expected future length {Fh}, got {sample['future_xy'].shape}"
            )

        K = min(self.max_agents, agents.shape[1])
        N = 1 + self.max_agents

        positions = torch.zeros(N, H, 2, dtype=torch.float32)
        headings = torch.zeros(N, H, dtype=torch.float32)
        speeds = torch.zeros(N, H, dtype=torch.float32)
        hist_valid = torch.zeros(N, H, dtype=torch.bool)

        positions[0] = ego[:, 0:2]
        headings[0] = ego[:, 4]
        speeds[0] = ego[:, 5]
        hist_valid[0] = True

        if K > 0:
            positions[1 : 1 + K] = agents[:, :K, 0:2].permute(1, 0, 2)
            headings[1 : 1 + K] = agents[:, :K, 4].permute(1, 0)
            speeds[1 : 1 + K] = agents[:, :K, 5].permute(1, 0)
            hist_valid[1 : 1 + K] = agent_mask[:, :K].permute(1, 0)

        centers = torch.zeros(N, 2, dtype=torch.float32)
        center_angles = torch.zeros(N, dtype=torch.float32)
        for actor_idx in range(N):
            valid_idx = torch.where(hist_valid[actor_idx])[0]
            if len(valid_idx) > 0:
                last_idx = int(valid_idx[-1])
                centers[actor_idx] = positions[actor_idx, last_idx]
                center_angles[actor_idx] = headings[actor_idx, last_idx]

        # Official AV2 extractor representation: step-wise displacement.
        x = torch.zeros(N, H, 2, dtype=torch.float32)
        velocity_diff = torch.zeros(N, H, dtype=torch.float32)
        if H > 1:
            pair_valid = hist_valid[:, 1:] & hist_valid[:, :-1]
            x[:, 1:] = torch.where(
                pair_valid.unsqueeze(-1),
                positions[:, 1:] - positions[:, :-1],
                torch.zeros_like(positions[:, 1:]),
            )
            velocity_diff[:, 1:] = torch.where(
                pair_valid,
                speeds[:, 1:] - speeds[:, :-1],
                torch.zeros_like(speeds[:, 1:]),
            )

        # Only ego future is available in the final WorkZone .pt schema.
        y = torch.zeros(N, Fh, 2, dtype=torch.float32)
        future_valid = torch.zeros(N, Fh, dtype=torch.bool)
        y[0] = sample["future_xy"].float() - centers[0].unsqueeze(0)
        future_valid[0] = True

        padding_mask = torch.cat([~hist_valid, ~future_valid], dim=-1)
        x_attr = torch.zeros(N, 3, dtype=torch.uint8)
        x_attr[:, 2] = 0  # combined actor type: vehicle

        return {
            "x": x,
            "y": y,
            "x_attr": x_attr,
            "x_positions": positions,
            "x_centers": centers,
            "x_angles": headings,
            "x_velocity_diff": velocity_diff,
            "x_padding_mask": padding_mask,
        }

    def _set_point_token(
        self,
        lane_positions: torch.Tensor,
        lane_centers: torch.Tensor,
        lane_angles: torch.Tensor,
        lane_padding_mask: torch.Tensor,
        slot: int,
        xy: torch.Tensor,
    ) -> None:
        lane_positions[slot] = xy.view(1, 2).repeat(self.lane_points, 1)
        lane_centers[slot] = xy
        lane_angles[slot] = 0.0
        lane_padding_mask[slot] = False

    def _build_map(self, sample: Dict) -> Dict[str, torch.Tensor]:
        M = self.num_map_tokens
        P = self.lane_points
        lane_positions = torch.zeros(M, P, 2, dtype=torch.float32)
        lane_centers = torch.zeros(M, 2, dtype=torch.float32)
        lane_angles = torch.zeros(M, dtype=torch.float32)
        lane_padding_mask = torch.ones(M, P, dtype=torch.bool)
        lane_attr = torch.zeros(M, 3, dtype=torch.float32)

        raw_lane = sample["lane_feat"].float()
        raw_point_mask = sample["lane_point_mask"].bool()
        raw_lane_mask = sample["lane_mask"].bool()
        L = min(self.max_lanes, raw_lane.shape[0])

        for lane_idx in range(L):
            if not bool(raw_lane_mask[lane_idx]):
                continue
            valid = raw_point_mask[lane_idx]
            xy = raw_lane[lane_idx, valid, 0:2]
            if xy.shape[0] == 0:
                continue
            poly = resample_polyline(xy, P)
            lane_positions[lane_idx] = poly
            lane_padding_mask[lane_idx] = False
            lane_centers[lane_idx] = poly[9:11].mean(dim=0)
            delta = poly[10] - poly[9]
            lane_angles[lane_idx] = torch.atan2(delta[1], delta[0])

        slot = self.max_lanes
        if self.include_wz_as_map:
            wz = sample.get("wz_feat")
            if wz is not None:
                wz = wz.float()
                for j in range(5):
                    if j < wz.shape[0] and float(wz[j, 2]) > 0.5:
                        self._set_point_token(
                            lane_positions,
                            lane_centers,
                            lane_angles,
                            lane_padding_mask,
                            slot + j,
                            wz[j, 0:2],
                        )
            slot += 5

        if self.include_workers_as_map:
            workers = sample.get("wz_worker_feat")
            if workers is not None:
                workers = workers.float()
                for j in range(2):
                    if j < workers.shape[0] and float(workers[j, 2]) > 0.5:
                        self._set_point_token(
                            lane_positions,
                            lane_centers,
                            lane_angles,
                            lane_padding_mask,
                            slot + j,
                            workers[j, 0:2],
                        )

        return {
            "lane_positions": lane_positions,
            "lane_centers": lane_centers,
            "lane_angles": lane_angles,
            "lane_attr": lane_attr,
            "lane_padding_mask": lane_padding_mask,
        }

    def __getitem__(self, index: int) -> Dict:
        path = self.paths[index]
        sample = torch_load_cpu(path)
        out = {}
        out.update(self._build_actors(sample))
        out.update(self._build_map(sample))
        out["sample_id"] = path.stem
        return out


def collate_workzone(batch: List[Dict]) -> Dict:
    tensor_keys = [
        "x",
        "y",
        "x_attr",
        "x_positions",
        "x_centers",
        "x_angles",
        "x_velocity_diff",
        "x_padding_mask",
        "lane_positions",
        "lane_centers",
        "lane_angles",
        "lane_attr",
        "lane_padding_mask",
    ]
    data = {k: torch.stack([b[k] for b in batch], dim=0) for k in tensor_keys}
    data["x_key_padding_mask"] = data["x_padding_mask"][:, :, : data["x"].shape[2]].all(-1)
    data["lane_key_padding_mask"] = data["lane_padding_mask"].all(-1)
    data["sample_id"] = [b["sample_id"] for b in batch]
    return data


def move_batch(batch: Dict, device: torch.device) -> Dict:
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }


# -----------------------------------------------------------------------------
# Forecast-MAE models adapted only for WorkZone horizons and available labels.
# -----------------------------------------------------------------------------

class ForecastMAEPretrain(nn.Module):
    def __init__(
        self,
        history_steps: int = 10,
        future_steps: int = 25,
        lane_points: int = 20,
        embed_dim: int = 128,
        encoder_depth: int = 4,
        decoder_depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop_path: float = 0.2,
        history_mask_ratio: float = 0.4,
        lane_mask_ratio: float = 0.5,
        loss_weight=(1.0, 1.0, 0.35),
    ) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.lane_points = lane_points
        self.embed_dim = embed_dim
        self.history_mask_ratio = history_mask_ratio
        self.lane_mask_ratio = lane_mask_ratio
        self.loss_weight = tuple(loss_weight)

        self.hist_embed = AgentEmbeddingLayerCompat(
            4, embed_dim // 4, drop_path_rate=drop_path
        )
        self.future_embed = AgentEmbeddingLayerCompat(
            3, embed_dim // 4, drop_path_rate=drop_path
        )
        self.lane_embed = LaneEmbeddingLayer(3, embed_dim)

        self.pos_embed = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        encoder_dpr = [
            x.item() for x in torch.linspace(0, drop_path, encoder_depth)
        ]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_path=encoder_dpr[i],
                )
                for i in range(encoder_depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.decoder_embed = nn.Linear(embed_dim, embed_dim, bias=True)
        self.decoder_pos_embed = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        decoder_dpr = [
            x.item() for x in torch.linspace(0, drop_path, decoder_depth)
        ]
        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_path=decoder_dpr[i],
                )
                for i in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(embed_dim)

        self.actor_type_embed = nn.Parameter(torch.empty(4, embed_dim))
        self.lane_type_embed = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.lane_mask_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.future_mask_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.history_mask_token = nn.Parameter(torch.empty(1, 1, embed_dim))

        self.future_pred = nn.Linear(embed_dim, future_steps * 2)
        self.history_pred = nn.Linear(embed_dim, history_steps * 2)
        self.lane_pred = nn.Linear(embed_dim, lane_points * 2)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        for parameter in [
            self.actor_type_embed,
            self.lane_type_embed,
            self.future_mask_token,
            self.lane_mask_token,
            self.history_mask_token,
        ]:
            nn.init.normal_(parameter, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    @staticmethod
    def _safe_l1(
        prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if bool(mask.any()):
            return F.l1_loss(prediction[mask], target[mask])
        return prediction.sum() * 0.0

    @staticmethod
    def _safe_mse(
        prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if bool(mask.any()):
            return F.mse_loss(prediction[mask], target[mask])
        return prediction.sum() * 0.0

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        H, Fh = self.history_steps, self.future_steps
        hist_padding = data["x_padding_mask"][:, :, :H]
        future_padding = data["x_padding_mask"][:, :, H : H + Fh]

        hist_input = torch.cat(
            [
                data["x"],
                data["x_velocity_diff"].unsqueeze(-1),
                (~hist_padding).unsqueeze(-1),
            ],
            dim=-1,
        )
        B, N, _, _ = hist_input.shape
        hist_token = self.hist_embed(
            hist_input.reshape(B * N, H, 4).permute(0, 2, 1).contiguous()
        ).reshape(B, N, self.embed_dim)

        future_input = torch.cat(
            [data["y"], (~future_padding).unsqueeze(-1)], dim=-1
        )
        future_token = self.future_embed(
            future_input.reshape(B * N, Fh, 3).permute(0, 2, 1).contiguous()
        ).reshape(B, N, self.embed_dim)

        lane_padding = data["lane_padding_mask"]
        lane_normalized = (
            data["lane_positions"] - data["lane_centers"].unsqueeze(-2)
        )
        lane_input = torch.cat(
            [lane_normalized, (~lane_padding).unsqueeze(-1)], dim=-1
        )
        _, M, P, _ = lane_input.shape
        lane_token = self.lane_embed(
            lane_input.reshape(B * M, P, 3).contiguous()
        ).reshape(B, M, self.embed_dim)

        actor_type = self.actor_type_embed[data["x_attr"][..., 2].long()]
        hist_token = hist_token + actor_type
        future_token = future_token + actor_type
        lane_token = lane_token + self.lane_type_embed

        all_centers = torch.cat(
            [data["x_centers"], data["x_centers"], data["lane_centers"]],
            dim=1,
        )
        actor_angle = data["x_angles"][:, :, H - 1]
        all_angles = torch.cat(
            [actor_angle, actor_angle, data["lane_angles"]], dim=1
        )
        angle_xy = torch.stack(
            [torch.cos(all_angles), torch.sin(all_angles)], dim=-1
        )
        pos_features = torch.cat([all_centers, angle_xy], dim=-1)
        position = self.pos_embed(pos_features)
        hist_token = hist_token + position[:, :N]
        future_token = future_token + position[:, N : 2 * N]
        lane_token = lane_token + position[:, 2 * N :]

        visible_sequences = []
        hist_keep_ids: List[torch.Tensor] = []
        future_keep_ids: List[torch.Tensor] = []
        lane_keep_ids: List[torch.Tensor] = []

        valid_hist_mask = ~data["x_key_padding_mask"]
        valid_future_mask = ~future_padding.all(-1)
        valid_lane_mask = ~data["lane_key_padding_mask"]

        for b in range(B):
            valid_hist = torch.where(valid_hist_mask[b])[0]
            valid_future = torch.where(valid_future_mask[b])[0]

            # Complementary masking. With WorkZone, only the ego has future
            # labels, so Bernoulli masking across samples is the faithful
            # single-target analogue of actor-wise complementary masking.
            mask_history = (
                torch.rand(len(valid_future), device=hist_token.device)
                < self.history_mask_ratio
            )
            keep_future = valid_future[mask_history]

            hist_keep_mask = torch.ones(
                len(valid_hist), dtype=torch.bool, device=hist_token.device
            )
            if len(keep_future) > 0:
                hist_keep_mask &= ~torch.isin(valid_hist, keep_future)
            keep_hist = valid_hist[hist_keep_mask]

            valid_lane = torch.where(valid_lane_mask[b])[0]
            if len(valid_lane) > 0:
                num_keep_lane = max(
                    1,
                    int(math.ceil(
                        len(valid_lane) * (1.0 - self.lane_mask_ratio)
                    )),
                )
                lane_order = torch.randperm(
                    len(valid_lane), device=hist_token.device
                )
                keep_lane = valid_lane[lane_order[:num_keep_lane]]
            else:
                keep_lane = valid_lane

            hist_keep_ids.append(keep_hist)
            future_keep_ids.append(keep_future)
            lane_keep_ids.append(keep_lane)

            visible_sequences.append(
                torch.cat(
                    [
                        hist_token[b, keep_hist],
                        future_token[b, keep_future],
                        lane_token[b, keep_lane],
                    ],
                    dim=0,
                )
            )

        visible = pad_sequence(visible_sequences, batch_first=True)
        visible_padding = pad_sequence(
            [
                torch.zeros(
                    seq.shape[0], dtype=torch.bool, device=seq.device
                )
                for seq in visible_sequences
            ],
            batch_first=True,
            padding_value=True,
        )

        encoded = visible
        for block in self.blocks:
            encoded = block(encoded, key_padding_mask=visible_padding)
        encoded = self.norm(encoded)
        encoded = self.decoder_embed(encoded)

        decoder_hist = self.history_mask_token.repeat(B, N, 1)
        decoder_future = self.future_mask_token.repeat(B, N, 1)
        decoder_lane = self.lane_mask_token.repeat(B, M, 1)

        history_pred_mask = valid_hist_mask.clone()
        future_pred_mask = valid_future_mask.clone()
        lane_pred_mask = valid_lane_mask.clone()

        for b in range(B):
            nh = len(hist_keep_ids[b])
            nf = len(future_keep_ids[b])
            nl = len(lane_keep_ids[b])
            offset = 0
            if nh:
                decoder_hist[b, hist_keep_ids[b]] = encoded[b, offset : offset + nh]
                history_pred_mask[b, hist_keep_ids[b]] = False
                offset += nh
            if nf:
                decoder_future[b, future_keep_ids[b]] = encoded[
                    b, offset : offset + nf
                ]
                future_pred_mask[b, future_keep_ids[b]] = False
                offset += nf
            if nl:
                decoder_lane[b, lane_keep_ids[b]] = encoded[b, offset : offset + nl]
                lane_pred_mask[b, lane_keep_ids[b]] = False

        decoded = torch.cat(
            [decoder_hist, decoder_future, decoder_lane], dim=1
        )
        decoded = decoded + self.decoder_pos_embed(pos_features)
        decoder_padding = torch.cat(
            [
                data["x_key_padding_mask"],
                future_padding.all(-1),
                data["lane_key_padding_mask"],
            ],
            dim=1,
        )
        for block in self.decoder_blocks:
            decoded = block(decoded, key_padding_mask=decoder_padding)
        decoded = self.decoder_norm(decoded)

        decoded_hist = decoded[:, :N]
        decoded_future = decoded[:, N : 2 * N]
        decoded_lane = decoded[:, 2 * N :]

        hist_prediction = self.history_pred(decoded_hist).view(B, N, H, 2)
        future_prediction = self.future_pred(decoded_future).view(B, N, Fh, 2)
        lane_prediction = self.lane_pred(decoded_lane).view(B, M, P, 2)

        history_target = (
            data["x_positions"] - data["x_centers"].unsqueeze(-2)
        )
        history_reg_mask = (~hist_padding) & history_pred_mask.unsqueeze(-1)
        future_reg_mask = (~future_padding) & future_pred_mask.unsqueeze(-1)
        lane_reg_mask = (~lane_padding) & lane_pred_mask.unsqueeze(-1)

        history_loss = self._safe_l1(
            hist_prediction, history_target, history_reg_mask
        )
        future_loss = self._safe_l1(
            future_prediction, data["y"], future_reg_mask
        )
        lane_loss = self._safe_mse(
            lane_prediction, lane_normalized, lane_reg_mask
        )

        loss = (
            self.loss_weight[0] * future_loss
            + self.loss_weight[1] * history_loss
            + self.loss_weight[2] * lane_loss
        )
        return {
            "loss": loss,
            "future_loss": future_loss.detach(),
            "history_loss": history_loss.detach(),
            "lane_loss": lane_loss.detach(),
        }


class ForecastMAEForecast(nn.Module):
    def __init__(
        self,
        history_steps: int = 10,
        future_steps: int = 25,
        embed_dim: int = 128,
        encoder_depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop_path: float = 0.2,
        num_modes: int = 6,
    ) -> None:
        super().__init__()
        if num_modes != 6:
            raise ValueError(
                "The official Forecast-MAE MultimodalDecoder is fixed to six modes."
            )
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.embed_dim = embed_dim

        self.hist_embed = AgentEmbeddingLayerCompat(
            4, embed_dim // 4, drop_path_rate=drop_path
        )
        self.lane_embed = LaneEmbeddingLayer(3, embed_dim)
        self.pos_embed = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        dpr = [x.item() for x in torch.linspace(0, drop_path, encoder_depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop_path=dpr[i],
                )
                for i in range(encoder_depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.actor_type_embed = nn.Parameter(torch.empty(4, embed_dim))
        self.lane_type_embed = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.decoder = MultimodalDecoder(embed_dim, future_steps)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        nn.init.normal_(self.actor_type_embed, std=0.02)
        nn.init.normal_(self.lane_type_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        H = self.history_steps
        hist_padding = data["x_padding_mask"][:, :, :H]
        hist_input = torch.cat(
            [
                data["x"],
                data["x_velocity_diff"].unsqueeze(-1),
                (~hist_padding).unsqueeze(-1),
            ],
            dim=-1,
        )
        B, N, _, _ = hist_input.shape
        actor_feature = self.hist_embed(
            hist_input.reshape(B * N, H, 4).permute(0, 2, 1).contiguous()
        ).reshape(B, N, self.embed_dim)

        lane_padding = data["lane_padding_mask"]
        lane_normalized = (
            data["lane_positions"] - data["lane_centers"].unsqueeze(-2)
        )
        lane_input = torch.cat(
            [lane_normalized, (~lane_padding).unsqueeze(-1)], dim=-1
        )
        _, M, P, _ = lane_input.shape
        lane_feature = self.lane_embed(
            lane_input.reshape(B * M, P, 3).contiguous()
        ).reshape(B, M, self.embed_dim)

        actor_feature = (
            actor_feature
            + self.actor_type_embed[data["x_attr"][..., 2].long()]
        )
        lane_feature = lane_feature + self.lane_type_embed

        centers = torch.cat(
            [data["x_centers"], data["lane_centers"]], dim=1
        )
        angles = torch.cat(
            [data["x_angles"][:, :, H - 1], data["lane_angles"]], dim=1
        )
        angle_xy = torch.stack(
            [torch.cos(angles), torch.sin(angles)], dim=-1
        )
        position = self.pos_embed(torch.cat([centers, angle_xy], dim=-1))

        encoded = torch.cat([actor_feature, lane_feature], dim=1) + position
        key_padding = torch.cat(
            [data["x_key_padding_mask"], data["lane_key_padding_mask"]],
            dim=1,
        )
        for block in self.blocks:
            encoded = block(encoded, key_padding_mask=key_padding)
        encoded = self.norm(encoded)

        # Focal ego is always actor index zero.
        y_hat, pi = self.decoder(encoded[:, 0])
        return {"y_hat": y_hat, "pi": pi}


# -----------------------------------------------------------------------------
# Optimization, losses, metrics, checkpoints
# -----------------------------------------------------------------------------

class WarmupCosLR(_LRScheduler):
    """Exact scheduler used in the official Forecast-MAE repository."""

    def __init__(
        self,
        optimizer,
        min_lr: float,
        lr: float,
        warmup_epochs: int,
        epochs: int,
        last_epoch: int = -1,
    ) -> None:
        self.min_lr = min_lr
        self.lr = lr
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            lr = self.lr * (self.last_epoch + 1) / self.warmup_epochs
        else:
            denominator = max(1, self.epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (
                1.0
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs)
                    / denominator
                )
            )
        return [lr for _ in self.optimizer.param_groups]


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    epochs: int,
    warmup_epochs: int,
):
    decay, no_decay = set(), set()
    whitelist = (
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.MultiheadAttention,
        nn.LSTM,
        nn.GRU,
    )
    blacklist = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.LayerNorm,
        nn.Embedding,
    )

    for module_name, module in model.named_modules():
        for parameter_name, _ in module.named_parameters(recurse=False):
            full_name = (
                f"{module_name}.{parameter_name}"
                if module_name
                else parameter_name
            )
            if "bias" in parameter_name:
                no_decay.add(full_name)
            elif "weight" in parameter_name:
                if isinstance(module, whitelist):
                    decay.add(full_name)
                elif isinstance(module, blacklist):
                    no_decay.add(full_name)
                else:
                    no_decay.add(full_name)
            else:
                no_decay.add(full_name)

    parameter_dict = dict(model.named_parameters())
    missing = set(parameter_dict) - (decay | no_decay)
    no_decay.update(missing)
    if decay & no_decay:
        raise RuntimeError("Some parameters were assigned to both decay groups")

    groups = [
        {
            "params": [parameter_dict[n] for n in sorted(decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [parameter_dict[n] for n in sorted(no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    scheduler = WarmupCosLR(
        optimizer,
        min_lr=1e-6,
        lr=lr,
        warmup_epochs=warmup_epochs,
        epochs=epochs,
    )
    return optimizer, scheduler


def forecasting_loss(
    output: Dict[str, torch.Tensor], data: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    y_hat, pi = output["y_hat"], output["pi"]
    target = data["y"][:, 0]
    summed_l2 = torch.linalg.norm(
        y_hat - target.unsqueeze(1), dim=-1
    ).sum(dim=-1)
    best_mode = summed_l2.argmin(dim=-1)
    best_prediction = y_hat[torch.arange(y_hat.shape[0], device=y_hat.device), best_mode]
    reg_loss = F.smooth_l1_loss(best_prediction, target)
    cls_loss = F.cross_entropy(pi, best_mode.detach())
    return {
        "loss": reg_loss + cls_loss,
        "reg_loss": reg_loss.detach(),
        "cls_loss": cls_loss.detach(),
    }


class ForecastMetricAccumulator:
    def __init__(self) -> None:
        self.min_ade: List[torch.Tensor] = []
        self.official_min_fde: List[torch.Tensor] = []
        self.paired_fde: List[torch.Tensor] = []
        self.top1_ade: List[torch.Tensor] = []
        self.top1_fde: List[torch.Tensor] = []

    @torch.no_grad()
    def update(
        self,
        output: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> None:
        prediction = output["y_hat"].detach().float().cpu()
        scores = output["pi"].detach().float().cpu()
        target = target.detach().float().cpu()

        distance = torch.linalg.norm(
            prediction - target.unsqueeze(1), dim=-1
        )
        ade = distance.mean(dim=-1)
        fde = distance[:, :, -1]

        min_ade, best_ade_idx = ade.min(dim=1)
        official_min_fde = fde.min(dim=1).values
        batch_idx = torch.arange(ade.shape[0])
        paired_fde = fde[batch_idx, best_ade_idx]

        top_idx = scores.argmax(dim=1)
        self.min_ade.append(min_ade)
        self.official_min_fde.append(official_min_fde)
        self.paired_fde.append(paired_fde)
        self.top1_ade.append(ade[batch_idx, top_idx])
        self.top1_fde.append(fde[batch_idx, top_idx])

    def compute(self) -> Dict[str, float]:
        min_ade = torch.cat(self.min_ade)
        official_min_fde = torch.cat(self.official_min_fde)
        paired_fde = torch.cat(self.paired_fde)
        top1_ade = torch.cat(self.top1_ade)
        top1_fde = torch.cat(self.top1_fde)
        return {
            "minADE_6": float(min_ade.mean()),
            "official_minFDE_6": float(official_min_fde.mean()),
            "pairedFDE_at_minADE_6": float(paired_fde.mean()),
            "P90_minADE_6": float(torch.quantile(min_ade, 0.90)),
            "P95_minADE_6": float(torch.quantile(min_ade, 0.95)),
            "MR_2m_6": float((official_min_fde > 2.0).float().mean()),
            "top1_ADE": float(top1_ade.mean()),
            "top1_FDE": float(top1_fde.mean()),
            "num_samples": int(min_ade.numel()),
        }


def transfer_pretrained_encoder(
    pretrain: ForecastMAEPretrain,
    forecast: ForecastMAEForecast,
) -> int:
    source = pretrain.state_dict()
    target = forecast.state_dict()
    transferable_prefixes = (
        "hist_embed.",
        "lane_embed.",
        "pos_embed.",
        "blocks.",
        "norm.",
        "actor_type_embed",
        "lane_type_embed",
    )
    copied = {}
    for key, value in source.items():
        if (
            key.startswith(transferable_prefixes)
            and key in target
            and target[key].shape == value.shape
        ):
            copied[key] = value
    missing, unexpected = forecast.load_state_dict(copied, strict=False)
    print(
        f"[pretrain transfer] copied {len(copied)} tensors; "
        f"forecast-only/unloaded tensors={len(missing)}, unexpected={len(unexpected)}"
    )
    return len(copied)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    best_value: float,
    log: List[Dict],
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_value": best_value,
            "log": log,
            "args": vars(args),
        },
        path,
    )


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    scheduler,
    device: torch.device,
) -> Tuple[int, float, List[Dict]]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return (
        int(checkpoint["epoch"]) + 1,
        float(checkpoint["best_value"]),
        list(checkpoint.get("log", [])),
    )


@torch.no_grad()
def evaluate_pretrain(
    model: ForecastMAEPretrain,
    loader: DataLoader,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    # Fixed validation masking makes checkpoint selection reproducible.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    sums = {"loss": 0.0, "future_loss": 0.0, "history_loss": 0.0, "lane_loss": 0.0}
    count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        batch_size = batch["x"].shape[0]
        for key in sums:
            sums[key] += float(output[key].item()) * batch_size
        count += batch_size
    return {key: value / max(1, count) for key, value in sums.items()}


@torch.no_grad()
def evaluate_forecast(
    model: ForecastMAEForecast,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    model.eval()
    metric = ForecastMetricAccumulator()
    loss_sums = {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0}
    count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        losses = forecasting_loss(output, batch)
        batch_size = batch["x"].shape[0]
        for key in loss_sums:
            loss_sums[key] += float(losses[key].item()) * batch_size
        count += batch_size
        metric.update(output, batch["y"][:, 0])
    return (
        {key: value / max(1, count) for key, value in loss_sums.items()},
        metric.compute(),
    )


def train_pretrain(
    model: ForecastMAEPretrain,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    optimizer, scheduler = build_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.pretrain_epochs,
        warmup_epochs=args.warmup_epochs,
    )
    model.to(device)
    start_epoch, best_value, log = 1, float("inf"), []
    last_path = output_dir / "last_pretrain.pt"
    best_path = output_dir / "best_pretrain.pt"

    if args.resume and last_path.exists():
        start_epoch, best_value, log = load_training_checkpoint(
            last_path, model, optimizer, scheduler, device
        )
        print(f"[resume pretrain] epoch={start_epoch} best_val_loss={best_value:.6f}")

    for epoch in range(start_epoch, args.pretrain_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums = {"loss": 0.0, "future_loss": 0.0, "history_loss": 0.0, "lane_loss": 0.0}
        sample_count = 0
        t0 = time.time()

        progress = tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader),
            desc=f"pretrain {epoch:03d}/{args.pretrain_epochs}",
        )
        for step, batch in progress:
            batch = move_batch(batch, device)
            output = model(batch)
            (output["loss"] / args.grad_accum).backward()

            should_step = (
                step % args.grad_accum == 0 or step == len(train_loader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.gradient_clip
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            batch_size = batch["x"].shape[0]
            for key in sums:
                sums[key] += float(output[key].item()) * batch_size
            sample_count += batch_size
            progress.set_postfix(loss=f"{float(output['loss']):.4f}")

        scheduler.step()
        train_stats = {
            key: value / max(1, sample_count) for key, value in sums.items()
        }
        val_stats = evaluate_pretrain(
            model, val_loader, device, seed=args.seed + 100_000
        )
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_stats,
            "val": val_stats,
            "seconds": time.time() - t0,
        }
        log.append(row)
        (output_dir / "pretrain_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )

        if val_stats["loss"] < best_value:
            best_value = val_stats["loss"]
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_value,
                log,
                args,
            )
            marker = "*"
        else:
            marker = " "

        save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_value,
            log,
            args,
        )
        print(
            f"[pretrain {epoch:03d}]{marker} "
            f"train={train_stats['loss']:.5f} "
            f"val={val_stats['loss']:.5f} "
            f"(future={val_stats['future_loss']:.5f}, "
            f"history={val_stats['history_loss']:.5f}, "
            f"lane={val_stats['lane_loss']:.5f}) "
            f"time={row['seconds']:.1f}s"
        )
    return best_path


def train_forecast(
    model: ForecastMAEForecast,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    args: argparse.Namespace,
    prefix: str,
) -> Tuple[Path, Dict[str, float]]:
    optimizer, scheduler = build_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.finetune_epochs,
        warmup_epochs=args.warmup_epochs,
    )
    model.to(device)
    start_epoch, best_value, log = 1, float("inf"), []
    last_path = output_dir / f"last_{prefix}.pt"
    best_path = output_dir / f"best_{prefix}.pt"

    if args.resume and last_path.exists():
        start_epoch, best_value, log = load_training_checkpoint(
            last_path, model, optimizer, scheduler, device
        )
        print(
            f"[resume {prefix}] epoch={start_epoch} "
            f"best_val_official_minFDE={best_value:.6f}"
        )

    for epoch in range(start_epoch, args.finetune_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums = {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0}
        sample_count = 0
        t0 = time.time()

        progress = tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader),
            desc=f"{prefix} {epoch:03d}/{args.finetune_epochs}",
        )
        for step, batch in progress:
            batch = move_batch(batch, device)
            output = model(batch)
            losses = forecasting_loss(output, batch)
            (losses["loss"] / args.grad_accum).backward()

            should_step = (
                step % args.grad_accum == 0 or step == len(train_loader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.gradient_clip
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            batch_size = batch["x"].shape[0]
            for key in sums:
                sums[key] += float(losses[key].item()) * batch_size
            sample_count += batch_size
            progress.set_postfix(loss=f"{float(losses['loss']):.4f}")

        scheduler.step()
        train_stats = {
            key: value / max(1, sample_count) for key, value in sums.items()
        }
        val_losses, val_metrics = evaluate_forecast(
            model, val_loader, device
        )
        monitor = val_metrics["official_minFDE_6"]
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_stats,
            "val_loss": val_losses,
            "val_metrics": val_metrics,
            "seconds": time.time() - t0,
        }
        log.append(row)
        (output_dir / f"{prefix}_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )

        if monitor < best_value:
            best_value = monitor
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_value,
                log,
                args,
            )
            marker = "*"
        else:
            marker = " "

        save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_value,
            log,
            args,
        )
        print(
            f"[{prefix} {epoch:03d}]{marker} "
            f"loss={train_stats['loss']:.5f} "
            f"val minADE6={val_metrics['minADE_6']:.4f} "
            f"official minFDE6={val_metrics['official_minFDE_6']:.4f} "
            f"pairedFDE@minADE={val_metrics['pairedFDE_at_minADE_6']:.4f} "
            f"P90={val_metrics['P90_minADE_6']:.4f} "
            f"P95={val_metrics['P95_minADE_6']:.4f} "
            f"top1ADE={val_metrics['top1_ADE']:.4f} "
            f"time={row['seconds']:.1f}s"
        )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    _, test_metrics = evaluate_forecast(model, test_loader, device)
    metrics_path = output_dir / f"metrics_test_{prefix}.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"[TEST {prefix}] {json.dumps(test_metrics, indent=2)}")
    print(f"[saved] {metrics_path}")
    return best_path, test_metrics


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    drop_last: bool,
) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": drop_last,
        "collate_fn": collate_workzone,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast-MAE adapter for final WorkZone .pt samples"
    )
    parser.add_argument("--data-roots", required=True)
    parser.add_argument(
        "--stage",
        choices=["pretrain", "finetune", "all", "scratch"],
        default="all",
    )
    parser.add_argument("--run-tag", default="final_forecast_mae_wz_01")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--history-steps", type=int, default=10)
    parser.add_argument("--future-steps", type=int, default=25)
    parser.add_argument("--max-agents", type=int, default=20)
    parser.add_argument("--max-lanes", type=int, default=74)
    parser.add_argument("--lane-points", type=int, default=20)
    parser.add_argument("--no-wz-map", action="store_true")
    parser.add_argument("--no-worker-map", action="store_true")

    # Official final paper/repository configuration.
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--encoder-depth", type=int, default=4)
    parser.add_argument("--decoder-depth", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--drop-path", type=float, default=0.2)
    parser.add_argument("--num-modes", type=int, default=6)
    parser.add_argument("--history-mask-ratio", type=float, default=0.4)
    parser.add_argument("--lane-mask-ratio", type=float, default=0.5)
    parser.add_argument("--pretrain-epochs", type=int, default=60)
    parser.add_argument("--finetune-epochs", type=int, default=60)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=5.0)

    # Paper batch size is 128 total. Default 32 x accumulation 4.
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2333)

    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)

    args = parser.parse_args()
    seed_all(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the official-sized run.")
    device = torch.device("cuda")

    roots = parse_roots(args.data_roots)
    repo_root = Path(__file__).resolve().parent
    output_dir = repo_root / "output" / "workzone_forecast_mae" / args.run_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

    common_dataset = dict(
        roots=roots,
        fps=args.fps,
        history_steps=args.history_steps,
        future_steps=args.future_steps,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        lane_points=args.lane_points,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
    )
    train_dataset = WorkZoneForecastMAEDataset(
        split="train", limit=args.limit_train, **common_dataset
    )
    val_dataset = WorkZoneForecastMAEDataset(
        split="val", limit=args.limit_val, **common_dataset
    )
    test_dataset = WorkZoneForecastMAEDataset(
        split="test", limit=args.limit_test, **common_dataset
    )

    train_loader = make_dataloader(
        train_dataset,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = make_dataloader(
        val_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    test_loader = make_dataloader(
        test_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    print(
        f"[data] train={len(train_dataset)} val={len(val_dataset)} "
        f"test={len(test_dataset)}"
    )
    print(
        f"[shape] history={args.history_steps} future={args.future_steps} "
        f"actors={1 + args.max_agents} "
        f"map_tokens={train_dataset.num_map_tokens} "
        f"lane_points={args.lane_points}"
    )
    print(
        f"[effective batch] {args.batch_size} x {args.grad_accum} "
        f"= {args.batch_size * args.grad_accum}"
    )
    print(f"[gpu] {torch.cuda.get_device_name(0)}")
    print(f"[output] {output_dir}")

    pretrain_kwargs = dict(
        history_steps=args.history_steps,
        future_steps=args.future_steps,
        lane_points=args.lane_points,
        embed_dim=args.dim,
        encoder_depth=args.encoder_depth,
        decoder_depth=args.decoder_depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        qkv_bias=False,
        drop_path=args.drop_path,
        history_mask_ratio=args.history_mask_ratio,
        lane_mask_ratio=args.lane_mask_ratio,
        loss_weight=(1.0, 1.0, 0.35),
    )
    forecast_kwargs = dict(
        history_steps=args.history_steps,
        future_steps=args.future_steps,
        embed_dim=args.dim,
        encoder_depth=args.encoder_depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        qkv_bias=False,
        drop_path=args.drop_path,
        num_modes=args.num_modes,
    )

    best_pretrain = output_dir / "best_pretrain.pt"
    if args.stage in {"pretrain", "all"}:
        pretrain_model = ForecastMAEPretrain(**pretrain_kwargs)
        best_pretrain = train_pretrain(
            pretrain_model,
            train_loader,
            val_loader,
            device,
            output_dir,
            args,
        )
        del pretrain_model
        torch.cuda.empty_cache()

    if args.stage in {"finetune", "all"}:
        if not best_pretrain.exists():
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {best_pretrain}. "
                "Run --stage pretrain first or use --stage all."
            )
        pretrain_model = ForecastMAEPretrain(**pretrain_kwargs)
        pretrained_checkpoint = torch.load(best_pretrain, map_location="cpu")
        pretrain_model.load_state_dict(pretrained_checkpoint["model"])
        forecast_model = ForecastMAEForecast(**forecast_kwargs)
        transfer_pretrained_encoder(pretrain_model, forecast_model)
        del pretrain_model
        train_forecast(
            forecast_model,
            train_loader,
            val_loader,
            test_loader,
            device,
            output_dir,
            args,
            prefix="finetune",
        )

    if args.stage == "scratch":
        scratch_model = ForecastMAEForecast(**forecast_kwargs)
        train_forecast(
            scratch_model,
            train_loader,
            val_loader,
            test_loader,
            device,
            output_dir,
            args,
            prefix="scratch",
        )


if __name__ == "__main__":
    main()