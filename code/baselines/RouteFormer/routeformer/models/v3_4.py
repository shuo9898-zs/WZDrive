"""Lightweight structured-motion inputs for RouteFormer V3 and V4.

The original five physical motion channels and the complete V1 visual/gaze
branch remain unchanged.  Control, agents, lanes, and work-zone context are
independently pooled into five learned channels each, concatenated beside the
original motion, and fused with visual features by the original Informer.
"""

from __future__ import annotations

from typing import Literal, Optional, Type

import lightning as L
import torch
from torch import nn

from .gps_backbone import Informer
from .routeformer import Routeformer
from .video_backbone import VideoBackboneModule


def _require(batch: dict, key: str) -> torch.Tensor:
    if key not in batch:
        raise KeyError(f"RouteFormer V3/V4 requires batch[{key!r}]")
    return batch[key]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


def _masked_max(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    has_valid = mask.any(dim=dim)
    maximum = values.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=dim)
    return torch.where(has_valid.unsqueeze(-1), maximum, torch.zeros_like(maximum))


class _SetPoolEncoder(nn.Module):
    """Point MLP followed by masked mean/max pooling."""

    def __init__(self, input_dim: int, hidden_dim: int = 16, output_dim: int = 5):
        super().__init__()
        self.point = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output = nn.Linear(hidden_dim * 2, output_dim, bias=False)

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        dim: int,
    ) -> torch.Tensor:
        valid = mask.bool() & torch.isfinite(values).all(dim=-1)
        encoded = self.point(torch.nan_to_num(values.float()))
        pooled = torch.cat(
            (_masked_mean(encoded, valid, dim), _masked_max(encoded, valid, dim)),
            dim=-1,
        )
        return self.output(pooled)


class StructuredMotionEncoder(nn.Module):
    """Return four parallel learned streams, each with five channels."""

    def __init__(
        self,
        variant: Literal["v3", "v4"],
        stream_dim: int = 5,
        hidden_dim: int = 16,
        moving_worker_threshold: float = 0.2,
    ):
        super().__init__()
        if variant not in {"v3", "v4"}:
            raise ValueError(f"StructuredMotionEncoder requires v3/v4, got {variant}")
        self.variant = variant
        self.stream_dim = stream_dim
        self.output_dim = 4 * stream_dim
        self.moving_worker_threshold = moving_worker_threshold

        self.control = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, stream_dim, bias=False),
        )
        self.agents = _SetPoolEncoder(11, hidden_dim, stream_dim)
        self.lane_points = _SetPoolEncoder(8, hidden_dim, stream_dim)
        self.lanes = _SetPoolEncoder(stream_dim, hidden_dim, stream_dim)
        # x, y plus one-hot token type: boundary, warning sign, worker anchor.
        self.workzone = _SetPoolEncoder(5, hidden_dim, stream_dim)

    def _repair_worker_types(
        self,
        agents: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Recover static/dynamic worker flags from historical vx/vy."""
        agents = agents.clone()
        is_worker = (agents[..., 7] > 0.5) | (agents[..., 8] > 0.5)
        speed = torch.linalg.vector_norm(agents[..., 2:4], dim=-1)
        moving = (
            (speed > self.moving_worker_threshold) & valid & is_worker
        ).any(dim=1)
        worker_track = is_worker.any(dim=1)
        agents[..., 7] = (
            worker_track[:, None, :] & ~moving[:, None, :]
        ).to(agents.dtype)
        agents[..., 8] = (
            worker_track[:, None, :] & moving[:, None, :]
        ).to(agents.dtype)
        return agents

    def _encode_agents(self, batch: dict) -> torch.Tensor:
        values = _require(batch, "agent_hist")
        valid = _require(batch, "agent_mask").bool()
        valid &= torch.isfinite(values).all(dim=-1)
        values = self._repair_worker_types(torch.nan_to_num(values.float()), valid)
        # Pool only the agent axis; retain the original ten time steps.
        return self.agents(values, valid, dim=2)

    def _encode_lanes(self, batch: dict, time_steps: int) -> torch.Tensor:
        values = _require(batch, "lane_feat")
        point_mask = _require(batch, "lane_point_mask").bool()
        lane_mask = _require(batch, "lane_mask").bool() & point_mask.any(dim=-1)
        per_lane = self.lane_points(values, point_mask, dim=2)
        pooled = self.lanes(per_lane, lane_mask, dim=1)
        return pooled[:, None, :].expand(-1, time_steps, -1)

    def _encode_workzone(self, batch: dict, time_steps: int) -> torch.Tensor:
        wz = _require(batch, "wz_feat")
        workers = _require(batch, "wz_worker_feat")
        wz_mask = _require(batch, "wz_mask").bool()
        worker_mask = _require(batch, "wz_worker_mask").bool()
        batch_size, num_wz = wz.shape[:2]
        num_workers = workers.shape[1]

        xy = torch.cat((wz[..., :2], workers[..., :2]), dim=1).float()
        valid = torch.cat((wz_mask, worker_mask), dim=1)
        type_features = torch.zeros(
            batch_size,
            num_wz + num_workers,
            3,
            dtype=xy.dtype,
            device=xy.device,
        )
        type_features[:, :num_wz, 0] = 1.0
        if num_wz >= 5:
            type_features[:, 4, 0] = 0.0
            type_features[:, 4, 1] = 1.0
        type_features[:, num_wz:, 2] = 1.0
        tokens = torch.cat((xy, type_features), dim=-1)
        pooled = self.workzone(tokens, valid, dim=1)
        return pooled[:, None, :].expand(-1, time_steps, -1)

    def forward(self, batch: dict, motion_features: torch.Tensor) -> torch.Tensor:
        time_steps = motion_features.shape[1]
        control_values = _require(batch, "control_hist")
        control_mask = _require(batch, "control_mask").bool()
        control_mask &= torch.isfinite(control_values).all(dim=-1)
        control = self.control(torch.nan_to_num(control_values.float()))
        control = control * control_mask[..., None].to(control.dtype)
        agents = self._encode_agents(batch)
        lanes = self._encode_lanes(batch, time_steps)

        if self.variant == "v4":
            workzone = self._encode_workzone(batch, time_steps)
        else:
            # V3 has no explicit WZ map/anchor input. Observed worker histories
            # remain part of agent_hist in both V3 and V4.
            workzone = torch.zeros_like(control)

        return torch.cat((control, agents, lanes, workzone), dim=-1).to(
            motion_features.dtype
        )


class RouteformerV34(Routeformer):
    """V1 RouteFormer visuals plus four lightweight five-channel streams."""

    def __init__(
        self,
        configs,
        variant: Literal["v3", "v4"],
        gps_backbone: Optional[Type[L.LightningModule]] = Informer,
        video_backbone: Optional[Type[VideoBackboneModule]] = None,
        stream_dim: int = 5,
    ):
        config = configs.copy()
        original_motion_dim = 5
        structured_dim = 4 * stream_dim
        visual_dim = config.encoder_hidden_size if config.with_video else 0
        config.gps_backbone_config._enc_in = (
            original_motion_dim + structured_dim + visual_dim
        )
        super().__init__(
            config,
            gps_backbone=gps_backbone,
            video_backbone=video_backbone,
        )
        self.variant = variant
        self.structured_motion_encoder = StructuredMotionEncoder(
            variant=variant,
            stream_dim=stream_dim,
        )

    def encode_structured_features(
        self,
        batch: dict,
        motion_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.structured_motion_encoder(batch, motion_features)


__all__ = ["RouteformerV34", "StructuredMotionEncoder"]
