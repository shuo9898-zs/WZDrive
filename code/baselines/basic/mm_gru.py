from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data import (
    TrajDataset,
    collate,
    cv_baseline_m,
    fmt_metrics,
    metrics_topk,
)
from normalize import denormalize_xy, normalize_xy


EXPECTED_COUNTS = {
    "train": 22540,
    "val": 2119,
    "test": 2233,
}

EXPECTED_ROOT_NAMES = {
    "processed_final_lap1",
    "processed_final_lap2",
}

ARCHITECTURE_NAME = (
    "flat-WZ + shared typed-agent temporal encoder + typed pooling + "
    "static-anchor fusion + joint ego/control GRU + compact lane + "
    "scalar context gates + CV anchor + hybrid ADE/FDE WTA"
)


# -----------------------------------------------------------------------------
# Dataset and reproducibility
# -----------------------------------------------------------------------------


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def parse_roots(text: str) -> list[Path]:
    roots = [
        Path(value.strip().strip('"')).expanduser().resolve()
        for value in text.split(",")
        if value.strip()
    ]

    if len(roots) != 2:
        raise ValueError(
            "Expected exactly two --data-roots: processed_final_lap1 and "
            f"processed_final_lap2. Received {len(roots)}."
        )

    names = {root.name.lower() for root in roots}
    if names != EXPECTED_ROOT_NAMES:
        raise RuntimeError(
            "This script only accepts the final Lap 1 + Lap 2 roots. "
            f"Expected {sorted(EXPECTED_ROOT_NAMES)}, got {sorted(names)}."
        )

    return roots


def split_dir(root: Path, split: str, fps: int) -> Path:
    for candidate in (root / f"{fps}hz" / split, root / split):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate split {split!r} under {root}")


def build_dataset(roots: list[Path], split: str, fps: int) -> Dataset:
    return ConcatDataset(
        [TrajDataset(split_dir(root, split, fps)) for root in roots]
    )


def safe_torch_load(path: Path, map_location: Any) -> dict[str, Any]:
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location=map_location)


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


# -----------------------------------------------------------------------------
# Compact lane extraction and final collate
# -----------------------------------------------------------------------------


def compact_lane_feature(item: dict[str, Any]) -> torch.Tensor:
    """Return [normalized x, normalized y, sin heading, cos heading, valid]."""
    lane_feat = item["lane_feat"].float()
    point_mask = item["lane_point_mask"].bool()
    lane_mask = item["lane_mask"].bool()

    if lane_feat.ndim != 3 or lane_feat.shape[-1] < 2:
        raise ValueError(
            f"Expected lane_feat [L,P,F>=2], got {tuple(lane_feat.shape)}"
        )

    _, points, feature_dim = lane_feat.shape
    xy = lane_feat[..., :2]
    finite_xy = torch.isfinite(xy).all(dim=-1)
    valid = point_mask & lane_mask[:, None] & finite_xy

    if not bool(valid.any()):
        return torch.zeros(5, dtype=torch.float32)

    distance_sq = xy.square().sum(dim=-1).masked_fill(~valid, float("inf"))
    flat_index = int(distance_sq.reshape(-1).argmin().item())
    lane_index = flat_index // points
    point_index = flat_index % points
    current = xy[lane_index, point_index]

    direction = torch.tensor([1.0, 0.0], dtype=xy.dtype)

    # Prefer the precomputed local tangent in lane_feat when available.
    if feature_dim >= 4:
        tangent = lane_feat[lane_index, point_index, 2:4]
        if bool(torch.isfinite(tangent).all()) and float(tangent.norm()) > 1e-6:
            direction = tangent
        else:
            tangent = None
    else:
        tangent = None

    # Fallback to neighboring centerline points.
    if tangent is None:
        next_index = min(point_index + 1, points - 1)
        previous_index = max(point_index - 1, 0)

        if next_index != point_index and bool(valid[lane_index, next_index]):
            candidate = xy[lane_index, next_index] - current
            if bool(torch.isfinite(candidate).all()) and float(candidate.norm()) > 1e-6:
                direction = candidate
        elif previous_index != point_index and bool(valid[lane_index, previous_index]):
            candidate = current - xy[lane_index, previous_index]
            if bool(torch.isfinite(candidate).all()) and float(candidate.norm()) > 1e-6:
                direction = candidate

    heading = torch.atan2(direction[1], direction[0])
    normalized_xy = normalize_xy(current.view(1, 2)).squeeze(0)

    return torch.cat(
        [
            normalized_xy,
            torch.sin(heading).view(1),
            torch.cos(heading).view(1),
            torch.ones(1, dtype=torch.float32),
        ],
        dim=0,
    )


def final_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Keep project-normalized ego/future tensors, but restore every raw context
    tensor that this model normalizes internally.
    """
    batch = collate(items)

    # IMPORTANT: overwrite unconditionally. In particular, collate() may
    # already contain normalized wz_feat, which must not be normalized twice.
    for key in (
        "control_hist",
        "control_mask",
        "wz_feat",
        "agent_hist",
        "agent_mask",
        "wz_worker_feat",
    ):
        values = [item.get(key) for item in items]
        if not values or not all(torch.is_tensor(value) for value in values):
            raise KeyError(f"Missing required raw tensor field {key!r}")
        batch[key] = torch.stack(values, dim=0)

    batch["lane_compact"] = torch.stack(
        [compact_lane_feature(item) for item in items],
        dim=0,
    )
    return batch


def build_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=final_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
        drop_last=False,
    )


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------


class MMGRU(nn.Module):
    """K=6 MM-GRU with a shared typed-agent temporal encoder."""

    def __init__(
        self,
        ego_dim: int,
        control_dim: int = 3,
        hidden: int = 256,
        n_layers: int = 2,
        t_pred: int = 25,
        k: int = 6,
        dropout: float = 0.1,
        include_wz_map: bool = True,
        include_worker_map: bool = True,
        include_worker_tracks: bool = True,
        wz_hidden: int = 64,
        lane_hidden: int = 32,
        agent_hidden: int = 64,
        worker_hidden: int = 32,
        use_wz: Any = None,
    ) -> None:
        super().__init__()

        if k != 6:
            raise ValueError("This final benchmark script is fixed to K=6")

        if use_wz is not None:
            include_wz_map = bool(use_wz)
            include_worker_map = bool(use_wz)
            include_worker_tracks = bool(use_wz)

        self.ego_dim = int(ego_dim)
        self.control_dim = int(control_dim)
        self.hidden = int(hidden)
        self.t_pred = int(t_pred)
        self.k = int(k)
        self.include_wz_map = bool(include_wz_map)
        self.include_worker_map = bool(include_worker_map)
        self.include_worker_tracks = bool(include_worker_tracks)
        self.wz_hidden = int(wz_hidden)
        self.lane_hidden = int(lane_hidden)
        self.agent_hidden = int(agent_hidden)
        self.worker_hidden = int(worker_hidden)

        # Ego + control + control-validity.
        self.ego_gru = nn.GRU(
            input_size=self.ego_dim + self.control_dim + 1,
            hidden_size=self.hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # Five fixed semantic slots x [normalized x, normalized y, valid].
        self.wz_encoder = nn.Sequential(
            nn.Linear(15, self.wz_hidden),
            nn.LayerNorm(self.wz_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.wz_hidden, self.wz_hidden),
            nn.GELU(),
        )

        self.lane_encoder = nn.Sequential(
            nn.Linear(5, self.lane_hidden),
            nn.LayerNorm(self.lane_hidden),
            nn.GELU(),
            nn.Linear(self.lane_hidden, self.lane_hidden),
            nn.GELU(),
        )

        # Track input:
        #   normalized xy                 2
        #   scaled vx, vy                 2
        #   scaled speed                  1
        #   sin yaw, cos yaw              2
        #   scaled distance               1
        #   type one-hot: static/dyn/other 3
        # Total: 11.
        self.track_feature_dim = 11
        self.track_input_norm = nn.LayerNorm(self.track_feature_dim)
        self.track_gru_cell = nn.GRUCell(
            self.track_feature_dim,
            self.agent_hidden,
        )

        # Shared temporal encoding; separate small pooling heads preserve type
        # semantics without tripling recurrent parameters.
        self.vehicle_pool = self._make_track_pool(
            self.agent_hidden,
            self.agent_hidden,
            dropout,
        )
        self.dynamic_worker_pool = self._make_track_pool(
            self.agent_hidden,
            self.worker_hidden,
            dropout,
        )
        self.static_track_pool = self._make_track_pool(
            self.agent_hidden,
            self.worker_hidden,
            dropout,
        )

        self.worker_point_encoder = nn.Sequential(
            nn.Linear(3, self.worker_hidden),
            nn.LayerNorm(self.worker_hidden),
            nn.GELU(),
            nn.Linear(self.worker_hidden, self.worker_hidden),
            nn.GELU(),
        )
        self.worker_anchor_pool = nn.Sequential(
            nn.Linear(self.worker_hidden * 2, self.worker_hidden),
            nn.LayerNorm(self.worker_hidden),
            nn.GELU(),
        )
        self.static_worker_merge = nn.Sequential(
            nn.Linear(self.worker_hidden * 2, self.worker_hidden),
            nn.LayerNorm(self.worker_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.context_dims = (
            self.wz_hidden,
            self.lane_hidden,
            self.agent_hidden,
            self.worker_hidden,
            self.worker_hidden,
        )
        self.external_dim = sum(self.context_dims)

        # One scalar gate per context block is simpler and less prone to
        # overfitting than a full element-wise gate over the entire context.
        self.context_gate = nn.Sequential(
            nn.Linear(self.hidden, len(self.context_dims)),
            nn.Sigmoid(),
        )

        self.head = nn.Sequential(
            nn.Linear(self.hidden + self.external_dim, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden, self.k * self.t_pred * 2),
        )

    @staticmethod
    def _make_track_pool(
        input_hidden: int,
        output_hidden: int,
        dropout: float,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_hidden * 2, output_hidden),
            nn.LayerNorm(output_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def encode_wz(
        self,
        wz_feat: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if not self.include_wz_map:
            return reference.new_zeros(reference.shape[0], self.wz_hidden)

        if wz_feat.ndim != 3 or tuple(wz_feat.shape[1:]) != (5, 3):
            raise ValueError(f"Expected wz_feat [B,5,3], got {tuple(wz_feat.shape)}")

        finite = torch.isfinite(wz_feat[..., :2]).all(dim=-1, keepdim=True)
        valid = wz_feat[..., 2:3].float().clamp(0.0, 1.0) * finite.float()
        clean_xy = torch.nan_to_num(
            wz_feat[..., :2].float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        xy = normalize_xy(clean_xy) * valid
        flattened = torch.cat([xy, valid], dim=-1).flatten(start_dim=1)

        has_wz = valid.any(dim=1).squeeze(-1)
        context = self.wz_encoder(flattened)
        return context * has_wz.unsqueeze(-1).float()

    def prepare_tracks(
        self,
        agent_hist: torch.Tensor,
        agent_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if agent_hist.ndim != 4 or agent_hist.shape[-1] < 11:
            raise ValueError(
                f"Expected agent_hist [B,T,N,11], got {tuple(agent_hist.shape)}"
            )
        if agent_mask.shape != agent_hist.shape[:3]:
            raise ValueError(
                "agent_mask must match agent_hist [B,T,N], got "
                f"{tuple(agent_mask.shape)}"
            )

        clean = torch.nan_to_num(
            agent_hist.float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        finite_xy = torch.isfinite(agent_hist[..., :2]).all(dim=-1)
        base_valid = agent_mask.bool() & finite_xy & (clean[..., 10] > 0.5)

        static_flag = clean[..., 7] > 0.5
        dynamic_flag = clean[..., 8] > 0.5

        if self.include_worker_tracks:
            dynamic_step = base_valid & dynamic_flag
            static_step = (
                base_valid
                & static_flag
                & ~dynamic_step
            )
        else:
            # Worker actors are WorkZone-specific. Remove their complete
            # histories and type labels from the no-WZ condition.
            worker_step = static_flag | dynamic_flag
            base_valid = base_valid & ~worker_step

            dynamic_step = torch.zeros_like(base_valid)
            static_step = torch.zeros_like(base_valid)

        vehicle_step = (
            base_valid
            & ~dynamic_step
            & ~static_step
        )

        type_one_hot = torch.stack(
            [static_step, dynamic_step, vehicle_step],
            dim=-1,
        ).float()

        features = torch.cat(
            [
                normalize_xy(clean[..., :2]),
                clean[..., 2:4] / 20.0,
                clean[..., 5:6] / 20.0,
                torch.sin(clean[..., 4]).unsqueeze(-1),
                torch.cos(clean[..., 4]).unsqueeze(-1),
                clean[..., 6:7] / 100.0,
                type_one_hot,
            ],
            dim=-1,
        )
        features = features * base_valid.unsqueeze(-1).float()

        # Assign each track to one branch without duplication. Priority:
        # dynamic worker, then static worker, then vehicle/untyped traffic.
        dynamic_track = dynamic_step.any(dim=1)
        static_track = (~dynamic_track) & static_step.any(dim=1)
        vehicle_track = (~dynamic_track) & (~static_track) & base_valid.any(dim=1)

        return (
            features,
            base_valid,
            vehicle_track,
            dynamic_track,
            static_track,
        )

    def encode_tracks(
        self,
        features: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, steps, num_agents, feature_dim = features.shape

        tracks = features.permute(0, 2, 1, 3).contiguous().view(
            batch_size * num_agents,
            steps,
            feature_dim,
        )
        track_valid = valid.permute(0, 2, 1).contiguous().view(
            batch_size * num_agents,
            steps,
        )

        hidden = tracks.new_zeros(batch_size * num_agents, self.agent_hidden)
        for step in range(steps):
            candidate = self.track_gru_cell(
                self.track_input_norm(tracks[:, step]),
                hidden,
            )
            hidden = torch.where(
                track_valid[:, step].unsqueeze(-1),
                candidate,
                hidden,
            )

        exists = track_valid.any(dim=1)
        hidden = hidden * exists.unsqueeze(-1).float()
        return hidden.view(batch_size, num_agents, self.agent_hidden)

    @staticmethod
    def pool_group(
        hidden: torch.Tensor,
        group_mask: torch.Tensor,
        pool: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        count = group_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        mean_context = (
            hidden * group_mask.unsqueeze(-1).float()
        ).sum(dim=1) / count

        negative_infinity = torch.finfo(hidden.dtype).min
        max_context = hidden.masked_fill(
            ~group_mask.unsqueeze(-1),
            negative_infinity,
        ).max(dim=1).values

        has_group = group_mask.any(dim=1)
        max_context[~has_group] = 0.0
        context = pool(torch.cat([mean_context, max_context], dim=-1))
        context = context * has_group.unsqueeze(-1).float()
        return context, has_group

    def encode_static_anchors(
        self,
        worker_feat: torch.Tensor,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.include_worker_map:
            return (
                reference.new_zeros(reference.shape[0], self.worker_hidden),
                torch.zeros(
                    reference.shape[0],
                    dtype=torch.bool,
                    device=reference.device,
                ),
            )

        if worker_feat.ndim != 3 or tuple(worker_feat.shape[1:]) != (2, 3):
            raise ValueError(
                f"Expected wz_worker_feat [B,2,3], got {tuple(worker_feat.shape)}"
            )

        finite = torch.isfinite(worker_feat[..., :2]).all(dim=-1, keepdim=True)
        valid = worker_feat[..., 2:3].float().clamp(0.0, 1.0) * finite.float()
        clean_xy = torch.nan_to_num(
            worker_feat[..., :2].float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        xy = normalize_xy(clean_xy) * valid
        encoded = self.worker_point_encoder(torch.cat([xy, valid], dim=-1))

        point_exists = valid.squeeze(-1) > 0.5
        count = point_exists.sum(dim=1, keepdim=True).clamp_min(1).float()
        mean_context = (
            encoded * point_exists.unsqueeze(-1).float()
        ).sum(dim=1) / count

        negative_infinity = torch.finfo(encoded.dtype).min
        max_context = encoded.masked_fill(
            ~point_exists.unsqueeze(-1),
            negative_infinity,
        ).max(dim=1).values

        has_anchor = point_exists.any(dim=1)
        max_context[~has_anchor] = 0.0
        context = self.worker_anchor_pool(
            torch.cat([mean_context, max_context], dim=-1)
        )
        context = context * has_anchor.unsqueeze(-1).float()
        return context, has_anchor

    def forward(
        self,
        ego_hist: torch.Tensor,
        control_hist: torch.Tensor,
        control_mask: torch.Tensor,
        wz_feat: torch.Tensor,
        lane_compact: torch.Tensor,
        agent_hist: torch.Tensor,
        agent_mask: torch.Tensor,
        wz_worker_feat: torch.Tensor,
    ) -> torch.Tensor:
        if ego_hist.ndim != 3 or ego_hist.shape[-1] != self.ego_dim:
            raise ValueError(
                f"Expected ego_hist [B,T,{self.ego_dim}], got {tuple(ego_hist.shape)}"
            )
        if control_hist.ndim != 3 or control_hist.shape[-1] != self.control_dim:
            raise ValueError(
                "Expected control_hist [B,T,"
                f"{self.control_dim}], got {tuple(control_hist.shape)}"
            )
        if control_mask.shape != ego_hist.shape[:2]:
            raise ValueError(
                f"Expected control_mask [B,T], got {tuple(control_mask.shape)}"
            )
        if lane_compact.ndim != 2 or lane_compact.shape[-1] != 5:
            raise ValueError(
                f"Expected lane_compact [B,5], got {tuple(lane_compact.shape)}"
            )

        control_valid = control_mask.bool().unsqueeze(-1)
        clean_control = torch.nan_to_num(
            control_hist.float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        masked_control = torch.where(
            control_valid,
            clean_control,
            torch.zeros_like(clean_control),
        )

        joint_input = torch.cat(
            [ego_hist, masked_control, control_valid.float()],
            dim=-1,
        )
        _, hidden_state = self.ego_gru(joint_input)
        ego_context = hidden_state[-1]

        wz_context = self.encode_wz(wz_feat, ego_context)

        lane_valid = lane_compact[:, 4:5].float().clamp(0.0, 1.0)
        lane_context = self.lane_encoder(lane_compact.float()) * lane_valid

        (
            track_features,
            track_valid,
            vehicle_track,
            dynamic_track,
            static_track,
        ) = self.prepare_tracks(agent_hist, agent_mask)
        track_hidden = self.encode_tracks(track_features, track_valid)

        vehicle_context, _ = self.pool_group(
            track_hidden,
            vehicle_track,
            self.vehicle_pool,
        )
        dynamic_context, _ = self.pool_group(
            track_hidden,
            dynamic_track,
            self.dynamic_worker_pool,
        )
        static_track_context, has_static_track = self.pool_group(
            track_hidden,
            static_track,
            self.static_track_pool,
        )

        static_anchor_context, has_static_anchor = self.encode_static_anchors(
            wz_worker_feat,
            ego_context,
        )
        static_context = self.static_worker_merge(
            torch.cat([static_track_context, static_anchor_context], dim=-1)
        )
        has_static = has_static_track | has_static_anchor
        static_context = static_context * has_static.unsqueeze(-1).float()

        contexts = [
            wz_context,
            lane_context,
            vehicle_context,
            dynamic_context,
            static_context,
        ]
        gates = self.context_gate(ego_context)
        gated_contexts = [
            context * gates[:, index : index + 1]
            for index, context in enumerate(contexts)
        ]
        external_context = torch.cat(gated_contexts, dim=-1)

        output = self.head(torch.cat([ego_context, external_context], dim=-1))
        return output.view(-1, self.k, self.t_pred, 2)


# -----------------------------------------------------------------------------
# Hybrid ADE/FDE relaxed WTA
# -----------------------------------------------------------------------------


def hybrid_wta_loss(
    pred_n: torch.Tensor,
    gt_n: torch.Tensor,
    fde_weight: float = 0.5,
    endpoint_loss_weight: float = 0.25,
    relaxed_eps: float = 0.02,
) -> torch.Tensor:
    """
    Winner selection:

        winner = argmin_k (ADE_k + fde_weight * FDE_k)

    Regression:

        trajectory SmoothL1
        + endpoint_loss_weight * final-step SmoothL1
        + relaxed_eps * mean loss over all modes
    """
    expanded_gt = gt_n[:, None].expand_as(pred_n)
    distance = torch.linalg.vector_norm(pred_n - expanded_gt, dim=-1)
    ade = distance.mean(dim=-1)
    fde = distance[:, :, -1]
    winner = (ade + fde_weight * fde).argmin(dim=1)

    smooth_xy = F.smooth_l1_loss(
        pred_n,
        expanded_gt,
        reduction="none",
    ).mean(dim=-1)
    trajectory_loss = smooth_xy.mean(dim=-1)
    endpoint_loss = smooth_xy[:, :, -1]
    mode_loss = trajectory_loss + endpoint_loss_weight * endpoint_loss

    winner_loss = mode_loss.gather(1, winner[:, None]).squeeze(1)
    relaxed_loss = mode_loss.mean(dim=1)
    return (winner_loss + relaxed_eps * relaxed_loss).mean()


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------


def batch_inputs(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return (
        batch["ego_hist"].to(device, non_blocking=True).float(),
        batch["control_hist"].to(device, non_blocking=True).float(),
        batch["control_mask"].to(device, non_blocking=True).bool(),
        batch["wz_feat"].to(device, non_blocking=True).float(),
        batch["lane_compact"].to(device, non_blocking=True).float(),
        batch["agent_hist"].to(device, non_blocking=True).float(),
        batch["agent_mask"].to(device, non_blocking=True).bool(),
        batch["wz_worker_feat"].to(device, non_blocking=True).float(),
    )


def train_one_epoch(
    model: MMGRU,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    t_pred: int,
    fps: int,
    fde_weight: float,
    endpoint_loss_weight: float,
    relaxed_eps: float,
    grad_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    sample_count = 0

    for batch in loader:
        inputs = batch_inputs(batch, device)
        gt_n = batch["future_xy"].to(device, non_blocking=True).float()

        cv_m = cv_baseline_m(
            batch["ego_hist_m"].to(device, non_blocking=True).float(),
            t_pred,
            fps,
        )
        cv_n = normalize_xy(cv_m)

        optimizer.zero_grad(set_to_none=True)
        residual = model(*inputs)
        pred_n = cv_n[:, None] + residual

        loss = hybrid_wta_loss(
            pred_n,
            gt_n,
            fde_weight=fde_weight,
            endpoint_loss_weight=endpoint_loss_weight,
            relaxed_eps=relaxed_eps,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = gt_n.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size

    return total_loss / max(sample_count, 1)


@torch.no_grad()
def hybrid_metric(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    fde_weight: float,
) -> float:
    """
    Mean per-sample hybrid oracle metric:

        mean_i min_k(ADE_i,k + fde_weight * FDE_i,k)

    ADE and FDE therefore always come from the same predicted mode.
    """
    distance = torch.linalg.vector_norm(
        predictions - targets[:, None],
        dim=-1,
    )

    ade = distance.mean(dim=-1)
    fde = distance[:, :, -1]

    per_sample = (
        ade + fde_weight * fde
    ).min(dim=1).values

    return float(per_sample.mean())


@torch.no_grad()
def evaluate(
    model: MMGRU,
    loader: DataLoader,
    device: torch.device,
    t_pred: int,
    fps: int,
    fde_weight: float,
) -> dict[str, Any]:
    model.eval()
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    for batch in loader:
        inputs = batch_inputs(batch, device)

        cv_m = cv_baseline_m(
            batch["ego_hist_m"].to(
                device,
                non_blocking=True,
            ).float(),
            t_pred,
            fps,
        )

        residual = model(*inputs)
        pred_m = (
            cv_m[:, None]
            + denormalize_xy(residual)
        )

        predictions.append(
            pred_m.float().cpu()
        )
        targets.append(
            batch["future_xy_m"].float().cpu()
        )

    prediction = torch.cat(
        predictions,
        dim=0,
    )
    target = torch.cat(
        targets,
        dim=0,
    )

    metrics = metrics_topk(
        prediction,
        target,
        fps,
    )

    metrics["hybrid_ADE_FDE_6"] = hybrid_metric(
        prediction,
        target,
        fde_weight,
    )

    return metrics


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--fps", type=int, choices=(5,), default=5)
    parser.add_argument("--k", type=int, choices=(6,), default=6)
    parser.add_argument("--pred-sec", type=int, choices=(5,), default=5)
    parser.add_argument("--data-roots", required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs") / "mm_gru_final_fair_lap1_lap2",
    )

    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--wz-hidden", type=int, default=64)
    parser.add_argument("--lane-hidden", type=int, default=32)
    parser.add_argument("--agent-hidden", type=int, default=64)
    parser.add_argument("--worker-hidden", type=int, default=32)

    parser.add_argument(
        "--fde-weight",
        type=float,
        default=0.5,
        help="FDE weight in winner selection and validation checkpoint score.",
    )
    parser.add_argument(
        "--endpoint-loss-weight",
        type=float,
        default=0.25,
        help="Additional SmoothL1 weight on the final prediction step.",
    )
    parser.add_argument("--relaxed-eps", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=5.0)

    # Anti-overfitting controls. Both WZ and no-WZ use exactly the same rules.
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr-patience", type=int, default=4)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument(
        "--audit-samples",
        type=int,
        default=2048,
        help="Number of training samples used for the agent-type audit; 0 disables it.",
    )

    parser.add_argument("--no-wz-map", action="store_true")
    parser.add_argument("--no-worker-map", action="store_true")
    parser.add_argument(
        "--no-worker-tracks",
        action="store_true",
        help=(
            "Remove static/dynamic worker histories and their type labels. "
            "The worker modules remain instantiated so parameter count is "
            "unchanged."
        ),
    )
    parser.add_argument("--no-wz", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing context run directory before training.",
    )

    args = parser.parse_args()

    if args.no_wz:
        args.no_wz_map = True
        args.no_worker_map = True
        args.no_worker_tracks = True

    if args.fde_weight < 0.0:
        raise ValueError("fde_weight must be non-negative")
    if args.endpoint_loss_weight < 0.0:
        raise ValueError("endpoint_loss_weight must be non-negative")
    if args.relaxed_eps < 0.0:
        raise ValueError("relaxed_eps must be non-negative")

    seed_all(args.seed)
    roots = parse_roots(args.data_roots)

    train_dataset = build_dataset(roots, "train", args.fps)
    val_dataset = build_dataset(roots, "val", args.fps)
    test_dataset = build_dataset(roots, "test", args.fps)

    actual_counts = {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "test": len(test_dataset),
    }
    if actual_counts != EXPECTED_COUNTS:
        raise RuntimeError(
            "Final Lap 1 + Lap 2 count check failed. "
            f"Expected {EXPECTED_COUNTS}, got {actual_counts}."
        )

    print("[data roots]")
    for root in roots:
        print(f"  - {root}")
    print(
        f"[data] train={len(train_dataset)} val={len(val_dataset)} "
        f"test={len(test_dataset)}"
    )

    raw_sample = train_dataset[0]
    print(
        "[raw schema] "
        f"ego_hist={tuple(raw_sample['ego_hist'].shape)} "
        f"control_hist={tuple(raw_sample['control_hist'].shape)} "
        f"control_mask={tuple(raw_sample['control_mask'].shape)} "
        f"wz_feat={tuple(raw_sample['wz_feat'].shape)} "
        f"lane_feat={tuple(raw_sample['lane_feat'].shape)}"
    )

    # Audit the exact sample without consuming the shuffled training generator.
    audit_batch = final_collate([raw_sample])
    if not torch.allclose(
        audit_batch["wz_feat"][0].float(),
        raw_sample["wz_feat"].float(),
        atol=0.0,
        rtol=0.0,
    ):
        raise RuntimeError(
            "WZ normalization audit failed: final_collate did not restore raw "
            "wz_feat and the model would normalize it twice."
        )
    print(
        "[WZ audit] raw wz_feat restored exactly; "
        f"max_abs_xy={float(raw_sample['wz_feat'][..., :2].abs().max()):.3f}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    print(
        f"[device] {device}"
        + (
            f" {torch.cuda.get_device_name(0)}"
            if device.type == "cuda"
            else ""
        )
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = build_loader(
        train_dataset,
        args.batch_size,
        True,
        args.num_workers,
        pin_memory,
        generator,
    )
    val_loader = build_loader(
        val_dataset,
        args.batch_size,
        False,
        args.num_workers,
        pin_memory,
    )
    test_loader = build_loader(
        test_dataset,
        args.batch_size,
        False,
        args.num_workers,
        pin_memory,
    )

    ego_dim = int(audit_batch["ego_hist"].shape[-1])
    control_dim = int(audit_batch["control_hist"].shape[-1])

    if audit_batch["agent_hist"].ndim != 4 or audit_batch["agent_hist"].shape[-1] != 11:
        raise RuntimeError(
            "Expected raw agent_hist [B,10,20,11], got "
            f"{tuple(audit_batch['agent_hist'].shape)}"
        )
    if audit_batch["agent_mask"].shape != audit_batch["agent_hist"].shape[:3]:
        raise RuntimeError("agent_mask does not match agent_hist [B,T,N]")
    if tuple(audit_batch["wz_worker_feat"].shape[1:]) != (2, 3):
        raise RuntimeError(
            "Expected wz_worker_feat [B,2,3], got "
            f"{tuple(audit_batch['wz_worker_feat'].shape)}"
        )
    if control_dim != 3:
        raise RuntimeError(f"Expected three control channels, got {control_dim}")

    # A bounded audit makes sparse or unused type branches visible without
    # adding a full extra pass over all 22,540 training files.
    type_counts = {
        "samples_scanned": 0,
        "vehicle_states": 0,
        "dynamic_worker_states": 0,
        "static_worker_states": 0,
        "multi_type_overlap": 0,
    }
    audit_limit = max(0, min(args.audit_samples, len(train_dataset)))
    for sample_index in range(audit_limit):
        sample = train_dataset[sample_index]
        agent = sample["agent_hist"]
        mask = sample["agent_mask"].bool() & (agent[..., 10] > 0.5)
        flags = agent[..., 7:10] > 0.5
        type_counts["samples_scanned"] += 1
        type_counts["static_worker_states"] += int((mask & flags[..., 0]).sum())
        type_counts["dynamic_worker_states"] += int((mask & flags[..., 1]).sum())
        type_counts["vehicle_states"] += int((mask & flags[..., 2]).sum())
        type_counts["multi_type_overlap"] += int(
            (mask & (flags.sum(dim=-1) > 1)).sum()
        )
    print(f"[train agent-state audit] {type_counts}")

    t_pred = args.pred_sec * args.fps
    if (
        args.no_wz_map
        and args.no_worker_map
        and args.no_worker_tracks
    ):
        context_tag = "no_wz"
    elif args.no_wz_map and args.no_worker_map:
        context_tag = "no_wz_maps_only"
    elif args.no_wz_map:
        context_tag = "no_wz_map"
    elif args.no_worker_map:
        context_tag = "no_worker_map"
    elif args.no_worker_tracks:
        context_tag = "no_worker_tracks"
    else:
        context_tag = "wz"

    run_dir = args.output_root.resolve() / context_tag

    if args.eval_only:
        checkpoint_path = (
            args.ckpt.resolve() if args.ckpt is not None else run_dir / "best.pt"
        )
        checkpoint = safe_torch_load(checkpoint_path, device)
        model = MMGRU(**checkpoint["model_kwargs"]).to(device)
        model.load_state_dict(checkpoint["model"])
        eval_fde_weight = float(
            checkpoint.get(
                "args",
                {},
            ).get(
                "fde_weight",
                args.fde_weight,
            )
        )

        metrics = evaluate(
            model,
            test_loader,
            device,
            checkpoint["model_kwargs"]["t_pred"],
            args.fps,
            fde_weight=eval_fde_weight,
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics_test.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )
        print(f"[MM-GRU K={model.k}/test] {fmt_metrics(metrics)}")
        return

    if run_dir.exists():
        if not args.overwrite:
            raise RuntimeError(
                f"Run directory already exists: {run_dir}. "
                "Use --overwrite or choose a new --output-root."
            )
        import shutil

        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    model_kwargs = {
        "ego_dim": ego_dim,
        "control_dim": control_dim,
        "hidden": args.hidden,
        "n_layers": args.layers,
        "t_pred": t_pred,
        "k": 6,
        "dropout": args.dropout,
        "include_wz_map": not args.no_wz_map,
        "include_worker_map": not args.no_worker_map,
        "include_worker_tracks": not args.no_worker_tracks,
        "wz_hidden": args.wz_hidden,
        "lane_hidden": args.lane_hidden,
        "agent_hidden": args.agent_hidden,
        "worker_hidden": args.worker_hidden,
    }
    model = MMGRU(**model_kwargs).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_lr,
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        "[MM-GRU final fair] "
        f"context={context_tag} fps={args.fps} K=6 hidden={args.hidden} "
        f"layers={args.layers} t_pred={t_pred} "
        f"params={parameter_count / 1e3:.1f}k"
    )
    print(
        "[context] "
        f"wz_map={not args.no_wz_map} "
        f"worker_map={not args.no_worker_map} "
        "vehicle_tracks=True "
        f"dynamic_worker_tracks={not args.no_worker_tracks} "
        f"static_worker_tracks={not args.no_worker_tracks}"
    )
    print(f"[architecture] {ARCHITECTURE_NAME}")
    print(
        "[objective] winner=min(ADE + "
        f"{args.fde_weight:g}*FDE), endpoint_weight="
        f"{args.endpoint_loss_weight:g}, relaxed_eps={args.relaxed_eps:g}"
    )
    print(
        "[checkpoint monitor] mean per-sample "
        f"min_k(ADE_k + {args.fde_weight:g} * FDE_k)"
    )

    config_payload = {
        "args": {key: jsonable(value) for key, value in vars(args).items()},
        "model_kwargs": model_kwargs,
        "dataset_roots": [str(root) for root in roots],
        "dataset_counts": actual_counts,
        "architecture": ARCHITECTURE_NAME,
        "type_counts_train_audit": type_counts,
        "fairness": {
            "same_parameterized_architecture_wz_no_wz": True,
            "no_wz_removes": [
                "wz_feat",
                "wz_worker_feat",
                "static_worker_tracks",
                "dynamic_worker_tracks",
                "worker_type_labels",
            ],
            "no_wz_retains": [
                "ego",
                "control",
                "lane",
                "vehicle_and_untyped_tracks",
            ],
            "worker_modules_remain_instantiated": True,
            "k": 6,
        },
    }
    (run_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )

    best_score = float("inf")
    best_metrics: dict[str, Any] | None = None
    bad_epochs = 0
    training_log: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            t_pred=t_pred,
            fps=args.fps,
            fde_weight=args.fde_weight,
            endpoint_loss_weight=args.endpoint_loss_weight,
            relaxed_eps=args.relaxed_eps,
            grad_clip=args.grad_clip,
        )

        metrics = evaluate(
            model,
            val_loader,
            device,
            t_pred,
            args.fps,
            fde_weight=args.fde_weight,
        )

        score = float(
            metrics["hybrid_ADE_FDE_6"]
        )
        scheduler.step(score)
        lr = optimizer.param_groups[0]["lr"]

        improved = score < best_score
        marker = "*" if improved else " "
        print(
            f"[ep{epoch:03d}]{marker} loss={train_loss:.5f} "
            f"lr={lr:.2e} score={score:.4f} val {fmt_metrics(metrics)}"
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": lr,
            "validation_score": score,
            **metrics,
        }
        training_log.append(row)
        (run_dir / "train_log.json").write_text(
            json.dumps(training_log, indent=2),
            encoding="utf-8",
        )

        if improved:
            best_score = score
            best_metrics = dict(metrics)
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "args": {
                        key: jsonable(value)
                        for key, value in vars(args).items()
                    },
                    "dataset_roots": [str(root) for root in roots],
                    "dataset_counts": actual_counts,
                    "metrics": best_metrics,
                    "validation_score": best_score,
                    "epoch": epoch,
                    "architecture": ARCHITECTURE_NAME,
                },
                run_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(
                    f"[early stop] epoch={epoch} best_score={best_score:.4f}"
                )
                break

    elapsed_hours = (time.time() - start_time) / 3600.0
    if best_metrics is None:
        raise RuntimeError("Training did not create a best checkpoint")

    (run_dir / "metrics_val.json").write_text(
        json.dumps(best_metrics, indent=2),
        encoding="utf-8",
    )
    print(
        f"[training complete] hours={elapsed_hours:.3f} "
        f"best_score={best_score:.4f}"
    )

    checkpoint = safe_torch_load(run_dir / "best.pt", device)
    best_model = MMGRU(**checkpoint["model_kwargs"]).to(device)
    best_model.load_state_dict(checkpoint["model"])

    test_metrics = evaluate(
        best_model,
        test_loader,
        device,
        t_pred,
        args.fps,
        fde_weight=args.fde_weight,
    )
    (run_dir / "metrics_test.json").write_text(
        json.dumps(test_metrics, indent=2),
        encoding="utf-8",
    )

    print(f"[MM-GRU K=6/test] {fmt_metrics(test_metrics)}")
    print(f"done -> {run_dir}")


if __name__ == "__main__":
    main()