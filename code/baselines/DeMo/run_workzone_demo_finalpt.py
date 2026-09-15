from __future__ import annotations

"""
WorkZone adapter for the official DeMo (NeurIPS 2024) implementation.

The released DeMo architecture, focal-agent losses, optimizer, scheduler,
validation metrics, and Lightning training structure are retained. The dataset
adapter, 25-step 5 Hz prediction horizon, state-query timestamps, semantic
WorkZone map tokens, and unavailable surrounding-agent future loss are adapted.
Final evaluation uses equivalent per-sample WorkZone metrics.
"""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.model.layers.time_decoder import TimeDecoder
from src.model.model_forecast import (
    ModelForecast,
    RMSNorm,
    layer_norm_fn,
    rms_norm_fn,
)
from src.model.trainer_forecast import Trainer as OfficialDeMoTrainer


LANE_TYPE_ROAD = 0
LANE_TYPE_WORKZONE = 1
LANE_TYPE_WORKER = 2
SEMANTIC_SLOTS = 4


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pt(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_roots(value: str) -> list[Path]:
    roots = [Path(x.strip().strip('"')) for x in value.split(",") if x.strip()]
    if not roots:
        raise ValueError("--data-roots did not contain a usable path")
    return roots


def collect_paths(roots: list[Path], split: str, fps: int) -> list[Path]:
    paths: list[Path] = []
    for root in roots:
        candidates = (root / f"{fps}hz" / split, root / split)
        folder = next((p for p in candidates if p.is_dir()), None)
        if folder is None:
            raise FileNotFoundError(f"Could not find {split!r} under {root}")
        paths.extend(sorted(folder.glob("*.pt")))
    if not paths:
        raise RuntimeError(f"No .pt files found for split={split}")
    return paths


def dataset_root_name(path: Path, fps: int) -> str:
    """Return the dataset-root name for either supported folder layout."""
    split_parent = path.parent.parent

    if split_parent.name == f"{fps}hz":
        return split_parent.parent.name

    return split_parent.name


def scenario_id_for_path(path: Path, fps: int) -> str:
    return (
        f"{dataset_root_name(path, fps)}__"
        f"{path.parent.name}__"
        f"{path.stem}"
    )


def resample_polyline(xy: torch.Tensor, count: int = 20) -> torch.Tensor:
    xy = xy.float()
    xy = xy[torch.isfinite(xy).all(dim=-1)]
    if len(xy) == 0:
        return torch.zeros(count, 2, dtype=torch.float32)
    if len(xy) == 1:
        return xy.repeat(count, 1)

    delta = xy[1:] - xy[:-1]
    keep = torch.cat(
        [torch.ones(1, dtype=torch.bool), torch.linalg.vector_norm(delta, dim=-1) > 1e-6]
    )
    xy = xy[keep]
    if len(xy) == 1:
        return xy.repeat(count, 1)

    segment = torch.linalg.vector_norm(xy[1:] - xy[:-1], dim=-1)
    arc = torch.cat([torch.zeros(1), torch.cumsum(segment, dim=0)])
    total = float(arc[-1])
    if total <= 1e-6:
        return xy[:1].repeat(count, 1)

    target = torch.linspace(0.0, total, count)
    hi = torch.searchsorted(arc, target, right=False).clamp(1, len(arc) - 1)
    lo = hi - 1
    alpha = ((target - arc[lo]) / (arc[hi] - arc[lo]).clamp_min(1e-6)).unsqueeze(-1)
    return xy[lo] + alpha * (xy[hi] - xy[lo])


def point_anchor(xy: torch.Tensor) -> torch.Tensor:
    """Represent a point semantic without inventing local polyline geometry.

    DeMo still requires an angle for every map token, so a repeated-point token
    uses the explicit zero-heading convention in ``lane_angles``.
    """
    xy = xy.float().reshape(1, 2)
    return xy.repeat(2, 1)


class WorkZoneDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        *,
        fps: int = 5,
        history_steps: int = 10,
        future_steps: int = 25,
        max_agents: int = 20,
        max_lanes: int = 74,
        max_source_points: int = 234,
        lane_points: int = 20,
        radius: float = 150.0,
        include_wz: bool = True,
        include_workers: bool = True,
        strict_coordinates: bool = True,
        ego_anchor_tolerance: float = 0.05,
        ego_heading_tolerance: float = 0.05,
    ) -> None:
        self.paths = list(paths)
        self.fps = int(fps)
        self.history_steps = int(history_steps)
        self.future_steps = int(future_steps)
        self.max_agents = int(max_agents)
        self.max_lanes = int(max_lanes)
        self.max_source_points = int(max_source_points)
        self.lane_points = int(lane_points)
        self.radius = float(radius)
        self.include_wz = bool(include_wz)
        self.include_workers = bool(include_workers)
        self.strict_coordinates = bool(strict_coordinates)
        self.ego_anchor_tolerance = float(ego_anchor_tolerance)
        self.ego_heading_tolerance = float(ego_heading_tolerance)

        if self.max_agents < 0:
            raise ValueError("max_agents must be non-negative")
        if self.max_lanes < 0:
            raise ValueError("max_lanes must be non-negative")
        if self.lane_points < 2:
            raise ValueError("lane_points must be at least 2")

    def __len__(self) -> int:
        return len(self.paths)

    def _agents(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        ego = sample["ego_hist"].float()
        future = sample["future_xy"].float()
        agents = sample["agent_hist"].float()
        agent_mask = sample["agent_mask"].bool()
        h, f = self.history_steps, self.future_steps

        if ego.ndim != 2 or ego.shape[0] != h or ego.shape[1] < 6:
            raise ValueError(f"ego_hist must be [H={h}, >=6], got {tuple(ego.shape)}")
        if tuple(future.shape) != (f, 2):
            raise ValueError(f"future_xy must be [{f}, 2], got {tuple(future.shape)}")
        if agents.ndim != 3 or agents.shape[0] != h or agents.shape[-1] < 5:
            raise ValueError(
                f"agent_hist must be [H={h}, A, >=5], got {tuple(agents.shape)}"
            )
        if tuple(agent_mask.shape) != tuple(agents.shape[:2]):
            raise ValueError(
                f"agent_mask={tuple(agent_mask.shape)} does not match "
                f"agent_hist={tuple(agents.shape[:2])}"
            )
        if not torch.isfinite(ego).all() or not torch.isfinite(future).all():
            raise ValueError("ego_hist and future_xy must contain only finite values")

        if self.strict_coordinates:
            ego_anchor_error = float(torch.linalg.vector_norm(ego[-1, 0:2]))
            wrapped_yaw = torch.atan2(torch.sin(ego[-1, 4]), torch.cos(ego[-1, 4]))
            ego_heading_error = abs(float(wrapped_yaw))
            if ego_anchor_error > self.ego_anchor_tolerance:
                raise ValueError(
                    "Expected ego-centered coordinates, but the final observed ego "
                    f"position is {ego[-1, 0:2].tolist()}"
                )
            if ego_heading_error > self.ego_heading_tolerance:
                raise ValueError(
                    "Expected heading-aligned coordinates, but the final observed ego "
                    f"yaw is {float(ego[-1, 4])} rad"
                )

        eligible = agent_mask[-1] & (agent_mask.sum(dim=0) >= 2)
        indices = torch.where(eligible)[0]
        if len(indices):
            current_xy = agents[-1, indices, 0:2]
            distance = torch.linalg.vector_norm(current_xy, dim=-1)
            inside = torch.isfinite(distance) & (distance <= self.radius)
            indices = indices[inside]
            distance = distance[inside]
            nearest_order = torch.argsort(distance, stable=True)
            # max_agents is the surrounding-agent budget.
            # The focal ego actor is added separately at index zero.
            indices = indices[nearest_order[: self.max_agents]]

        n = 1 + len(indices)
        position = torch.zeros(n, h, 2)
        heading = torch.zeros(n, h)
        speed = torch.zeros(n, h)
        valid = torch.zeros(n, h, dtype=torch.bool)

        position[0] = ego[:, 0:2]
        heading[0] = ego[:, 4]
        speed[0] = ego[:, 5]
        valid[0] = True

        for new_idx, old_idx_tensor in enumerate(indices, start=1):
            old_idx = int(old_idx_tensor)
            actor = agents[:, old_idx]
            position[new_idx] = actor[:, 0:2]
            heading[new_idx] = actor[:, 4]
            if actor.shape[-1] > 5:
                speed[new_idx] = actor[:, 5]
            else:
                speed[new_idx] = torch.linalg.vector_norm(actor[:, 2:4], dim=-1)
            valid[new_idx] = agent_mask[:, old_idx]

        centers = position[:, -1].clone()
        position_diff = torch.zeros_like(position)
        velocity_diff = torch.zeros_like(speed)
        pair_valid = valid[:, 1:] & valid[:, :-1]
        position_diff[:, 1:] = torch.where(
            pair_valid.unsqueeze(-1),
            position[:, 1:] - position[:, :-1],
            torch.zeros_like(position[:, 1:]),
        )
        velocity_diff[:, 1:] = torch.where(
            pair_valid,
            speed[:, 1:] - speed[:, :-1],
            torch.zeros_like(speed[:, 1:]),
        )

        x_attr = torch.zeros(n, 3, dtype=torch.uint8)
        x_attr[:, 2] = 0  # official combined VEHICLE type

        target = torch.zeros(n, f, 2)
        target_mask = torch.zeros(n, f, dtype=torch.bool)
        target[0] = future - centers[0].unsqueeze(0)
        target_mask[0] = True

        return {
            "target": target,
            "target_mask": target_mask,
            "x_positions_diff": position_diff,
            "x_positions": position,
            "x_centers": centers,
            "x_angles": heading,
            "x_velocity_diff": velocity_diff,
            "x_valid_mask": valid,
            "x_attr": x_attr,
        }

    def _map(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        positions: list[torch.Tensor] = []
        attrs: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []

        def append(polyline: torch.Tensor, lane_type: int, valid: bool = True) -> None:
            if valid:
                token = resample_polyline(polyline, self.lane_points)
                token_mask = torch.ones(self.lane_points, dtype=torch.bool)
            else:
                token = torch.zeros(self.lane_points, 2)
                token_mask = torch.zeros(self.lane_points, dtype=torch.bool)
            attr = torch.zeros(3)
            attr[0] = float(lane_type)
            positions.append(token)
            attrs.append(attr)
            masks.append(token_mask)

        lane_feat = sample["lane_feat"].float()
        point_mask = sample["lane_point_mask"].bool()
        lane_mask = sample["lane_mask"].bool()
        if lane_feat.ndim != 3 or lane_feat.shape[-1] < 2:
            raise ValueError(f"lane_feat must be [L, P, >=2], got {tuple(lane_feat.shape)}")
        if tuple(point_mask.shape) != tuple(lane_feat.shape[:2]):
            raise ValueError(
                f"lane_point_mask={tuple(point_mask.shape)} does not match "
                f"lane_feat={tuple(lane_feat.shape[:2])}"
            )
        if tuple(lane_mask.shape) != (lane_feat.shape[0],):
            raise ValueError(
                f"lane_mask={tuple(lane_mask.shape)} does not match "
                f"lane count={lane_feat.shape[0]}"
            )

        source_count = min(self.max_source_points, lane_feat.shape[1])
        road_candidates: list[tuple[float, int, torch.Tensor]] = []

        # One source lane row becomes one DeMo road token.  The nearest valid
        # source rows are retained so --max-lanes is an actual road-token cap.
        for lane_idx in range(lane_feat.shape[0]):
            if not bool(lane_mask[lane_idx]):
                continue
            valid_idx = torch.where(point_mask[lane_idx, :source_count])[0]
            if len(valid_idx) < 2:
                continue
            centerline = lane_feat[lane_idx, valid_idx, 0:2]
            centerline = centerline[torch.isfinite(centerline).all(dim=-1)]
            if len(centerline) < 2:
                continue
            keep = torch.cat(
                [
                    torch.ones(1, dtype=torch.bool),
                    torch.linalg.vector_norm(
                        centerline[1:] - centerline[:-1], dim=-1
                    ) > 1e-4,
                ]
            )
            centerline = centerline[keep]
            if len(centerline) < 2:
                continue
            nearest_distance = float(
                torch.linalg.vector_norm(centerline, dim=-1).min()
            )
            if nearest_distance <= self.radius:
                road_candidates.append((nearest_distance, lane_idx, centerline))

        road_candidates.sort(key=lambda item: (item[0], item[1]))
        for _, _, centerline in road_candidates[: self.max_lanes]:
            append(centerline, LANE_TYPE_ROAD)

        wz = sample.get("wz_feat")
        wz = wz.float() if torch.is_tensor(wz) else None

        boundary = torch.zeros(2, 2)
        boundary_valid = False
        if self.include_wz and wz is not None:
            corners = wz[: min(4, len(wz))]
            corners = corners[corners[:, 2] > 0.5, 0:2]
            if len(corners) >= 3:
                center = corners.mean(dim=0)
                order = torch.argsort(torch.atan2(corners[:, 1] - center[1], corners[:, 0] - center[0]))
                ordered = corners[order]
                boundary = torch.cat([ordered, ordered[:1]], dim=0)
                boundary_valid = True
        append(boundary, LANE_TYPE_WORKZONE, boundary_valid)

        sign = torch.zeros(2, 2)
        sign_valid = False
        if self.include_wz and wz is not None and len(wz) > 4 and bool(wz[4, 2] > 0.5):
            sign = point_anchor(wz[4, 0:2])
            sign_valid = True
        append(sign, LANE_TYPE_WORKZONE, sign_valid)

        workers = sample.get("wz_worker_feat")
        workers = workers.float() if torch.is_tensor(workers) else None
        for worker_idx in range(2):
            worker = torch.zeros(2, 2)
            worker_valid = False
            if (
                self.include_workers
                and workers is not None
                and worker_idx < len(workers)
                and workers.shape[1] >= 3
                and bool(workers[worker_idx, 2] > 0.5)
            ):
                worker = point_anchor(workers[worker_idx, 0:2])
                worker_valid = True
            append(worker, LANE_TYPE_WORKER, worker_valid)

        lane_positions = torch.stack(positions)
        lane_attr = torch.stack(attrs)
        lane_valid_mask = torch.stack(masks)
        center_left = max(0, self.lane_points // 2 - 1)
        center_right = min(self.lane_points - 1, center_left + 1)
        lane_centers = lane_positions[:, [center_left, center_right]].mean(dim=1)
        direction = lane_positions[:, center_right] - lane_positions[:, center_left]
        lane_angles = torch.atan2(direction[:, 1], direction[:, 0])
        invalid = ~lane_valid_mask.any(dim=-1)
        lane_centers[invalid] = 0.0
        lane_angles[invalid] = 0.0

        return {
            "lane_positions": lane_positions,
            "lane_centers": lane_centers,
            "lane_angles": lane_angles,
            "lane_attr": lane_attr,
            "lane_valid_mask": lane_valid_mask,
            "is_intersections": torch.zeros(len(lane_positions)),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.paths[index]
        sample = load_pt(path)
        out: dict[str, Any] = {}
        out.update(self._agents(sample))
        out.update(self._map(sample))
        out["scenario_id"] = scenario_id_for_path(path, self.fps)
        return out


def collate_workzone(batch: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    bool_keys = {"target_mask", "x_valid_mask", "lane_valid_mask"}
    keys = (
        "target",
        "target_mask",
        "x_positions_diff",
        "x_positions",
        "x_centers",
        "x_angles",
        "x_velocity_diff",
        "x_valid_mask",
        "x_attr",
        "lane_positions",
        "lane_centers",
        "lane_angles",
        "lane_attr",
        "lane_valid_mask",
        "is_intersections",
    )
    for key in keys:
        output[key] = pad_sequence(
            [item[key] for item in batch],
            batch_first=True,
            padding_value=False if key in bool_keys else 0.0,
        )
    output["x_key_valid_mask"] = output["x_valid_mask"].any(dim=-1)
    output["lane_key_valid_mask"] = output["lane_valid_mask"].any(dim=-1)
    output["scenario_id"] = [item["scenario_id"] for item in batch]
    return output


class WorkZoneModelForecast(ModelForecast):
    """Official DeMo model with a dataset-specific future horizon and timestep."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop_path: float = 0.2,
        future_steps: int = 25,
        future_dt: float = 0.2,
    ) -> None:
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_path=drop_path,
            future_steps=future_steps,
        )
        self.future_steps = int(future_steps)
        self.future_dt = float(future_dt)
        self.time_decoder = TimeDecoder(future_len=self.future_steps, dim=embed_dim)
        self.time_decoder.apply(self._init_weights)

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hist_valid = data["x_valid_mask"]
        hist_key_valid = data["x_key_valid_mask"]
        hist_feat = torch.cat(
            [
                data["x_positions_diff"],
                data["x_velocity_diff"][..., None],
                hist_valid[..., None],
            ],
            dim=-1,
        )

        batch_size, num_actors, history, channels = hist_feat.shape
        hist_feat = hist_feat.view(batch_size * num_actors, history, channels)
        flat_valid = hist_key_valid.view(batch_size * num_actors)
        actor_feat = self.hist_embed_mlp(hist_feat[flat_valid].contiguous())

        residual = None
        for block in self.hist_embed_mamba:
            actor_feat, residual = block(actor_feat, residual)
        fused_norm = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
        actor_feat = fused_norm(
            self.drop_path(actor_feat),
            self.norm_f.weight,
            self.norm_f.bias,
            eps=self.norm_f.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )[:, -1]

        actor_full = torch.zeros(
            batch_size * num_actors,
            actor_feat.shape[-1],
            device=actor_feat.device,
            dtype=actor_feat.dtype,
        )
        actor_full[flat_valid] = actor_feat
        actor_feat = actor_full.view(batch_size, num_actors, -1)

        lane_valid = data["lane_valid_mask"]
        lane_input = torch.cat(
            [
                data["lane_positions"] - data["lane_centers"].unsqueeze(-2),
                lane_valid[..., None],
            ],
            dim=-1,
        )
        _, num_lanes, lane_length, lane_channels = lane_input.shape
        lane_feat = self.lane_embed(
            lane_input.view(-1, lane_length, lane_channels).contiguous()
        ).view(batch_size, num_lanes, -1)

        centers = torch.cat([data["x_centers"], data["lane_centers"]], dim=1)
        angles = torch.cat([data["x_angles"][:, :, -1], data["lane_angles"]], dim=1)
        pos_embed = self.pos_embed(
            torch.cat([centers, torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)], dim=-1)
        )

        actor_feat = actor_feat + self.actor_type_embed[data["x_attr"][..., 2].long()]
        lane_feat = lane_feat + self.lane_type_embed[data["lane_attr"][..., 0].long()]
        scene = torch.cat([actor_feat, lane_feat], dim=1) + pos_embed
        key_valid = torch.cat(
            [data["x_key_valid_mask"], data["lane_key_valid_mask"]], dim=1
        )

        for block in self.blocks:
            scene = block(scene, key_padding_mask=~key_valid)
        scene = self.norm(scene)

        others = scene[:, 1:num_actors]
        y_hat_others = self.dense_predictor(others).view(
            batch_size, others.shape[1], self.future_steps, 2
        )

        query_time = (
            torch.arange(self.future_steps, device=scene.device, dtype=scene.dtype) + 1.0
        ) * self.future_dt
        state_query = self.time_embedding_mlp(query_time.unsqueeze(-1))
        state_query = state_query.unsqueeze(0).repeat(batch_size, 1, 1)

        (
            dense_predict,
            y_hat,
            pi,
            _x_mode,
            new_y_hat,
            new_pi,
            _mode_dense,
            scale,
            scale_new,
        ) = self.time_decoder(state_query, scene, mask=~key_valid)

        return {
            "y_hat": y_hat,
            "pi": pi,
            "scal": scale,
            "dense_predict": dense_predict,
            "y_hat_others": y_hat_others,
            "new_y_hat": new_y_hat,
            "new_pi": new_pi,
            "scal_new": scale_new,
        }


class WorkZoneDeMoTrainer(OfficialDeMoTrainer):
    def get_model(self, model_type):
        if model_type == "WorkZoneModelForecast":
            return WorkZoneModelForecast
        return super().get_model(model_type)

    def cal_loss(self, out, data, tag=""):
        y_hat, pi = out["y_hat"], out["pi"]
        new_y_hat, new_pi = out["new_y_hat"], out["new_pi"]
        target = data["target"][:, 0]

        dense_reg_loss = F.smooth_l1_loss(out["dense_predict"], target)

        mode_error = torch.linalg.vector_norm(
            y_hat[..., :2] - target.unsqueeze(1), dim=-1
        ).sum(dim=-1)
        best_mode = mode_error.argmin(dim=-1)
        batch_index = torch.arange(y_hat.shape[0], device=y_hat.device)
        mode_reg_loss = F.smooth_l1_loss(y_hat[batch_index, best_mode, ..., :2], target)
        mode_cls_loss = F.cross_entropy(pi, best_mode.detach(), label_smoothing=0.2)

        final_error = torch.linalg.vector_norm(
            new_y_hat[..., :2] - target.unsqueeze(1), dim=-1
        ).sum(dim=-1)
        best_final = final_error.argmin(dim=-1)
        final_reg_loss = F.smooth_l1_loss(
            new_y_hat[batch_index, best_final, ..., :2], target
        )
        final_cls_loss = F.cross_entropy(
            new_pi, best_final.detach(), label_smoothing=0.2
        )

        other_mask = data["target_mask"][:, 1:]
        if bool(other_mask.any()):
            others_reg_loss = F.smooth_l1_loss(
                out["y_hat_others"][other_mask], data["target"][:, 1:][other_mask]
            )
        else:
            others_reg_loss = out["y_hat_others"].sum() * 0.0

        predictions = {"traj": y_hat, "scale": out["scal"], "probs": pi}
        laplace_loss = self.laplace_loss.compute(predictions, target)
        predictions = {
            "traj": new_y_hat,
            "scale": out["scal_new"],
            "probs": new_pi,
        }
        laplace_loss_new = self.laplace_loss.compute(predictions, target)

        loss = (
            mode_reg_loss
            + mode_cls_loss
            + others_reg_loss
            + final_reg_loss
            + dense_reg_loss
            + final_cls_loss
            + laplace_loss
            + laplace_loss_new
        )
        display = {
            f"{tag}loss": loss.item(),
            f"{tag}reg_loss": mode_reg_loss.item(),
            f"{tag}cls_loss": mode_cls_loss.item(),
            f"{tag}others_reg_loss": others_reg_loss.item(),
            f"{tag}laplace_loss": laplace_loss.item(),
            f"{tag}laplace_loss_new": laplace_loss_new.item(),
            f"{tag}reg_loss_refine": final_reg_loss.item(),
            f"{tag}reg_loss_new_pi": final_cls_loss.item(),
            f"{tag}reg_loss_dense": dense_reg_loss.item(),
        }
        return loss, display

    def validation_step(self, data, batch_idx):
        """Official DeMo validation with sample-weighted epoch aggregation."""
        if isinstance(data, list):
            data = data[-1]

        out = self(data)
        _, loss_dict = self.cal_loss(out, data)

        target = data["target"][:, 0]
        metrics = self.val_metrics(out, target)

        if out["new_y_hat"] is not None:
            out["y_hat"] = out["new_y_hat"]
            out["pi"] = out["new_pi"]
            metrics_new = self.val_metrics_new(out, target)

        # Lightning uses this value when reducing logged batch metrics across
        # the epoch. Using the real batch size prevents the final partial
        # validation batch from receiving excessive weight.
        batch_size = int(target.shape[0])

        self.log_dict(
            metrics,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )

        if out["new_y_hat"] is not None:
            self.log_dict(
                metrics_new,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
                sync_dist=True,
            )


def validate_official_configuration(args: argparse.Namespace) -> None:
    """Reject partially changed settings that the released decoder cannot honor."""
    if args.fps != 5 or args.history_steps != 10 or args.future_steps != 25:
        raise ValueError(
            "This WorkZone benchmark is fixed to 5 Hz, 10 history steps, and 25 future steps"
        )
    if args.embed_dim != 128:
        raise ValueError("Official DeMo TimeDecoder is internally fixed to embed_dim=128")
    if args.num_heads != 8:
        raise ValueError("Official DeMo decoder attention is internally fixed to 8 heads")
    if not math.isclose(args.mlp_ratio, 4.0):
        raise ValueError("Official DeMo uses mlp_ratio=4.0")
    if not math.isclose(args.drop_path, 0.2):
        raise ValueError("Official DeMo uses drop_path=0.2")
    if args.lane_points != 20:
        raise ValueError("Official DeMo lane PointNet input uses 20 points per map token")
    if args.max_agents < 0:
        raise ValueError("max_agents must be non-negative")


def audit_mamba_directions(model: WorkZoneModelForecast) -> None:
    """Fail fast if the 26_mamba create_block bug has not been patched."""
    encoder_flags = [bool(block.mixer.bimamba) for block in model.hist_embed_mamba]
    state_flags = [
        bool(block.mixer.bimamba)
        for block in model.time_decoder.timequery_embed_mamba
    ]
    hybrid_flags = [
        bool(block.mixer.bimamba)
        for block in model.time_decoder.dense_embed_mamba
    ]

    print(f"[mamba] encoder={encoder_flags}")
    print(f"[mamba] state={state_flags}")
    print(f"[mamba] hybrid={hybrid_flags}")

    if encoder_flags != [False] * 4:
        raise RuntimeError(
            "Historical DeMo encoder must use four unidirectional Mamba blocks. "
            "Patch src/model/layers/mamba/vim_mamba.py to forward bimamba=bimamba."
        )
    if state_flags != [True] * 2 or hybrid_flags != [True] * 2:
        raise RuntimeError(
            "State and hybrid decoders must each use two bidirectional Mamba blocks"
        )


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def per_sample_metrics(prediction, logits, target) -> dict[str, torch.Tensor]:
    distance = torch.linalg.vector_norm(prediction - target.unsqueeze(1), dim=-1)
    ade = distance.mean(dim=-1)
    fde = distance[:, :, -1]
    min_ade, ade_idx = ade.min(dim=1)
    min_fde, fde_idx = fde.min(dim=1)
    batch_idx = torch.arange(len(target), device=target.device)
    probability = F.softmax(logits, dim=-1)
    top_idx = probability.argmax(dim=-1)
    return {
        "minADE6": min_ade,
        "minFDE6": min_fde,
        "FDE_at_minADE6": fde[batch_idx, ade_idx],
        "ADE_at_minFDE6": ade[batch_idx, fde_idx],
        "MR6": (min_fde > 2.0).float(),
        "brier_minFDE6": (fde + (1.0 - probability).square()).min(dim=1).values,
        "top1ADE": ade[batch_idx, top_idx],
        "top1FDE": fde[batch_idx, top_idx],
    }


@torch.no_grad()
def evaluate_final(model, loader, device, output_dir: Path, split: str) -> dict[str, float | int]:
    model.eval().to(device)
    accum: dict[str, list[torch.Tensor]] = {}
    rows: list[dict[str, Any]] = []
    dump: list[dict[str, Any]] = []

    for batch_index, batch in enumerate(loader, start=1):
        ids = list(batch["scenario_id"])
        batch = move_batch(batch, device)
        output = model(batch)
        target = batch["target"][:, 0]
        values = per_sample_metrics(output["new_y_hat"], output["new_pi"], target)
        probability = F.softmax(output["new_pi"], dim=-1)

        for key, value in values.items():
            accum.setdefault(key, []).append(value.detach().cpu())
        for i, sample_id in enumerate(ids):
            row = {"sample_id": sample_id}
            row.update({key: float(value[i]) for key, value in values.items()})
            rows.append(row)
            dump.append(
                {
                    "sample_id": sample_id,
                    "predictions": output["new_y_hat"][i].detach().cpu(),
                    "probabilities": probability[i].detach().cpu(),
                    "target": target[i].detach().cpu(),
                }
            )
        if batch_index == 1 or batch_index % 25 == 0 or batch_index == len(loader):
            print(f"[eval {split}] {batch_index}/{len(loader)}", flush=True)

    all_values = {key: torch.cat(parts) for key, parts in accum.items()}
    metrics: dict[str, float | int] = {
        key: float(value.mean()) for key, value in all_values.items()
    }
    metrics["P90_minADE6"] = float(torch.quantile(all_values["minADE6"], 0.90))
    metrics["P95_minADE6"] = float(torch.quantile(all_values["minADE6"], 0.95))
    metrics["P90_minFDE6"] = float(torch.quantile(all_values["minFDE6"], 0.90))
    metrics["P95_minFDE6"] = float(torch.quantile(all_values["minFDE6"], 0.95))
    metrics["num_samples"] = int(all_values["minADE6"].numel())

    (output_dir / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2))
    with (output_dir / f"per_sample_{split}.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(dump, output_dir / f"predictions_{split}.pt")
    return metrics


def build_loader(dataset, batch_size, shuffle, workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        collate_fn=collate_workzone,
        drop_last=False,
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Official DeMo adapted to the WorkZone dataset")
    p.add_argument("--data-roots", required=True)
    p.add_argument("--run-tag", required=True)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "output" / "workzone_demo")
    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--history-steps", type=int, default=10)
    p.add_argument("--future-steps", type=int, default=25)
    p.add_argument("--max-agents", type=int, default=20)
    p.add_argument("--max-lanes", type=int, default=74)
    p.add_argument("--max-source-points", type=int, default=234)
    p.add_argument("--lane-points", type=int, default=20)
    p.add_argument("--radius", type=float, default=150.0)
    p.add_argument("--no-wz-map", action="store_true")
    p.add_argument("--no-worker-map", action="store_true")
    p.add_argument("--skip-coordinate-checks", action="store_true")
    p.add_argument("--ego-anchor-tolerance", type=float, default=0.05)
    p.add_argument("--ego-heading-tolerance", type=float, default=0.05)

    # Official DeMo single-agent configuration.
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--drop-path", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--gradient-clip", type=float, default=5.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--save-top-k", type=int, default=10)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p


def main() -> None:
    args = parser().parse_args()
    validate_official_configuration(args)
    seed_all(args.seed)
    pl.seed_everything(args.seed, workers=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. DeMo's official Mamba/Triton implementation should be run in its Linux/WSL2 CUDA environment."
        )

    roots = parse_roots(args.data_roots)
    train_paths = collect_paths(roots, "train", args.fps)
    val_paths = collect_paths(roots, "val", args.fps)
    test_paths = collect_paths(roots, "test", args.fps)

    if args.limit_train:
        train_paths = train_paths[: args.limit_train]
    if args.limit_val:
        val_paths = val_paths[: args.limit_val]
    if args.limit_test:
        test_paths = test_paths[: args.limit_test]
    if args.smoke:
        train_paths = train_paths[:64]
        val_paths = val_paths[:32]
        test_paths = test_paths[:32]
        args.epochs = 2
        args.warmup_epochs = 1

    if args.warmup_epochs <= 0:
        raise ValueError(
            "warmup_epochs must be positive for the official DeMo scheduler"
        )
    if args.epochs <= args.warmup_epochs:
        raise ValueError(
            "epochs must be greater than warmup_epochs for WarmupCosLR"
        )

    all_ids = [
        scenario_id_for_path(path, args.fps)
        for path in train_paths + val_paths + test_paths
    ]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("Duplicate scenario IDs detected across roots or splits")

    output_dir = args.output_root / args.run_tag
    output_dir.mkdir(parents=True, exist_ok=False)

    dataset_kwargs = dict(
        fps=args.fps,
        history_steps=args.history_steps,
        future_steps=args.future_steps,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_source_points=args.max_source_points,
        lane_points=args.lane_points,
        radius=args.radius,
        include_wz=not args.no_wz_map,
        include_workers=not args.no_worker_map,
        strict_coordinates=not args.skip_coordinate_checks,
        ego_anchor_tolerance=args.ego_anchor_tolerance,
        ego_heading_tolerance=args.ego_heading_tolerance,
    )
    train_ds = WorkZoneDataset(train_paths, **dataset_kwargs)
    val_ds = WorkZoneDataset(val_paths, **dataset_kwargs)
    test_ds = WorkZoneDataset(test_paths, **dataset_kwargs)

    train_loader = build_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = build_loader(val_ds, args.eval_batch_size, False, args.num_workers)
    test_loader = build_loader(test_ds, args.eval_batch_size, False, args.num_workers)

    first = train_ds[0]
    semantic_valid = first["lane_valid_mask"][-SEMANTIC_SLOTS:].any(dim=-1).tolist()
    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"[effective batch] {args.batch_size} x {args.grad_accum} = {args.batch_size * args.grad_accum}")
    print(f"[context] wz={not args.no_wz_map} workers={not args.no_worker_map}")
    road_tokens = first["lane_positions"].shape[0] - SEMANTIC_SLOTS
    print(
        f"[first] actors={first['x_positions'].shape[0]}/{1 + args.max_agents} "
        f"road_tokens={road_tokens}/{args.max_lanes} "
        f"map_tokens={first['lane_positions'].shape[0]} semantic_valid={semantic_valid}"
    )
    print("[coordinate audit]")
    print("  ego current xy:", first["x_centers"][0].tolist())
    print("  ego current yaw:", float(first["x_angles"][0, -1]))
    print("  target first xy:", first["target"][0, 0].tolist())
    print("  target final xy:", first["target"][0, -1].tolist())

    model_config = {
        "type": "WorkZoneModelForecast",
        "embed_dim": args.embed_dim,
        "num_heads": args.num_heads,
        "mlp_ratio": args.mlp_ratio,
        "qkv_bias": False,
        "drop_path": args.drop_path,
        "future_steps": args.future_steps,
        "future_dt": 1.0 / args.fps,
    }
    lightning_model = WorkZoneDeMoTrainer(
        model=model_config,
        pretrained_weights=None,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
    )

    audit_mamba_directions(lightning_model.net)
    parameter_count = sum(p.numel() for p in lightning_model.net.parameters())
    print(f"[model] official DeMo ModelForecast parameters={parameter_count:,}")
    print(
        "[architecture] actor Mamba=4, scene Transformer=5, "
        "state attention=2, state BiMamba=2, mode attention=3, "
        "hybrid attention=3, hybrid BiMamba=2, modes=6"
    )
    print(
        f"[optimization] epochs={args.epochs} warmup={args.warmup_epochs} "
        f"lr={args.lr} weight_decay={args.weight_decay} clip={args.gradient_clip}"
    )
    print(f"[gpu] {torch.cuda.get_device_name(0)}")
    print(f"[output] {output_dir}")

    config = vars(args).copy()
    config["data_roots"] = [str(root) for root in roots]
    config["effective_global_batch"] = args.batch_size * args.grad_accum
    config["adapter"] = {
        "official_architecture": True,
        "history": f"{args.history_steps} frames at {args.fps} Hz",
        "future": f"{args.future_steps} frames at {args.fps} Hz",
        "state_query_times_seconds": [
            round((i + 1) / args.fps, 6) for i in range(args.future_steps)
        ],
        "max_agents_semantics": "surrounding actors excluding the focal ego",
        "agent_selection": "nearest valid surrounding actors within radius",
        "road_map_policy": "one source lane row becomes one resampled DeMo token",
        "road_token_cap": args.max_lanes,
        "lane_resample_points": args.lane_points,
        "fixed_semantic_slots": ["boundary", "warning_sign", "worker_1", "worker_2"],
        "point_semantic_heading_convention": "zero heading",
        "surrounding_future_loss": "zero because surrounding-agent futures are unavailable",
        "checkpoint_monitor_primary": "val_new_minFDE6 from final coupled-query output",
        "checkpoint_monitor_released_code": "val_minFDE6 from intermediate mode-query output",
        "reported_test_output": "final coupled-query output new_y_hat/new_pi",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    final_checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints_final",
        filename="epoch={epoch:02d}-val_new_minFDE6={val_new_minFDE6:.4f}",
        monitor="val_new_minFDE6",
        mode="min",
        save_top_k=args.save_top_k,
        save_last=True,
        auto_insert_metric_name=False,
    )
    released_code_checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints_released_monitor",
        filename="epoch={epoch:02d}-val_minFDE6={val_minFDE6:.4f}",
        monitor="val_minFDE6",
        mode="min",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    logger = TensorBoardLogger(save_dir=output_dir, name="logs")
    trainer = pl.Trainer(
        logger=logger,
        accelerator="gpu",
        devices=1,
        max_epochs=args.epochs,
        gradient_clip_val=args.gradient_clip,
        gradient_clip_algorithm="norm",
        accumulate_grad_batches=args.grad_accum,
        callbacks=[
            final_checkpoint,
            released_code_checkpoint,
            LearningRateMonitor(logging_interval="epoch"),
        ],
        default_root_dir=str(output_dir),
        log_every_n_steps=20,
    )
    trainer.fit(lightning_model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_path = final_checkpoint.best_model_path
    if not best_path:
        raise RuntimeError(
            "Lightning did not produce a checkpoint monitored by val_new_minFDE6"
        )

    checkpoint_selection = {
        "primary_final_output": {
            "monitor": "val_new_minFDE6",
            "path": best_path,
            "score": (
                float(final_checkpoint.best_model_score)
                if final_checkpoint.best_model_score is not None
                else None
            ),
        },
        "released_code_monitor": {
            "monitor": "val_minFDE6",
            "path": released_code_checkpoint.best_model_path,
            "score": (
                float(released_code_checkpoint.best_model_score)
                if released_code_checkpoint.best_model_score is not None
                else None
            ),
        },
    }
    (output_dir / "checkpoint_selection.json").write_text(
        json.dumps(checkpoint_selection, indent=2)
    )

    state = torch.load(best_path, map_location="cpu")
    lightning_model.load_state_dict(state["state_dict"])
    device = torch.device("cuda")

    val_metrics = evaluate_final(lightning_model.net, val_loader, device, output_dir, "val")
    test_metrics = evaluate_final(lightning_model.net, test_loader, device, output_dir, "test")
    print("[best final]", best_path, final_checkpoint.best_model_score)
    print(
        "[best released monitor]",
        released_code_checkpoint.best_model_path,
        released_code_checkpoint.best_model_score,
    )
    print("[VAL FINAL]", json.dumps(val_metrics, indent=2))
    print("[TEST FINAL]", json.dumps(test_metrics, indent=2))
    print("[saved]", output_dir)


if __name__ == "__main__":
    main()