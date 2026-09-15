from __future__ import annotations

"""
WorkZone adapter for the official PGP repository:
https://github.com/nachiket92/PGP

Retained forecasting structure:
target/lane/neighbor GRUs -> agent-node attention -> two GAT layers ->
discrete lane-graph traversal policy -> route-conditioned attention ->
latent-variable trajectory samples -> six clustered trajectories.

Dataset adaptations:
- 10 history frames and 25 future frames at 5 Hz.
- WorkZone lane_edge_type mapping:
    0 successor, 1 predecessor, 2 left, 3 right.
- Successor/predecessor become directed PGP successor edges.
- Left/right become bidirectional PGP proximal edges.
- Boundary/sign/workers are encoded as attributes on road-lane nodes. They
  are not inserted as graph nodes because official PGP would treat every
  valid graph node as a possible traversable route/goal state.
- Ray-parallel clustering is replaced with bounded parallel sklearn K-means for
  Windows compatibility while retaining random-init clustering and Ward ranking.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from torch import nn
from torch.distributions import Categorical
from torch.utils.data import DataLoader, Dataset

from models.aggregators.pgp import PGP as OfficialPGP
from models.encoders.pgp_encoder import PGPEncoder as OfficialPGPEncoder
from models.model import PredictionModel


NODE_FEAT_SIZE = 9
AGENT_FEAT_SIZE = 5

RAW_SUCCESSOR = 0
RAW_PREDECESSOR = 1
RAW_LEFT = 2
RAW_RIGHT = 3

PGP_SUCCESSOR = 1
PGP_PROXIMAL = 2
PGP_TERMINAL = 3

CACHE_VERSION = "wz_pgp_v9"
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
        raise ValueError("No usable --data-roots")
    return roots


def split_dir(root: Path, split: str, fps: int) -> Path:
    for candidate in (root / f"{fps}hz" / split, root / split):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"{split!r} not found under {root}")


def collect_paths(roots: list[Path], split: str, fps: int) -> list[Path]:
    paths: list[Path] = []
    for root in roots:
        paths.extend(sorted(split_dir(root, split, fps).glob("*.pt")))
    if not paths:
        raise RuntimeError(f"No .pt files for split={split}")
    return paths


def dataset_root_name(path: Path, fps: int) -> str:
    parent = path.parent.parent
    return parent.parent.name if parent.name == f"{fps}hz" else parent.name


def scenario_id(path: Path, fps: int) -> str:
    return f"{dataset_root_name(path, fps)}__{path.parent.name}__{path.stem}"


def cache_file_name(
    path: Path,
    fps: int,
) -> str:
    """Return a short, Windows-safe cache filename."""
    sample_id = scenario_id(
        path,
        fps,
    )

    digest = hashlib.sha1(
        sample_id.encode("utf-8")
    ).hexdigest()

    return f"{digest}.pt"


def wrap_angle(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return np.arctan2(np.sin(value), np.cos(value)).astype(np.float32)


def split_gaps(points: np.ndarray, threshold: float = 2.0) -> list[np.ndarray]:
    if len(points) < 2:
        return []
    distance = np.linalg.norm(points[1:] - points[:-1], axis=1)
    return [part for part in np.split(points, np.where(distance > threshold)[0] + 1) if len(part) >= 2]


def resample(points: np.ndarray, spacing: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return points
    seg = np.linalg.norm(points[1:] - points[:-1], axis=1)
    arc = np.concatenate([np.zeros(1, dtype=np.float32), np.cumsum(seg, dtype=np.float32)])
    total = float(arc[-1])
    if total <= 1e-6:
        return points[:1]
    query = np.arange(0.0, total, spacing, dtype=np.float32)
    if len(query) == 0 or total - float(query[-1]) > 1e-4:
        query = np.concatenate([query, np.asarray([total], dtype=np.float32)])
    return np.stack(
        [np.interp(query, arc, points[:, 0]), np.interp(query, arc, points[:, 1])],
        axis=-1,
    ).astype(np.float32)


def chunks(
    points: np.ndarray,
    max_points: int,
) -> list[np.ndarray]:
    """
    Released PGP lane splitting: divide a lane into roughly equal,
    non-overlapping segments of at most max_points poses.
    """
    points = np.asarray(
        points,
        dtype=np.float32,
    )

    if len(points) < 2:
        return []

    num_segments = int(
        np.ceil(
            len(points)
            / max_points
        )
    )

    points_per_segment = int(
        np.ceil(
            len(points)
            / num_segments
        )
    )

    output: list[np.ndarray] = []

    for segment_index in range(
        num_segments
    ):
        start = (
            segment_index
            * points_per_segment
        )

        end = min(
            len(points),
            (segment_index + 1)
            * points_per_segment,
        )

        segment = points[
            start:end
        ]

        if len(segment) >= 2:
            output.append(
                segment.copy()
            )

    return output


def point_yaws(points: np.ndarray) -> np.ndarray:
    yaw = np.zeros(len(points), dtype=np.float32)

    if len(points) > 1:
        delta = points[1:] - points[:-1]

        yaw[:-1] = np.arctan2(
            delta[:, 1],
            delta[:, 0],
        )
        yaw[-1] = yaw[-2]

    return wrap_angle(yaw)

def points_in_polygon(points: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    if polygon is None or len(polygon) < 3:
        return np.zeros(len(points), dtype=np.float32)
    poly = polygon[:-1] if np.linalg.norm(polygon[0] - polygon[-1]) < 1e-6 else polygon
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cross = (yi > y) != (yj > y)
        x_cross = (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        inside ^= cross & (x < x_cross)
        j = i
    return inside.astype(np.float32)


def distance_to_polyline(points: np.ndarray, line: np.ndarray | None) -> np.ndarray:
    if line is None or len(line) < 2:
        return np.full(len(points), np.inf, dtype=np.float32)
    a = line[:-1]
    d = line[1:] - a
    denom = np.maximum(np.sum(d * d, axis=1), 1e-8)
    p = points[:, None]
    alpha = np.sum((p - a[None]) * d[None], axis=-1) / denom[None]
    projection = a[None] + np.clip(alpha, 0.0, 1.0)[..., None] * d[None]
    return np.linalg.norm(p - projection, axis=-1).min(axis=1).astype(np.float32)


def proximity(distance: np.ndarray, scale: float = 10.0) -> np.ndarray:
    output = np.zeros_like(distance, dtype=np.float32)
    valid = np.isfinite(distance)
    output[valid] = np.exp(-distance[valid] / scale)
    return output


def motion_features(
    xy: np.ndarray,
    speed: np.ndarray,
    yaw: np.ndarray,
    frame_index: np.ndarray,
    fps: int,
) -> np.ndarray:
    """Official PGP channels: x, y, speed, acceleration, yaw_rate."""
    acceleration = np.zeros(len(xy), dtype=np.float32)
    yaw_rate = np.zeros(len(xy), dtype=np.float32)
    for i in range(1, len(xy)):
        dt = max(1, int(frame_index[i] - frame_index[i - 1])) / float(fps)
        acceleration[i] = (speed[i] - speed[i - 1]) / dt
        yaw_rate[i] = float(wrap_angle(yaw[i] - yaw[i - 1])) / dt
    if len(xy) > 1:
        acceleration[0] = acceleration[1]
        yaw_rate[0] = yaw_rate[1]
    return np.stack([xy[:, 0], xy[:, 1], speed, acceleration, yaw_rate], axis=-1).astype(np.float32)


def workzone_geometry(
    sample: dict[str, Any],
    include_wz: bool,
    include_workers: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    boundary = None
    sign = None
    worker_points: list[np.ndarray] = []

    if include_wz and torch.is_tensor(sample.get("wz_feat")):
        wz = sample["wz_feat"].float().numpy()
        rows = wz[: min(4, len(wz))]
        rows = rows[(rows[:, 2] > 0.5) & np.isfinite(rows[:, :2]).all(axis=1)]
        corners = rows[:, :2]
        if len(corners) >= 3:
            center = corners.mean(axis=0)
            angle = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
            ordered = corners[np.argsort(angle)]
            boundary = np.concatenate([ordered, ordered[:1]], axis=0).astype(np.float32)
        if len(wz) > 4 and wz[4, 2] > 0.5 and np.isfinite(wz[4, :2]).all():
            sign = wz[4, :2].astype(np.float32)

    if include_workers and torch.is_tensor(sample.get("wz_worker_feat")):
        workers = sample["wz_worker_feat"].float().numpy()
        for worker in workers[:2]:
            if len(worker) >= 3 and worker[2] > 0.5 and np.isfinite(worker[:2]).all():
                worker_points.append(worker[:2].astype(np.float32))

    worker_array = np.stack(worker_points) if worker_points else np.zeros((0, 2), dtype=np.float32)
    return boundary, sign, worker_array


def semantic_node_features(
    points: np.ndarray,
    boundary: np.ndarray | None,
    sign: np.ndarray | None,
    workers: np.ndarray,
    driving: float,
    dead_end: bool,
) -> np.ndarray:
    feat = np.zeros((len(points), NODE_FEAT_SIZE), dtype=np.float32)
    feat[:, :2] = points
    feat[:, 2] = point_yaws(points)
    feat[:, 3] = driving
    feat[:, 4] = proximity(distance_to_polyline(points, boundary))
    if sign is not None:
        feat[:, 5] = proximity(np.linalg.norm(points - sign[None], axis=1))
    if len(workers):
        feat[:, 6] = proximity(np.linalg.norm(points[:, None] - workers[None], axis=-1).min(axis=1))
    feat[:, 7] = points_in_polygon(points, boundary)
    feat[:, 8] = float(dead_end)
    return feat


def angle_error(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def assign_node(
    nodes: list[np.ndarray],
    xy: np.ndarray,
    yaw: float,
    dist_thresh: float,
    yaw_thresh: float,
    multiple: bool = False,
) -> int | np.ndarray:
    distance: list[float] = []
    yaw_diff: list[float] = []
    for points in nodes:
        d = np.linalg.norm(points - xy[None], axis=1)
        idx = int(np.argmin(d))
        distance.append(float(d[idx]))
        yaw_diff.append(angle_error(float(point_yaws(points)[idx]), yaw))
    distance_array = np.asarray(distance)
    candidates = np.where((distance_array <= dist_thresh) & (np.asarray(yaw_diff) <= yaw_thresh))[0]
    if len(candidates) == 0:
        candidates = np.asarray([int(np.argmin(distance_array))], dtype=np.int64)
    if multiple:
        return candidates.astype(np.int64)
    return int(candidates[np.argmin(distance_array[candidates])])


class WorkZonePGPDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        *,
        fps: int,
        history_steps: int,
        future_steps: int,
        max_agents: int,
        max_lanes: int,
        max_source_points: int,
        polyline_resolution: float,
        polyline_length: int,
        max_nodes: int,
        max_nbrs: int,
        traversal_horizon: int,
        map_extent: tuple[float, float, float, float],
        agent_node_radius: float,
        proximal_distance: float,
        include_wz: bool,
        include_workers: bool,
        random_flips: bool,
        cache_dir: Path | None,
    ) -> None:
        self.paths = paths
        self.fps = fps
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.max_agents = max_agents
        self.max_lanes = max_lanes
        self.max_source_points = max_source_points
        self.polyline_resolution = polyline_resolution
        self.polyline_length = polyline_length
        self.max_nodes = max_nodes
        self.max_nbrs = max_nbrs
        self.traversal_horizon = traversal_horizon
        self.map_extent = map_extent
        self.agent_node_radius = agent_node_radius
        self.proximal_distance = proximal_distance
        self.include_wz = include_wz
        self.include_workers = include_workers
        self.random_flips = bool(random_flips)
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.paths)

    def target_history(self, sample: dict[str, Any]) -> torch.Tensor:
        ego = sample["ego_hist"].float().numpy()
        if ego.shape[0] != self.history_steps or ego.shape[1] < 6:
            raise ValueError(f"Unexpected ego_hist shape {ego.shape}")
        idx = np.arange(self.history_steps, dtype=np.int64)
        return torch.from_numpy(motion_features(ego[:, :2], ego[:, 5], ego[:, 4], idx, self.fps))

    def surrounding_agents(
        self,
        sample: dict[str, Any],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[np.ndarray],
    ]:
        vehicles = torch.zeros(
            self.max_agents,
            self.history_steps,
            AGENT_FEAT_SIZE,
        )

        vehicle_masks = torch.ones_like(
            vehicles
        )

        pedestrians = torch.zeros(
            1,
            self.history_steps,
            AGENT_FEAT_SIZE,
        )

        pedestrian_masks = torch.ones_like(
            pedestrians
        )

        current_positions: list[np.ndarray] = []

        if torch.is_tensor(
            sample.get("agent_hist")
        ):
            agents = (
                sample["agent_hist"]
                .float()
                .numpy()
            )

            masks = (
                sample["agent_mask"]
                .bool()
                .numpy()
            )

            # Match official PGP preprocessing: actors that never
            # enter the configured map extent are discarded before
            # enforcing the maximum surrounding-agent count.
            x_min, x_max, y_min, y_max = self.map_extent

            candidate_ids = np.where(
                masks[-1]
                & (masks.sum(axis=0) >= 2)
            )[0]

            eligible_list: list[int] = []

            for actor_id in candidate_ids:
                valid_xy = agents[
                    masks[:, actor_id],
                    actor_id,
                    :2,
                ]

                inside = (
                    (valid_xy[:, 0] >= x_min)
                    & (valid_xy[:, 0] <= x_max)
                    & (valid_xy[:, 1] >= y_min)
                    & (valid_xy[:, 1] <= y_max)
                )

                if inside.any():
                    eligible_list.append(
                        int(actor_id)
                    )

            eligible = np.asarray(
                eligible_list,
                dtype=np.int64,
            )

            if len(eligible) > self.max_agents:
                raise RuntimeError(
                    f"Eligible agents={len(eligible)} "
                    f"exceeds max_agents={self.max_agents}; "
                    "increase --max-agents so no agent is dropped."
                )

            if len(eligible):
                distance = np.linalg.norm(
                    agents[
                        -1,
                        eligible,
                        :2,
                    ],
                    axis=1,
                )

                eligible = eligible[
                    np.argsort(
                        distance,
                        kind="stable",
                    )
                ]

            for slot, old in enumerate(
                eligible
            ):
                valid_idx = np.where(
                    masks[:, old]
                )[0][
                    -self.history_steps:
                ]

                actor = agents[
                    valid_idx,
                    old,
                ]

                speed = (
                    actor[:, 5]
                    if actor.shape[1] > 5
                    else np.linalg.norm(
                        actor[:, 2:4],
                        axis=1,
                    )
                )

                feature = motion_features(
                    actor[:, :2],
                    speed,
                    actor[:, 4],
                    valid_idx,
                    self.fps,
                )

                count = len(feature)

                vehicles[
                    slot,
                    :count,
                ] = torch.from_numpy(
                    feature
                )

                vehicle_masks[
                    slot,
                    :count,
                ] = 0

                current_positions.append(
                    actor[
                        -1,
                        :2,
                    ].astype(np.float32)
                )

        return (
            vehicles,
            vehicle_masks,
            pedestrians,
            pedestrian_masks,
            current_positions,
        )


    def lane_candidates(
        self,
        sample: dict[str, Any],
    ) -> list[dict[str, Any]]:
        lane_feat = (
            sample["lane_feat"]
            .float()
            .numpy()
        )

        point_mask = (
            sample["lane_point_mask"]
            .bool()
            .numpy()
        )

        lane_mask = (
            sample["lane_mask"]
            .bool()
            .numpy()
        )

        lane_attr = sample.get(
            "lane_attr"
        )

        lane_attr = (
            lane_attr.float().numpy()
            if torch.is_tensor(lane_attr)
            else None
        )

        if (
            lane_feat.shape[0] > self.max_lanes
            and lane_mask[
                self.max_lanes:
            ].any()
        ):
            raise RuntimeError(
                "Valid lanes exist beyond "
                f"max_lanes={self.max_lanes}"
            )

        if (
            lane_feat.shape[1]
            > self.max_source_points
            and point_mask[
                :,
                self.max_source_points:,
            ].any()
        ):
            raise RuntimeError(
                "Valid lane points exist beyond "
                f"max_source_points="
                f"{self.max_source_points}"
            )

        x_min, x_max, y_min, y_max = (
            self.map_extent
        )

        candidates: list[
            dict[str, Any]
        ] = []

        uid = 0

        for lane_idx in range(
            min(
                self.max_lanes,
                lane_feat.shape[0],
            )
        ):
            if not bool(
                lane_mask[lane_idx]
            ):
                continue

            valid = point_mask[
                lane_idx,
                : min(
                    self.max_source_points,
                    lane_feat.shape[1],
                ),
            ]

            points = lane_feat[
                lane_idx,
                : len(valid),
                :2,
            ][valid]

            points = points[
                np.isfinite(points).all(
                    axis=1
                )
            ]

            if len(points) < 2:
                continue

            keep = np.ones(
                len(points),
                dtype=bool,
            )

            keep[1:] = (
                np.linalg.norm(
                    points[1:]
                    - points[:-1],
                    axis=1,
                )
                > 1e-6
            )

            points = points[keep]

            if len(points) < 2:
                continue

            driving = 0.0

            if (
                lane_attr is not None
                and lane_idx < len(lane_attr)
                and lane_attr.shape[1] > 5
            ):
                driving = float(
                    lane_attr[
                        lane_idx,
                        5,
                    ]
                )

            continuous_parts = split_gaps(
                points,
                2.0,
            )

            for (
                part_idx,
                continuous,
            ) in enumerate(
                continuous_parts
            ):
                sampled = resample(
                    continuous,
                    self.polyline_resolution,
                )

                lane_chunks = chunks(
                    sampled,
                    self.polyline_length,
                )

                for (
                    segment_idx,
                    segment,
                ) in enumerate(
                    lane_chunks
                ):
                    in_extent = (
                        (segment[:, 0] >= x_min)
                        & (segment[:, 0] <= x_max)
                        & (segment[:, 1] >= y_min)
                        & (segment[:, 1] <= y_max)
                    )

                    if not in_extent.any():
                        continue

                    candidates.append(
                        {
                            "uid": uid,
                            "lane_idx": lane_idx,
                            "part_idx": part_idx,
                            "segment_idx": segment_idx,
                            "points": segment.astype(
                                np.float32
                            ),
                            "driving": driving,
                            "distance": float(
                                np.linalg.norm(
                                    segment,
                                    axis=1,
                                ).min()
                            ),
                        }
                    )

                    uid += 1

        if not candidates:
            candidates = [
                {
                    "uid": 0,
                    "lane_idx": -1,
                    "part_idx": 0,
                    "segment_idx": 0,
                    "points": np.asarray(
                        [
                            [0.0, 0.0],
                            [1.0, 0.0],
                        ],
                        dtype=np.float32,
                    ),
                    "driving": 0.0,
                    "distance": 0.0,
                }
            ]

        candidates.sort(
            key=lambda item: (
                item["distance"],
                item["lane_idx"],
                item["part_idx"],
                item["segment_idx"],
            )
        )

        raw_count = len(candidates)

        if raw_count > self.max_nodes:
            raise RuntimeError(
                f"Graph nodes={raw_count} exceeds "
                f"max_nodes={self.max_nodes}; "
                "increase --max-nodes so no "
                "route node is dropped."
            )

        for node_id, node in enumerate(
            candidates
        ):
            node["node_id"] = node_id
            node[
                "raw_candidate_count"
            ] = raw_count

        return candidates

    @staticmethod
    def center(node: dict[str, Any]) -> np.ndarray:
        return node["points"].mean(axis=0)

    @staticmethod
    def heading(node: dict[str, Any]) -> float:
        yaw = point_yaws(node["points"])
        return float(math.atan2(float(np.sin(yaw).mean()), float(np.cos(yaw).mean())))

    @staticmethod
    def polyline_distance(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        return float(
            np.linalg.norm(
                first[:, None]
                - second[None],
                axis=-1,
            ).min()
        )

    @staticmethod
    def lane_starts_and_ends(
        node_ids: list[int],
        successor: set[tuple[int, int]],
    ) -> tuple[list[int], list[int]]:
        node_set = set(node_ids)

        starts = [
            node_id
            for node_id in node_ids
            if not any(
                source in node_set
                and destination == node_id
                for source, destination in successor
            )
        ]

        ends = [
            node_id
            for node_id in node_ids
            if not any(
                source == node_id
                and destination in node_set
                for source, destination in successor
            )
        ]

        return starts, ends

    def best_successor_pair(
        self,
        source: list[int],
        destination: list[int],
        nodes: list[dict[str, Any]],
    ) -> tuple[int, int] | None:
        if not source or not destination:
            return None
        pairs = [
            (
                float(np.linalg.norm(nodes[s]["points"][-1] - nodes[d]["points"][0])),
                s,
                d,
            )
            for s in source
            for d in destination
        ]
        _, s, d = min(pairs)
        return s, d

    def build_edges(
        self,
        sample: dict[str, Any],
        nodes: list[dict[str, Any]],
    ) -> tuple[
        set[tuple[int, int]],
        set[tuple[int, int]],
    ]:
        successor: set[
            tuple[int, int]
        ] = set()

        proximal: set[
            tuple[int, int]
        ] = set()

        by_lane: dict[
            int,
            list[int],
        ] = {}

        by_part: dict[
            tuple[int, int],
            list[int],
        ] = {}

        for node in nodes:
            node_id = int(
                node["node_id"]
            )

            lane_id = int(
                node["lane_idx"]
            )

            by_lane.setdefault(
                lane_id,
                [],
            ).append(node_id)

            by_part.setdefault(
                (
                    lane_id,
                    int(node["part_idx"]),
                ),
                [],
            ).append(node_id)

        for node_ids in by_lane.values():
            node_ids.sort(
                key=lambda node_id: (
                    nodes[node_id][
                        "part_idx"
                    ],
                    nodes[node_id][
                        "segment_idx"
                    ],
                )
            )

        # Connect consecutive pieces within each continuous
        # source-lane part.
        for node_ids in by_part.values():
            node_ids.sort(
                key=lambda node_id: nodes[
                    node_id
                ]["segment_idx"]
            )

            successor.update(
                zip(
                    node_ids[:-1],
                    node_ids[1:],
                )
            )

        edge_index = sample.get(
            "lane_edge_index"
        )

        edge_type = sample.get(
            "lane_edge_type"
        )

        edge_mask = sample.get(
            "lane_edge_mask"
        )

        if (
            torch.is_tensor(edge_index)
            and torch.is_tensor(edge_type)
        ):
            edge_index = edge_index.long()
            edge_type = edge_type.long()

            valid = (
                edge_mask.bool()
                if torch.is_tensor(
                    edge_mask
                )
                else torch.ones(
                    edge_index.shape[1],
                    dtype=torch.bool,
                )
            )

            for edge_idx in range(
                edge_index.shape[1]
            ):
                if not bool(
                    valid[edge_idx]
                ):
                    continue

                current_lane = int(
                    edge_index[
                        0,
                        edge_idx,
                    ]
                )

                related_lane = int(
                    edge_index[
                        1,
                        edge_idx,
                    ]
                )

                relation = int(
                    edge_type[edge_idx]
                )

                if relation not in {
                    RAW_SUCCESSOR,
                    RAW_PREDECESSOR,
                    RAW_LEFT,
                    RAW_RIGHT,
                }:
                    raise ValueError(
                        "Unmapped lane_edge_type="
                        f"{relation}"
                    )

                current = by_lane.get(
                    current_lane,
                    [],
                )

                related = by_lane.get(
                    related_lane,
                    [],
                )

                if (
                    not current
                    or not related
                ):
                    continue

                if relation in {
                    RAW_SUCCESSOR,
                    RAW_PREDECESSOR,
                }:
                    (
                        current_starts,
                        current_ends,
                    ) = self.lane_starts_and_ends(
                        current,
                        successor,
                    )

                    (
                        related_starts,
                        related_ends,
                    ) = self.lane_starts_and_ends(
                        related,
                        successor,
                    )

                    if (
                        relation
                        == RAW_SUCCESSOR
                    ):
                        pair = (
                            self.best_successor_pair(
                                current_ends,
                                related_starts,
                                nodes,
                            )
                        )
                    else:
                        pair = (
                            self.best_successor_pair(
                                related_ends,
                                current_starts,
                                nodes,
                            )
                        )

                    if pair is not None:
                        successor.add(pair)

                else:
                    # RAW_LEFT/RAW_RIGHT become undirected
                    # PGP proximal relations.
                    for source in current:
                        for destination in related:
                            if (
                                source
                                == destination
                            ):
                                continue

                            distance = (
                                self.polyline_distance(
                                    nodes[source][
                                        "points"
                                    ],
                                    nodes[destination][
                                        "points"
                                    ],
                                )
                            )

                            if (
                                distance
                                > self.proximal_distance
                            ):
                                continue

                            heading_difference = (
                                angle_error(
                                    self.heading(
                                        nodes[source]
                                    ),
                                    self.heading(
                                        nodes[
                                            destination
                                        ]
                                    ),
                                )
                            )

                            if (
                                heading_difference
                                > math.pi / 4
                            ):
                                continue

                            proximal.add(
                                tuple(
                                    sorted(
                                        (
                                            source,
                                            destination,
                                        )
                                    )
                                )
                            )

        # Released PGP also evaluates every nonsuccessor
        # node pair for a geometric proximal relationship.
        headings = [
            self.heading(node)
            for node in nodes
        ]

        for first in range(
            len(nodes)
        ):
            for second in range(
                first + 1,
                len(nodes),
            ):
                if (
                    (first, second)
                    in successor
                    or (second, first)
                    in successor
                ):
                    continue

                distance = (
                    self.polyline_distance(
                        nodes[first]["points"],
                        nodes[second]["points"],
                    )
                )

                if (
                    distance
                    > self.proximal_distance
                ):
                    continue

                if (
                    angle_error(
                        headings[first],
                        headings[second],
                    )
                    > math.pi / 4
                ):
                    continue

                proximal.add(
                    (
                        first,
                        second,
                    )
                )

        return successor, proximal

    def edge_tables(
        self,
        nodes: list[dict[str, Any]],
        successor: set[tuple[int, int]],
        proximal: set[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_next = torch.zeros(self.max_nodes, self.max_nbrs + 1, dtype=torch.long)
        edge_type = torch.zeros_like(s_next)

        # A valid terminal action on padded rows avoids all -inf log-softmax
        # rows; padded nodes are still masked from initialization and goals.
        for node_id in range(self.max_nodes):
            s_next[node_id, -1] = node_id + self.max_nodes
            edge_type[node_id, -1] = PGP_TERMINAL

        centers = [self.center(node) for node in nodes]
        for source in range(len(nodes)):
            succ = sorted(
                [d for s, d in successor if s == source],
                key=lambda d: float(np.linalg.norm(nodes[source]["points"][-1] - nodes[d]["points"][0])),
            )
            prox: list[int] = []
            for a, b in proximal:
                if a == source:
                    prox.append(b)
                elif b == source:
                    prox.append(a)
            prox = sorted(
                set(prox),
                key=lambda d: float(np.linalg.norm(centers[source] - centers[d])),
            )
            neighbors = [
                (d, PGP_SUCCESSOR)
                for d in succ
            ]

            neighbors.extend(
                (d, PGP_PROXIMAL)
                for d in prox
                if d not in succ
            )

            if len(neighbors) > self.max_nbrs:
                raise RuntimeError(
                    f"Node {source} has "
                    f"{len(neighbors)} neighbors, "
                    f"but max_nbrs="
                    f"{self.max_nbrs}; increase "
                    "--max-nbrs so no graph edge "
                    "is dropped."
                )

            for slot, (
                destination,
                relation,
            ) in enumerate(neighbors):
                s_next[source, slot] = destination
                edge_type[source, slot] = relation
        return s_next, edge_type

    def map_representation(
        self,
        sample: dict[str, Any],
    ) -> tuple[
        dict[str, torch.Tensor],
        list[np.ndarray],
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        boundary, sign, workers = workzone_geometry(sample, self.include_wz, self.include_workers)
        nodes = self.lane_candidates(sample)
        successor, proximal = self.build_edges(sample, nodes)
        s_next, edge_type = self.edge_tables(nodes, successor, proximal)

        lane_node_feats = torch.zeros(self.max_nodes, self.polyline_length, NODE_FEAT_SIZE)
        lane_node_masks = torch.ones(
            self.max_nodes,
            self.polyline_length,
            NODE_FEAT_SIZE,
            dtype=torch.bool,
        )
        node_points: list[np.ndarray] = []

        for node_id, node in enumerate(nodes):
            dead_end = not any(source == node_id for source, _ in successor)
            feature = semantic_node_features(
                node["points"],
                boundary,
                sign,
                workers,
                float(node["driving"]),
                dead_end,
            )
            count = min(len(feature), self.polyline_length)
            lane_node_feats[node_id, :count] = torch.from_numpy(feature[:count])
            lane_node_masks[node_id, :count] = False
            node_points.append(node["points"][:count].copy())

        return (
            {
                "lane_node_feats": lane_node_feats,
                "lane_node_masks": lane_node_masks,
                "s_next": s_next,
                "edge_type": edge_type,
            },
            node_points,
            s_next,
            edge_type,
            int(nodes[0]["raw_candidate_count"]),
        )

    def initial_node(self, nodes: list[np.ndarray]) -> torch.Tensor:
        assigned = assign_node(
            nodes,
            np.asarray([0.0, 0.0], dtype=np.float32),
            0.0,
            3.0,
            math.pi / 4,
            multiple=True,
        )
        assert isinstance(assigned, np.ndarray)
        output = torch.zeros(self.max_nodes)
        output[torch.from_numpy(assigned)] = 1.0 / len(assigned)
        return output

    def route_ground_truth(
        self,
        future: np.ndarray,
        nodes: list[np.ndarray],
        s_next: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        control = np.concatenate([np.zeros((1, 2), dtype=np.float32), future.astype(np.float32)])
        factor = max(
            1,
            int(round(20.0 / self.fps)),
        )
        given = np.arange(len(control), dtype=np.float32)
        query = np.linspace(0.0, len(control) - 1, (len(control) - 1) * factor + 1, dtype=np.float32)
        dense = np.stack([np.interp(query, given, control[:, d]) for d in range(2)], axis=-1).astype(np.float32)
        yaw = np.zeros(len(dense), dtype=np.float32)
        if len(dense) > 1:
            delta = dense[1:] - dense[:-1]
            yaw[1:] = np.arctan2(delta[:, 1], delta[:, 0])
            # Keep yaw[0] equal to zero because the current
            # WorkZone ego pose is heading-aligned.

        sequence = torch.zeros(self.traversal_horizon, dtype=torch.long)
        visited = torch.zeros_like(edge_type, dtype=torch.bool)
        current = int(assign_node(nodes, dense[0], float(yaw[0]), 5.0, math.pi / 3))
        sequence[0] = current
        step = 0
        x_min, x_max, y_min, y_max = self.map_extent

        padding = (
            self.polyline_length
            * self.polyline_resolution
            / 2.0
        )

        for pose_idx in range(
            1,
            len(dense),
        ):
            xy = dense[pose_idx]

            if not (
                x_min - padding
                <= xy[0]
                <= x_max + padding
                and y_min - padding
                <= xy[1]
                <= y_max + padding
            ):
                break
            if float(np.linalg.norm(nodes[current] - xy[None], axis=1).min()) < 1.5:
                continue
            assigned = int(assign_node(nodes, xy, float(yaw[pose_idx]), 5.0, math.pi / 3))
            if assigned == current:
                continue
            matches = torch.where((s_next[current] == assigned) & (edge_type[current] > 0))[0]
            if len(matches):
                visited[current, int(matches[0])] = True
            current = assigned
            if step < self.traversal_horizon - 1:
                step += 1
                sequence[step] = current

        if step + 1 < self.traversal_horizon:
            sequence[step + 1 :] = current + self.max_nodes
        visited[current, -1] = True
        return sequence, visited

    def agent_node_masks(
        self,
        nodes: list[np.ndarray],
        current_positions: list[np.ndarray],
    ) -> dict[str, torch.Tensor]:
        vehicle = torch.ones(
            self.max_nodes,
            self.max_agents,
            dtype=torch.bool,
        )

        pedestrian = torch.ones(
            self.max_nodes,
            1,
            dtype=torch.bool,
        )

        for node_id, points in enumerate(
            nodes
        ):
            for agent_id, xy in enumerate(
                current_positions
            ):
                distance = float(
                    np.linalg.norm(
                        points - xy[None],
                        axis=1,
                    ).min()
                )

                if (
                    distance
                    <= self.agent_node_radius
                ):
                    vehicle[
                        node_id,
                        agent_id,
                    ] = False

        return {
            "vehicles": vehicle,
            "pedestrians": pedestrian,
        }

    def build_item(self, index: int) -> dict[str, Any]:
        path = self.paths[index]
        sample = load_pt(path)
        future = sample["future_xy"].float()
        if tuple(future.shape) != (self.future_steps, 2):
            raise ValueError(f"{path.name}: unexpected future_xy {tuple(future.shape)}")

        vehicles, vehicle_masks, pedestrians, pedestrian_masks, current_positions = self.surrounding_agents(sample)
        map_rep, nodes, s_next, edge_type, raw_node_count = self.map_representation(sample)
        node_sequence, visited = self.route_ground_truth(future.numpy(), nodes, s_next, edge_type)

        return {
            "inputs": {
                "target_agent_representation": self.target_history(sample),
                "surrounding_agent_representation": {
                    "vehicles": vehicles,
                    "vehicle_masks": vehicle_masks,
                    "pedestrians": pedestrians,
                    "pedestrian_masks": pedestrian_masks,
                },
                "map_representation": map_rep,
                "agent_node_masks": self.agent_node_masks(nodes, current_positions),
                "init_node": self.initial_node(nodes),
                "node_seq_gt": node_sequence,
            },
            "ground_truth": {"traj": future, "evf_gt": visited},
            "adapter_meta": {
                "raw_node_count": int(raw_node_count),
                "retained_node_count": int(len(nodes)),
            },
            "scenario_id": scenario_id(path, self.fps),
        }

    @staticmethod
    def flip_horizontal(
        item: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Mirror left/right in the WorkZone frame.

        WorkZone uses +x forward and +y left, so
        the physical equivalent of PGP's original
        augmentation negates y, yaw and yaw-rate.
        """
        inputs = item["inputs"]

        target = inputs[
            "target_agent_representation"
        ].clone()

        target[:, 1] *= -1.0
        target[:, 4] *= -1.0

        inputs[
            "target_agent_representation"
        ] = target

        surrounding = inputs[
            "surrounding_agent_representation"
        ]

        for key in (
            "vehicles",
            "pedestrians",
        ):
            actor = surrounding[key].clone()

            actor[:, :, 1] *= -1.0
            actor[:, :, 4] *= -1.0

            surrounding[key] = actor

        lane = inputs[
            "map_representation"
        ]["lane_node_feats"].clone()

        lane[:, :, 1] *= -1.0
        lane[:, :, 2] *= -1.0

        inputs[
            "map_representation"
        ]["lane_node_feats"] = lane

        trajectory = item[
            "ground_truth"
        ]["traj"].clone()

        trajectory[:, 1] *= -1.0

        item[
            "ground_truth"
        ]["traj"] = trajectory

        return item

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, Any]:
        if self.cache_dir is None:
            item = self.build_item(
                index
            )
        else:
            cache_path = (
                self.cache_dir
                / cache_file_name(
                    self.paths[index],
                    self.fps,
                )
            )

            if cache_path.is_file():
                item = load_pt(
                    cache_path
                )
            else:
                item = self.build_item(
                    index
                )

                temporary = (
                    cache_path
                    .with_suffix(".tmp")
                )

                torch.save(
                    item,
                    temporary,
                )

                temporary.replace(
                    cache_path
                )

        if (
            self.random_flips
            and bool(
                torch.randint(
                    2,
                    (1,),
                ).item()
            )
        ):
            item = self.flip_horizontal(
                item
            )

        return item

class WorkZonePGPEncoder(
    OfficialPGPEncoder
):
    """
    Official PGP encoder with CUDA-safe graph indices
    and zero contribution for lane nodes with no nearby
    real surrounding agents.
    """

    def forward(
        self,
        inputs: dict[str, Any],
    ) -> dict[str, Any]:
        target = inputs[
            "target_agent_representation"
        ]

        target = self.leaky_relu(
            self.target_agent_emb(target)
        )

        _, target = self.target_agent_enc(
            target
        )

        target = target.squeeze(0)

        lane_feats = inputs[
            "map_representation"
        ]["lane_node_feats"]

        lane_masks = inputs[
            "map_representation"
        ]["lane_node_masks"].float()

        lane = self.variable_size_gru_encode(
            self.leaky_relu(
                self.node_emb(lane_feats)
            ),
            lane_masks,
            self.node_encoder,
        )

        vehicles = inputs[
            "surrounding_agent_representation"
        ]["vehicles"]

        vehicle_masks = inputs[
            "surrounding_agent_representation"
        ]["vehicle_masks"].float()

        vehicles = torch.cat(
            (
                vehicles,
                torch.zeros_like(
                    vehicles[..., :1]
                ),
            ),
            dim=-1,
        )

        vehicles = (
            self.variable_size_gru_encode(
                self.leaky_relu(
                    self.nbr_emb(vehicles)
                ),
                vehicle_masks,
                self.nbr_enc,
            )
        )

        pedestrians = inputs[
            "surrounding_agent_representation"
        ]["pedestrians"]

        pedestrian_masks = inputs[
            "surrounding_agent_representation"
        ]["pedestrian_masks"].float()

        pedestrians = torch.cat(
            (
                pedestrians,
                torch.ones_like(
                    pedestrians[..., :1]
                ),
            ),
            dim=-1,
        )

        pedestrians = (
            self.variable_size_gru_encode(
                self.leaky_relu(
                    self.nbr_emb(
                        pedestrians
                    )
                ),
                pedestrian_masks,
                self.nbr_enc,
            )
        )

        neighbors = torch.cat(
            (
                vehicles,
                pedestrians,
            ),
            dim=1,
        )

        queries = self.query_emb(
            lane
        ).permute(1, 0, 2)

        keys = self.key_emb(
            neighbors
        ).permute(1, 0, 2)

        values = self.val_emb(
            neighbors
        ).permute(1, 0, 2)

        mask = torch.cat(
            (
                inputs[
                    "agent_node_masks"
                ]["vehicles"],
                inputs[
                    "agent_node_masks"
                ]["pedestrians"],
            ),
            dim=2,
        ).bool()

        all_masked = mask.all(
            dim=-1
        )

        safe_mask = mask.clone()

        batch_id, node_id = (
            all_masked.nonzero(
                as_tuple=True
            )
        )

        if len(batch_id):
            safe_mask[
                batch_id,
                node_id,
                0,
            ] = False

        attended, _ = self.a_n_att(
            queries,
            keys,
            values,
            attn_mask=safe_mask,
        )

        attended = attended.permute(
            1,
            0,
            2,
        )

        # Remove the temporary safe-key contribution.
        attended = attended.masked_fill(
            all_masked.unsqueeze(-1),
            0.0,
        )

        lane = self.leaky_relu(
            self.mix(
                torch.cat(
                    (
                        lane,
                        attended,
                    ),
                    dim=2,
                )
            )
        )

        adjacency = self.build_adj_mat(
            inputs[
                "map_representation"
            ]["s_next"],
            inputs[
                "map_representation"
            ]["edge_type"],
        )

        for gat_layer in self.gat:
            lane = (
                lane
                + gat_layer(
                    lane,
                    adjacency,
                )
            )

        node_masks = ~lane_masks[
            :,
            :,
            :,
            0,
        ].bool()

        node_masks = (
            ~node_masks.any(dim=2)
        ).float()

        output: dict[str, Any] = {
            "target_agent_encoding": target,
            "context_encoding": {
                "combined": lane,
                "combined_masks": node_masks,
                "map": None,
                "vehicles": None,
                "pedestrians": None,
                "map_masks": None,
                "vehicle_masks": None,
                "pedestrian_masks": None,
            },
        }

        if "init_node" in inputs:
            output["init_node"] = (
                inputs["init_node"]
            )

            output["node_seq_gt"] = (
                inputs["node_seq_gt"]
            )

            output["s_next"] = inputs[
                "map_representation"
            ]["s_next"]

            output["edge_type"] = inputs[
                "map_representation"
            ]["edge_type"]

        return output

    @staticmethod
    def build_adj_mat(
        s_next: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        device = s_next.device

        batch, nodes, edges = (
            s_next.shape
        )

        adjacency = torch.eye(
            nodes,
            dtype=torch.bool,
            device=device,
        )[None].repeat(
            batch,
            1,
            1,
        )

        safe_next = s_next.clone()

        dummy = torch.arange(
            nodes,
            device=device,
        ).view(
            1,
            nodes,
            1,
        ).repeat(
            batch,
            1,
            edges,
        )

        safe_next[
            edge_type == 0
        ] = dummy[
            edge_type == 0
        ]

        batch_idx = torch.arange(
            batch,
            device=device,
        ).view(
            batch,
            1,
            1,
        ).repeat(
            1,
            nodes,
            edges,
        )

        source_idx = torch.arange(
            nodes,
            device=device,
        ).view(
            1,
            nodes,
            1,
        ).repeat(
            batch,
            1,
            edges,
        )

        adjacency[
            batch_idx[:, :, :-1],
            source_idx[:, :, :-1],
            safe_next[
                :,
                :,
                :-1,
            ].long(),
        ] = True

        return (
            adjacency
            | adjacency.transpose(
                1,
                2,
            )
        )

class WorkZonePGP(OfficialPGP):
    """Official route-policy aggregator with modern-PyTorch device fixes."""

    def aggregate(
        self,
        sampled_traversals: torch.Tensor,
        node_encodings: torch.Tensor,
        target_agent_encoding: torch.Tensor,
    ) -> torch.Tensor:
        device = node_encodings.device
        batch_size, max_nodes, _ = node_encodings.shape

        unique = [torch.unique(item, dim=0, return_counts=True) for item in sampled_traversals]
        traversals = torch.cat([item[0] for item in unique], dim=0)
        counts = torch.cat([item[1] for item in unique], dim=0)
        batch_ids = torch.cat(
            [
                torch.full((len(item[1]),), batch_id, dtype=torch.long, device=device)
                for batch_id, item in enumerate(unique)
            ],
            dim=0,
        )
        batch_matrix = batch_ids[:, None].repeat(1, self.horizon)

        node_with_goals = torch.cat([node_encodings, torch.zeros_like(node_encodings)], dim=1)
        selected = node_with_goals[batch_matrix, traversals]
        selected = selected + self.pos_enc(torch.zeros_like(selected))

        target = target_agent_encoding[batch_ids]
        query = self.query_emb(target).unsqueeze(0)
        keys = self.key_emb(selected).permute(1, 0, 2)
        values = self.val_emb(selected).permute(1, 0, 2)
        attended, _ = self.mha(
            query,
            keys,
            values,
            key_padding_mask=traversals >= max_nodes,
        )
        attended = attended.squeeze(0).repeat_interleave(counts, dim=0)
        attended = attended.view(batch_size, self.num_samples, -1)
        repeated_target = target_agent_encoding[:, None].repeat(1, self.num_samples, 1)
        return torch.cat([repeated_target, attended], dim=-1)

    def sample_policy(
        self,
        pi: torch.Tensor,
        s_next: torch.Tensor,
        init_node: torch.Tensor,
    ) -> torch.Tensor:
        device = pi.device
        batch_size, max_nodes, _ = pi.shape
        batch_ids = torch.arange(batch_size, device=device)[:, None].repeat(1, self.num_samples).reshape(-1)
        sampled = torch.zeros(
            batch_size,
            self.num_samples,
            self.horizon,
            dtype=torch.long,
            device=device,
        )

        pi_dummy = torch.zeros_like(pi)
        pi_dummy[:, :, -1] = 1
        next_dummy = torch.zeros_like(s_next)
        next_dummy[:, :, -1] = (
            max_nodes + torch.arange(max_nodes, device=device)
        )[None].repeat(batch_size, 1)

        pi_extended = torch.cat([pi, pi_dummy], dim=1)
        next_extended = torch.cat([s_next, next_dummy], dim=1)

        state = Categorical(
            init_node[:, None].repeat(1, self.num_samples, 1).reshape(-1, max_nodes)
        ).sample()
        sampled[:, :, 0] = state.view(batch_size, self.num_samples)

        for step in range(1, self.horizon):
            action = Categorical(pi_extended[batch_ids, state]).sample()
            state = next_extended[batch_ids, state, action].long()
            sampled[:, :, step] = state.view(batch_size, self.num_samples)
        return sampled

    def compute_policy(
        self,
        target_agent_encoding: torch.Tensor,
        node_encodings: torch.Tensor,
        node_masks: torch.Tensor,
        s_next: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        device = node_encodings.device
        batch_size, max_nodes, node_size = node_encodings.shape
        max_nbrs = s_next.shape[2] - 1
        target_size = target_agent_encoding.shape[1]

        source = node_encodings[:, :, None].repeat(1, 1, max_nbrs, 1)
        destination_ids = s_next[:, :, :-1].reshape(batch_size, -1).long()
        batch_ids = torch.arange(batch_size, device=device)[:, None].repeat(1, max_nodes * max_nbrs)
        destination = node_encodings[batch_ids, destination_ids].reshape(
            batch_size,
            max_nodes,
            max_nbrs,
            node_size,
        )
        target = target_agent_encoding[:, None, None].repeat(1, max_nodes, max_nbrs, 1)
        edge_encoding = torch.stack(
            [
                (edge_type[:, :, :-1] == PGP_SUCCESSOR).float(),
                (edge_type[:, :, :-1] == PGP_PROXIMAL).float(),
            ],
            dim=-1,
        )

        combined = torch.cat([target, source, destination, edge_encoding], dim=-1)
        goal_combined = torch.cat([target[:, :, 0], source[:, :, 0]], dim=-1)

        edge_valid = edge_encoding.sum(dim=-1, keepdim=True).bool()
        node_valid = ~node_masks[:, :, None].bool()

        edge_rows = torch.masked_select(combined, edge_valid).reshape(
            -1,
            target_size + 2 * node_size + 2,
        )
        goal_rows = torch.masked_select(goal_combined, node_valid).reshape(
            -1,
            target_size + node_size,
        )

        edge_scores_rows = self.pi_op(
            self.leaky_relu(self.pi_h2(self.leaky_relu(self.pi_h1(edge_rows))))
        )
        edge_scores = torch.zeros_like(edge_valid, dtype=node_encodings.dtype)
        edge_scores = edge_scores.masked_scatter(edge_valid, edge_scores_rows).squeeze(-1)

        goal_scores_rows = self.pi_op_goal(
            self.leaky_relu(self.pi_h2_goal(self.leaky_relu(self.pi_h1_goal(goal_rows))))
        )
        goal_scores = torch.zeros_like(node_valid, dtype=node_encodings.dtype)
        goal_scores = goal_scores.masked_scatter(node_valid, goal_scores_rows)

        logits = torch.cat([edge_scores, goal_scores], dim=-1)
        logits = logits.masked_fill(edge_type == 0, -torch.inf)
        return F.log_softmax(logits, dim=-1)


def ward_cluster_ranks(
    counts: np.ndarray,
    centers: np.ndarray,
) -> np.ndarray:
    counts = counts.astype(
        np.float64,
        copy=True,
    )

    centers = centers.astype(
        np.float64,
        copy=True,
    )

    ids = np.arange(
        len(counts)
    )

    ranks = np.ones(
        len(counts),
        dtype=np.float32,
    )

    for rank in range(
        len(counts),
        0,
        -1,
    ):
        if len(counts) == 1:
            ranks[ids[0]] = rank
            break

        distance = np.linalg.norm(
            centers[:, None]
            - centers[None],
            axis=-1,
        )

        first_count = np.repeat(
            counts[None],
            len(counts),
            axis=0,
        )

        second_count = (
            first_count.T
        )

        distance *= (
            first_count
            * second_count
            / np.maximum(
                first_count
                + second_count,
                1e-12,
            )
        )

        np.fill_diagonal(
            distance,
            np.inf,
        )

        first, second = (
            np.unravel_index(
                int(
                    np.argmin(distance)
                ),
                distance.shape,
            )
        )

        if (
            counts[first]
            <= counts[second]
        ):
            selected = first
            retained = second
        else:
            selected = second
            retained = first

        ranks[
            ids[selected]
        ] = rank

        total = (
            counts[retained]
            + counts[selected]
        )

        centers[retained] = (
            counts[retained]
            * centers[retained]
            + counts[selected]
            * centers[selected]
        ) / total

        counts[retained] = total

        counts = np.delete(
            counts,
            selected,
            axis=0,
        )

        centers = np.delete(
            centers,
            selected,
            axis=0,
        )

        ids = np.delete(
            ids,
            selected,
            axis=0,
        )

    return ranks


def _fit_cluster(
    sample: np.ndarray,
    k: int,
    iterations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = KMeans(
        n_clusters=k,
        n_init=1,
        max_iter=iterations,
        init="random",
        random_state=int(seed),
    ).fit(sample)

    labels = model.labels_.astype(
        np.int64
    )

    counts = np.bincount(
        labels,
        minlength=k,
    ).astype(np.float32)

    ranks = ward_cluster_ranks(
        counts,
        model.cluster_centers_,
    )

    return labels, counts, ranks


def official_cluster(
    trajectories: torch.Tensor,
    num_clusters: int,
    max_iterations: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    batch, samples, horizon, dimensions = (
        trajectories.shape
    )

    reduced = (
        trajectories[
            :,
            :,
            0::3,
        ]
        .detach()
        .cpu()
        .numpy()
        .reshape(
            batch,
            samples,
            -1,
        )
    )

    seeds = np.random.randint(
        0,
        np.iinfo(np.int32).max,
        size=batch,
        dtype=np.int64,
    )

    workers = max(
        1,
        min(
            int(
                os.environ.get(
                    "PGP_CLUSTER_WORKERS",
                    "8",
                )
            ),
            batch,
        ),
    )

    arguments = [
        (
            reduced[index],
            num_clusters,
            max_iterations,
            int(seeds[index]),
        )
        for index in range(batch)
    ]

    with threadpool_limits(
        limits=1
    ):
        if workers == 1:
            results = [
                _fit_cluster(*item)
                for item in arguments
            ]
        else:
            with ThreadPoolExecutor(
                max_workers=workers
            ) as pool:
                results = list(
                    pool.map(
                        lambda item: _fit_cluster(
                            *item
                        ),
                        arguments,
                    )
                )

    labels = torch.as_tensor(
        np.stack(
            [
                item[0]
                for item in results
            ]
        ),
        device=trajectories.device,
        dtype=torch.long,
    )

    counts = torch.as_tensor(
        np.stack(
            [
                item[1]
                for item in results
            ]
        ),
        device=trajectories.device,
        dtype=trajectories.dtype,
    )

    ranks = torch.as_tensor(
        np.stack(
            [
                item[2]
                for item in results
            ]
        ),
        device=trajectories.device,
        dtype=trajectories.dtype,
    )

    sums = torch.zeros(
        batch,
        num_clusters,
        horizon,
        dimensions,
        device=trajectories.device,
        dtype=trajectories.dtype,
    )

    sums.scatter_add_(
        1,
        labels[
            :,
            :,
            None,
            None,
        ].expand(
            batch,
            samples,
            horizon,
            dimensions,
        ),
        trajectories,
    )

    clustered = (
        sums
        / counts[
            :,
            :,
            None,
            None,
        ]
    )

    scores = 1.0 / ranks

    scores = (
        scores
        / scores.sum(
            dim=1,
            keepdim=True,
        )
    )

    return clustered, scores


class WorkZoneLVM(nn.Module):
    def __init__(
        self,
        num_samples: int,
        output_steps: int,
        hidden_size: int,
        encoding_size: int,
        latent_dim: int,
        num_clusters: int,
        kmeans_iterations: int,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.output_steps = output_steps
        self.latent_dim = latent_dim
        self.num_clusters = num_clusters
        self.kmeans_iterations = kmeans_iterations
        self.hidden = nn.Linear(encoding_size + latent_dim, hidden_size)
        self.output = nn.Linear(hidden_size, output_steps * 2)
        self.activation = nn.LeakyReLU()

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        aggregated = inputs["agg_encoding"]
        if aggregated.ndim != 3 or aggregated.shape[1] != self.num_samples:
            raise ValueError(f"Unexpected agg_encoding shape {tuple(aggregated.shape)}")
        latent = torch.randn(
            aggregated.shape[0],
            self.num_samples,
            self.latent_dim,
            device=aggregated.device,
            dtype=aggregated.dtype,
        )
        sampled = self.output(
            self.activation(self.hidden(torch.cat([aggregated, latent], dim=-1)))
        ).reshape(aggregated.shape[0], self.num_samples, self.output_steps, 2)
        trajectory, probability = official_cluster(
            sampled,
            self.num_clusters,
            self.kmeans_iterations,
        )
        output = {"traj": trajectory, "probs": probability}
        output.update({key: value for key, value in inputs.items() if key != "agg_encoding"})
        return output


def to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def compute_losses(
    output: dict[str, torch.Tensor],
    ground_truth: dict[str, torch.Tensor],
    route_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = ground_truth["traj"]
    distance = torch.linalg.vector_norm(output["traj"] - target[:, None], dim=-1)
    trajectory_loss = distance.mean(dim=-1).min(dim=1).values.mean()
    route_loss = -output["pi"][ground_truth["evf_gt"].bool()].sum() / target.shape[0]
    loss = trajectory_loss + route_weight * route_loss
    return loss, {
        "loss": float(loss.detach()),
        "trajectory_loss": float(trajectory_loss.detach()),
        "route_loss": float(route_loss.detach()),
    }


def sample_metrics(
    prediction: torch.Tensor,
    probability: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    distance = torch.linalg.vector_norm(prediction - target[:, None], dim=-1)
    ade = distance.mean(dim=-1)
    fde = distance[:, :, -1]
    min_ade, ade_idx = ade.min(dim=1)
    min_fde, fde_idx = fde.min(dim=1)
    batch_idx = torch.arange(len(target), device=target.device)
    top_idx = probability.argmax(dim=1)
    return {
        "minADE6": min_ade,
        "minFDE6": min_fde,
        "FDE_at_minADE6": fde[batch_idx, ade_idx],
        "ADE_at_minFDE6": ade[batch_idx, fde_idx],
        "MR6": (min_fde > 2.0).float(),
        "top1ADE": ade[batch_idx, top_idx],
        "top1FDE": fde[batch_idx, top_idx],
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    eval_seed: int,
    output_dir: Path | None = None,
    split: str | None = None,
) -> dict[str, float | int]:
    model.eval()

    accum: dict[
        str,
        list[torch.Tensor],
    ] = {}

    rows: list[
        dict[str, Any]
    ] = []

    dump: list[
        dict[str, Any]
    ] = []

    numpy_state = (
        np.random.get_state()
    )

    np.random.seed(
        eval_seed
    )

    cuda_devices = (
        [device.index or 0]
        if device.type == "cuda"
        else []
    )

    try:
        with torch.random.fork_rng(
            devices=cuda_devices
        ):
            torch.manual_seed(
                eval_seed
            )

            if device.type == "cuda":
                torch.cuda.manual_seed_all(
                    eval_seed
                )

            for batch_idx, batch in enumerate(
                loader,
                start=1,
            ):
                ids = list(
                    batch["scenario_id"]
                )

                inputs = to_device(
                    batch["inputs"],
                    device,
                )

                ground_truth = to_device(
                    batch["ground_truth"],
                    device,
                )

                output = model(inputs)

                values = sample_metrics(
                    output["traj"],
                    output["probs"],
                    ground_truth["traj"],
                )

                for key, value in values.items():
                    accum.setdefault(
                        key,
                        [],
                    ).append(
                        value.detach().cpu()
                    )

                if (
                    output_dir is not None
                    and split is not None
                ):
                    for index, sample_id_value in enumerate(
                        ids
                    ):
                        row = {
                            "sample_id": str(
                                sample_id_value
                            )
                        }

                        row.update(
                            {
                                key: float(
                                    value[index]
                                )
                                for key, value
                                in values.items()
                            }
                        )

                        rows.append(row)

                        dump.append(
                            {
                                "sample_id": str(
                                    sample_id_value
                                ),
                                "predictions": (
                                    output["traj"][
                                        index
                                    ]
                                    .detach()
                                    .cpu()
                                ),
                                "probabilities": (
                                    output["probs"][
                                        index
                                    ]
                                    .detach()
                                    .cpu()
                                ),
                                "target": (
                                    ground_truth[
                                        "traj"
                                    ][index]
                                    .detach()
                                    .cpu()
                                ),
                            }
                        )

                if (
                    batch_idx == 1
                    or batch_idx % 25 == 0
                    or batch_idx == len(loader)
                ):
                    print(
                        f"[eval "
                        f"{split or 'val'}] "
                        f"{batch_idx}/"
                        f"{len(loader)}",
                        flush=True,
                    )
    finally:
        np.random.set_state(
            numpy_state
        )

    all_values = {
        key: torch.cat(parts)
        for key, parts
        in accum.items()
    }

    metrics: dict[
        str,
        float | int,
    ] = {
        key: float(value.mean())
        for key, value
        in all_values.items()
    }

    metrics["P90_minADE6"] = float(
        torch.quantile(
            all_values["minADE6"],
            0.90,
        )
    )

    metrics["P95_minADE6"] = float(
        torch.quantile(
            all_values["minADE6"],
            0.95,
        )
    )

    metrics["P90_minFDE6"] = float(
        torch.quantile(
            all_values["minFDE6"],
            0.90,
        )
    )

    metrics["P95_minFDE6"] = float(
        torch.quantile(
            all_values["minFDE6"],
            0.95,
        )
    )

    metrics["num_samples"] = int(
        all_values[
            "minADE6"
        ].numel()
    )

    if (
        output_dir is not None
        and split is not None
    ):
        (
            output_dir
            / f"metrics_{split}.json"
        ).write_text(
            json.dumps(
                metrics,
                indent=2,
            ),
            encoding="utf-8",
        )

        with (
            output_dir
            / f"per_sample_{split}.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(
                    rows[0].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(rows)

        torch.save(
            dump,
            output_dir
            / f"predictions_{split}.pt",
        )

    return metrics

def warm_cache(
    dataset: WorkZonePGPDataset,
    name: str,
    num_workers: int,
) -> None:
    """Materialize deterministic, unaugmented tensors."""

    if dataset.cache_dir is not None:
        expected = {
            cache_file_name(
                path,
                dataset.fps,
            )
            for path in dataset.paths
        }

        existing = {
            path.name
            for path in dataset.cache_dir.glob(
                "*.pt"
            )
        }

        if expected.issubset(
            existing
        ):
            print(
                f"[cache {name}] ready "
                f"{len(expected)}/"
                f"{len(dataset)}"
            )
            return

    original_random_flips = (
        dataset.random_flips
    )

    dataset.random_flips = False

    try:
        start = time.time()

        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=(
                num_workers > 0
            ),
        )

        raw_counts: list[int] = []

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):
            raw_count = int(
                batch[
                    "adapter_meta"
                ][
                    "raw_node_count"
                ][0]
            )

            raw_counts.append(
                raw_count
            )

            if (
                batch_index == 1
                or batch_index % 500 == 0
                or batch_index == len(loader)
            ):
                print(
                    f"[cache {name}] "
                    f"{batch_index}/"
                    f"{len(loader)}",
                    flush=True,
                )

        counts = np.asarray(
            raw_counts,
            dtype=np.int64,
        )

        print(
            f"[cache {name}] hours="
            f"{(time.time() - start) / 3600.0:.3f} "
            f"nodes median="
            f"{float(np.median(counts)):.1f} "
            f"p95="
            f"{float(np.quantile(counts, 0.95)):.1f} "
            f"max={int(counts.max())}"
        )

    finally:
        dataset.random_flips = (
            original_random_flips
        )

def build_model(args: argparse.Namespace) -> PredictionModel:
    encoder = WorkZonePGPEncoder(
        {
            "target_agent_feat_size": AGENT_FEAT_SIZE,
            "target_agent_emb_size": 16,
            "target_agent_enc_size": 32,
            "node_feat_size": NODE_FEAT_SIZE,
            "node_emb_size": 16,
            "node_enc_size": 32,
            "nbr_feat_size": AGENT_FEAT_SIZE,
            "nbr_emb_size": 16,
            "nbr_enc_size": 32,
            "num_gat_layers": 2,
        }
    )
    aggregator = WorkZonePGP(
        {
            "pre_train": False,
            "target_agent_enc_size": 32,
            "node_enc_size": 32,
            "pi_h1_size": 32,
            "pi_h2_size": 32,
            "horizon": args.traversal_horizon,
            "num_samples": args.num_samples,
            "emb_size": 128,
            "num_heads": 32,
        }
    )
    decoder = WorkZoneLVM(
        num_samples=args.num_samples,
        output_steps=args.future_steps,
        hidden_size=128,
        encoding_size=160,
        latent_dim=5,
        num_clusters=args.num_modes,
        kmeans_iterations=args.kmeans_iterations,
    )
    return PredictionModel(encoder, aggregator, decoder)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Official PGP adapted to the WorkZone benchmark")
    p.add_argument("--data-roots", required=True)
    p.add_argument("--run-tag", required=True)
    p.add_argument("--output-root", type=Path, default=ROOT / "output" / "workzone_pgp")
    p.add_argument(
        "--cache-root",
        type=Path,
        default=ROOT / "data" / "workzone_pgp_cache",
    )
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--skip-cache-warmup", action="store_true")
    p.add_argument("--preprocess-only", action="store_true")

    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--history-steps", type=int, default=10)
    p.add_argument("--future-steps", type=int, default=25)

    p.add_argument("--max-agents", type=int, default=20)
    p.add_argument("--max-lanes", type=int, default=74)
    p.add_argument("--max-source-points", type=int, default=234)
    p.add_argument("--polyline-resolution", type=float, default=1.0)
    p.add_argument("--polyline-length", type=int, default=20)
    p.add_argument("--max-nodes", type=int, default=128)
    p.add_argument("--max-nbrs", type=int, default=8)
    p.add_argument("--traversal-horizon", type=int, default=15)
    p.add_argument(
        "--map-extent",
        type=float,
        nargs=4,
        default=(-20.0, 80.0, -50.0, 50.0),
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
    )
    p.add_argument("--agent-node-radius", type=float, default=10.0)
    p.add_argument("--proximal-distance", type=float, default=4.0)

    p.add_argument("--num-samples", type=int, default=1000)
    p.add_argument("--num-modes", type=int, default=6)
    p.add_argument(
        "--kmeans-iterations",
        type=int,
        default=100,
    )

    # Released PGP training schedule.
    p.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--scheduler-step", type=int, default=10)
    p.add_argument("--scheduler-gamma", type=float, default=0.5)
    p.add_argument("--route-loss-weight", type=float, default=0.5)
    p.add_argument("--gradient-clip", type=float, default=10.0)

    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--eval-seed", type=int, default=12345)
    p.add_argument("--no-wz-map", action="store_true")
    p.add_argument("--no-worker-map", action="store_true")

    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--limit-test", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume-ckpt", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = make_parser().parse_args()

    if not args.preprocess_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    if (args.fps, args.history_steps, args.future_steps) != (5, 10, 25):
        raise ValueError("This benchmark is fixed to 5 Hz, 10 history steps, and 25 future steps")
    if args.num_modes != 6:
        raise ValueError("Use --num-modes 6 for direct comparison")
    if args.num_samples < args.num_modes:
        raise ValueError("num_samples must be >= num_modes")
    if args.grad_accum <= 0:
        raise ValueError("grad_accum must be positive")

    seed_all(args.seed)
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
        args.num_samples = min(args.num_samples, 128)

    ids = [scenario_id(path, args.fps) for path in train_paths + val_paths + test_paths]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate scenario IDs across roots or splits")

    output_dir = args.output_root / args.run_tag
    if args.resume_ckpt is None:
        if output_dir.exists():
            if args.overwrite:
                shutil.rmtree(output_dir)
            else:
                raise RuntimeError(f"Output exists: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=False)
    elif not output_dir.is_dir():
        raise FileNotFoundError(f"Resume output directory not found: {output_dir}")

    roots_tag = "__".join(root.name for root in roots)
    cache_tag = (
        f"{CACHE_VERSION}_"
        f"{roots_tag}_"
        f"h{args.history_steps}_"
        f"f{args.future_steps}_"
        f"agents{args.max_agents}_"
        f"lanes{args.max_lanes}_"
        f"src{args.max_source_points}_"
        f"nodes{args.max_nodes}_"
        f"nbrs{args.max_nbrs}_"
        f"plen{args.polyline_length}_"
        f"pres{args.polyline_resolution:g}_"
        f"prox{args.proximal_distance:g}_"
        f"anr{args.agent_node_radius:g}_"
        f"extent"
        f"{'_'.join(f'{value:g}' for value in args.map_extent)}_"
        f"wz{int(not args.no_wz_map)}_"
        f"workers{int(not args.no_worker_map)}"
    )

    cache_base = args.cache_root / cache_tag
    if args.rebuild_cache and cache_base.exists():
        shutil.rmtree(cache_base)

    dataset_kwargs = {
        "fps": args.fps,
        "history_steps": args.history_steps,
        "future_steps": args.future_steps,
        "max_agents": args.max_agents,
        "max_lanes": args.max_lanes,
        "max_source_points": args.max_source_points,
        "polyline_resolution": args.polyline_resolution,
        "polyline_length": args.polyline_length,
        "max_nodes": args.max_nodes,
        "max_nbrs": args.max_nbrs,
        "traversal_horizon": args.traversal_horizon,
        "map_extent": tuple(args.map_extent),
        "agent_node_radius": args.agent_node_radius,
        "proximal_distance": args.proximal_distance,
        "include_wz": not args.no_wz_map,
        "include_workers": not args.no_worker_map,
    }

    train_ds = WorkZonePGPDataset(
        train_paths,
        random_flips=True,
        cache_dir=cache_base / "train",
        **dataset_kwargs,
    )

    val_ds = WorkZonePGPDataset(
        val_paths,
        random_flips=False,
        cache_dir=cache_base / "val",
        **dataset_kwargs,
    )

    test_ds = WorkZonePGPDataset(
        test_paths,
        random_flips=False,
        cache_dir=cache_base / "test",
        **dataset_kwargs,
    )

    if not args.skip_cache_warmup or args.preprocess_only:
        warm_cache(train_ds, "train", args.num_workers)
        warm_cache(val_ds, "val", args.num_workers)
        warm_cache(test_ds, "test", args.num_workers)
    if args.preprocess_only:
        print(f"[cache ready] {cache_base}")
        return

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        **loader_common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_common,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_common,
    )

    first = val_ds[0]
    first_map = first["inputs"]["map_representation"]
    valid_nodes = (~first_map["lane_node_masks"][:, :, 0].bool()).any(dim=1)
    semantic = first_map["lane_node_feats"][valid_nodes, :, 4:8]
    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"[effective batch] {args.batch_size} x {args.grad_accum} = {args.batch_size * args.grad_accum}")
    print(f"[context] wz={not args.no_wz_map} workers={not args.no_worker_map}")
    print(
        f"[first] valid_nodes={int(valid_nodes.sum())}/{args.max_nodes} "
        f"successor_edges={int((first_map['edge_type'] == PGP_SUCCESSOR).sum())} "
        f"proximal_edges={int((first_map['edge_type'] == PGP_PROXIMAL).sum())}"
    )
    print(
        "[first semantic means] boundary/sign/worker/inside="
        f"{semantic.mean(dim=(0, 1)).tolist()}"
    )
    print(f"[first route supervision] visited_edges={int(first['ground_truth']['evf_gt'].sum())}")

    # Preprocessing, cache state, and diagnostics must not affect
    # parameter initialization. This aligns WZ/no-WZ initial weights.
    seed_all(args.seed)

    model = build_model(args).cuda()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"[model] official PGP structure parameters={parameter_count:,}")
    print(
        f"[sampling] traversals={args.num_samples} "
        f"horizon={args.traversal_horizon} modes={args.num_modes} "
        f"sklearn_kmeans_max_iter={args.kmeans_iterations}"
    )
    print(f"[gpu] {torch.cuda.get_device_name(0)}")
    print(f"[output] {output_dir}")

    config = vars(args).copy()
    config["data_roots"] = [str(root) for root in roots]
    config["cache_version"] = CACHE_VERSION
    config["effective_batch_size"] = args.batch_size * args.grad_accum
    config["adapter"] = {
        "official_structure": (
            "target/lane/neighbor GRUs, agent-node attention, GATx2, "
            "discrete route policy, sampled traversal attention, LVM"
        ),
        "node_features": [
            "x",
            "y",
            "yaw",
            "is_driving_lane",
            "workzone_boundary_proximity",
            "warning_sign_proximity",
            "worker_proximity",
            "inside_workzone",
            "dead_end",
        ],
        "relation_conversion": {
            "0 successor": "directed successor",
            "1 predecessor": "reverse-directed successor",
            "2 left": "bidirectional proximal",
            "3 right": "bidirectional proximal",
        },
        "semantic_policy": (
            "WZ objects are projected to road-node attributes so they "
            "cannot be sampled as drivable route nodes"
        ),
        "decoder_clustering": (
            "released sklearn KMeans: init=random, n_init=1, "
            "max_iter=100; clusters use the released Ward-based "
            "ranking procedure"
        ),
        "random_horizontal_flips": (
            "enabled for training only"
        ),
        "early_stopping": "disabled",
        "training_epochs": int(args.epochs),
        "checkpoint_monitor": "val minADE6",
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str),
        encoding="utf-8",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.scheduler_step,
        gamma=args.scheduler_gamma,
    )

    start_epoch = 1
    best = math.inf
    bad_epochs = 0
    train_log: list[dict[str, Any]] = []

    if args.resume_ckpt is not None:
        resume_path = args.resume_ckpt.expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = load_pt(resume_path)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best = float(checkpoint["best"])
        bad_epochs = int(checkpoint.get("bad_epochs", 0))
        train_log = list(checkpoint.get("train_log", []))
        print(f"[resume] {resume_path} next_epoch={start_epoch} best={best:.4f}")

    device = torch.device("cuda")
    training_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        trajectory_losses: list[float] = []
        route_losses: list[float] = []
        epoch_start = time.time()

        for step, batch in enumerate(train_loader, start=1):
            inputs = to_device(batch["inputs"], device)
            ground_truth = to_device(batch["ground_truth"], device)
            output = model(inputs)
            loss, display = compute_losses(output, ground_truth, args.route_loss_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={step}")

            group_start = ((step - 1) // args.grad_accum) * args.grad_accum + 1
            group_end = min(group_start + args.grad_accum - 1, len(train_loader))
            group_size = group_end - group_start + 1
            (loss / float(group_size)).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            losses.append(display["loss"])
            trajectory_losses.append(display["trajectory_loss"])
            route_losses.append(display["route_loss"])

            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(
                    f"[ep{epoch:03d}] batch {step}/{len(train_loader)} "
                    f"loss={display['loss']:.4f} "
                    f"traj={display['trajectory_loss']:.4f} "
                    f"route={display['route_loss']:.4f}",
                    flush=True,
                )

        val_metrics = evaluate(model, val_loader, device, args.eval_seed)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_trajectory_loss": float(np.mean(trajectory_losses)),
            "train_route_loss": float(np.mean(route_losses)),
            "lr": optimizer.param_groups[0]["lr"],
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        train_log.append(row)
        improved = float(val_metrics["minADE6"]) < best
        marker = "*" if improved else " "
        print(
            f"[ep{epoch:03d}]{marker} "
            f"loss={row['train_loss']:.4f} "
            f"lr={row['lr']:.2e} "
            f"val minADE6={val_metrics['minADE6']:.3f} "
            f"minFDE6={val_metrics['minFDE6']:.3f} "
            f"P90={val_metrics['P90_minADE6']:.3f} "
            f"P95={val_metrics['P95_minADE6']:.3f} "
            f"top1ADE={val_metrics['top1ADE']:.3f} "
            f"top1FDE={val_metrics['top1FDE']:.3f} "
            f"time={time.time() - epoch_start:.1f}s",
            flush=True,
        )

        next_bad = 0 if improved else bad_epochs + 1
        checkpoint_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best": min(best, float(val_metrics["minADE6"])),
            "bad_epochs": next_bad,
            "val_metrics": val_metrics,
            "args": vars(args),
            "train_log": train_log,
        }
        torch.save(checkpoint_state, output_dir / "last.pt")

        if improved:
            best = float(val_metrics["minADE6"])
            bad_epochs = 0
            torch.save(checkpoint_state, output_dir / "best.pt")
            (output_dir / "best_val_metrics.json").write_text(
                json.dumps(val_metrics, indent=2),
                encoding="utf-8",
            )
        else:
            bad_epochs += 1

        (output_dir / "train_log.json").write_text(
            json.dumps(train_log, indent=2),
            encoding="utf-8",
        )


    print(f"[training hours] {(time.time() - training_start) / 3600.0:.3f}")

    best_path = output_dir / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("best.pt was not created")
    model.load_state_dict(load_pt(best_path)["model"])
    model.to(device)

    val_final = evaluate(
        model,
        val_loader,
        device,
        args.eval_seed,
        output_dir=output_dir,
        split="val",
    )
    test_final = evaluate(
        model,
        test_loader,
        device,
        args.eval_seed,
        output_dir=output_dir,
        split="test",
    )
    print(
        f"[VAL] minADE6={val_final['minADE6']:.3f} "
        f"minFDE6={val_final['minFDE6']:.3f} "
        f"P90={val_final['P90_minADE6']:.3f} "
        f"P95={val_final['P95_minADE6']:.3f}"
    )
    print(
        f"[TEST] minADE6={test_final['minADE6']:.3f} "
        f"minFDE6={test_final['minFDE6']:.3f} "
        f"P90={test_final['P90_minADE6']:.3f} "
        f"P95={test_final['P95_minADE6']:.3f} "
        f"top1ADE={test_final['top1ADE']:.3f} "
        f"top1FDE={test_final['top1FDE']:.3f}"
    )
    print(f"[saved] {output_dir}")


if __name__ == "__main__":
    main()