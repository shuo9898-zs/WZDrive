from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SRC_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SRC_ROOT.parent
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from model_main import ModelMain
from utils_files import utils, config


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_roots(s: str) -> list[Path]:
    return [Path(x.strip()) for x in s.split(",") if x.strip()]


def parse_other_params(items: list[str]) -> Dict:
    d = {}
    for p in items or []:
        if "=" in p:
            k, v = p.split("=", 1)
            if str(v).isdigit():
                v = int(v)
            else:
                try:
                    v = float(v)
                except Exception:
                    pass
            d[k] = v
        else:
            d[p] = True
    return d


def finite_diff_xy(xy: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = np.asarray(xy, dtype=np.float32)
    vx = np.zeros(len(xy), dtype=np.float32)
    vy = np.zeros(len(xy), dtype=np.float32)
    speed = np.zeros(len(xy), dtype=np.float32)
    if len(xy) > 1:
        vel = (xy[1:] - xy[:-1]) * float(fps)
        vx[1:] = vel[:, 0]
        vy[1:] = vel[:, 1]
        speed[1:] = np.linalg.norm(vel, axis=1)
    return vx, vy, speed


class WorkZoneLAFormerDataset(Dataset):
    """
    Converts WorkZone .pt samples into the mapping dict expected by official LAFormer.

    Official LAFormer expects a list of mapping dictionaries. Each dictionary contains:
      matrix
      polyline_spans
      map_start_polyline_idx
      labels
      labels_is_valid
      dense_lane_labels
      past_traj

    We preserve official LAFormer model/loss/decoder code and only replace the dataset adapter.
    """

    def __init__(
        self,
        roots: list[Path],
        split: str,
        fps: int = 5,
        historical_steps: int = 10,
        future_frame_num: int = 25,
        vector_size: int = 32,
        max_agents: int = 20,
        max_lanes: int = 74,
        max_points: int = 234,
        subdivide_length: int = 5,
        use_map: bool = True,
        include_control: bool = True,
        include_wz_as_map: bool = True,
        include_workers_as_map: bool = True,
        limit: int = 0,
    ):
        self.paths: list[Path] = []
        self.split = split
        self.fps = int(fps)
        self.historical_steps = int(historical_steps)
        self.future_frame_num = int(future_frame_num)
        self.vector_size = int(vector_size)
        self.max_agents = int(max_agents)
        self.max_lanes = int(max_lanes)
        self.max_points = int(max_points)
        self.subdivide_length = int(subdivide_length)
        if self.subdivide_length <= 0:
            raise ValueError("subdivide_length must be positive")
        self.use_map = bool(use_map)
        self.include_control = bool(include_control)
        self.include_wz_as_map = bool(include_wz_as_map)
        self.include_workers_as_map = bool(include_workers_as_map)

        for root in roots:
            d = root / f"{fps}hz" / split
            self.paths.extend(sorted(d.glob("*.pt")))

        if limit and limit > 0:
            self.paths = self.paths[: int(limit)]

        if not self.paths:
            raise RuntimeError(f"No .pt files found for split={split} roots={roots}")

    def __len__(self):
        return len(self.paths)

    def _vec(self) -> np.ndarray:
        return np.zeros(self.vector_size, dtype=np.float32)

    def _add_polyline(self, rows: list[np.ndarray], spans: list[slice], poly_rows: list[np.ndarray]):
        if len(poly_rows) == 0:
            return
        start = len(rows)
        rows.extend(poly_rows)
        end = len(rows)
        spans.append(slice(start, end))

    @staticmethod
    def _split_on_large_gaps(
        pts: np.ndarray,
        gap_threshold: float = 2.0,
    ) -> list[np.ndarray]:
        """Split a point sequence wherever consecutive points are too far apart."""
        pts = np.asarray(pts, dtype=np.float32)

        if gap_threshold <= 0.0:
            raise ValueError("gap_threshold must be positive")
        if len(pts) < 2:
            return []

        gaps = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
        split_indices = np.where(gaps > gap_threshold)[0] + 1
        pieces = np.split(pts, split_indices)

        return [piece for piece in pieces if len(piece) >= 2]

    @staticmethod
    def _resample_polyline(
        pts: np.ndarray,
        spacing: float = 1.0,
    ) -> np.ndarray:
        """Resample a continuous polyline at approximately uniform arc length."""
        pts = np.asarray(pts, dtype=np.float32)

        if spacing <= 0.0:
            raise ValueError("spacing must be positive")
        if len(pts) < 2:
            return pts

        segment_lengths = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
        cumulative = np.concatenate(
            [
                np.zeros(1, dtype=np.float32),
                np.cumsum(segment_lengths, dtype=np.float32),
            ]
        )

        total_length = float(cumulative[-1])
        if total_length <= 1e-6:
            return pts[:1]

        sample_distances = np.arange(
            0.0,
            total_length,
            spacing,
            dtype=np.float32,
        )

        # Preserve the true final endpoint. The final interval may be shorter
        # than one meter.
        if (
            len(sample_distances) == 0
            or total_length - float(sample_distances[-1]) > 1e-4
        ):
            sample_distances = np.concatenate(
                [
                    sample_distances,
                    np.asarray([total_length], dtype=np.float32),
                ]
            )

        x = np.interp(sample_distances, cumulative, pts[:, 0])
        y = np.interp(sample_distances, cumulative, pts[:, 1])

        return np.stack([x, y], axis=1).astype(np.float32)

    def _agent_point_vector(
        self,
        pre_x: float,
        pre_y: float,
        x: float,
        y: float,
        vx: float,
        vy: float,
        speed: float,
        yaw: float,
        poly_id: int,
        point_idx: int,
        is_ego: bool,
        is_other: bool,
        control=None,
    ) -> np.ndarray:
        v = self._vec()

        # Shared vectorized segment fields.
        v[0] = pre_x
        v[1] = pre_y
        v[2] = x
        v[3] = y
        v[4] = vx
        v[5] = vy
        v[6] = speed
        v[7] = math.sin(float(yaw))
        v[8] = math.cos(float(yaw))
        v[9] = 1.0

        # Type flags.
        v[10] = 1.0  # vehicle-like dynamic object
        v[11] = 1.0 if is_ego else 0.0
        v[12] = 1.0 if is_other else 0.0

        # Polyline metadata.
        v[13] = float(poly_id)
        v[14] = float(point_idx)

        # Ego control inputs.
        if control is not None:
            v[15] = float(control[0])  # steering
            v[16] = float(control[1])  # throttle
            v[17] = float(control[2])  # brake

        return v

    def _map_point_vector(
        self,
        pre_x: float,
        pre_y: float,
        x: float,
        y: float,
        dir_x: float,
        dir_y: float,
        poly_id: int,
        point_idx: int,
        map_type: float,
    ) -> np.ndarray:
        v = self._vec()

        v[0] = pre_x
        v[1] = pre_y
        v[2] = x
        v[3] = y
        v[4] = dir_x
        v[5] = dir_y
        v[9] = 1.0

        # Type flags.
        v[18] = map_type  # 1 lane, 10 WZ point, 20 worker point
        v[19] = 1.0 if map_type == 1.0 else 0.0
        v[20] = 1.0 if map_type == 10.0 else 0.0
        v[21] = 1.0 if map_type == 20.0 else 0.0

        v[13] = float(poly_id)
        v[14] = float(point_idx)

        return v

    def _dense_lane_labels(self, future_xy: np.ndarray, lane_points: list[np.ndarray]) -> np.ndarray:
        labels = []
        if len(lane_points) == 0:
            return np.zeros(self.future_frame_num, dtype=np.int64)

        for t in range(self.future_frame_num):
            p = future_xy[t]
            best_i = 0
            best_d = float("inf")
            for i, pts in enumerate(lane_points):
                if pts is None or len(pts) == 0:
                    continue
                d = np.linalg.norm(pts[:, :2] - p[None, :], axis=1).min()
                if d < best_d:
                    best_d = float(d)
                    best_i = i
            labels.append(best_i)

        return np.asarray(labels, dtype=np.int64)

    def __getitem__(self, idx: int) -> Dict:
        path = self.paths[idx]
        s = torch.load(path, map_location="cpu")

        rows: list[np.ndarray] = []
        spans: list[slice] = []

        ego = s["ego_hist"].float().numpy()[-self.historical_steps:]  # [T, 6]
        future_xy = s["future_xy"].float().numpy()[: self.future_frame_num]  # [F, 2]

        T = ego.shape[0]
        assert T == self.historical_steps, f"{path.name}: expected {self.historical_steps} history, got {T}"
        assert future_xy.shape[0] == self.future_frame_num, f"{path.name}: expected {self.future_frame_num} future"

        control = np.zeros((T, 3), dtype=np.float32)
        if self.include_control and "control_hist" in s:
            c = s["control_hist"].float().numpy()[-T:]
            control[: min(T, len(c)), : min(3, c.shape[1])] = c[:T, :3]

        # Ego polyline comes first. LAFormer uses element 0 as target/local embed.
        poly_id = 0
        ego_rows = []
        for t in range(1, T):
            pre = ego[t - 1]
            cur = ego[t]
            ego_rows.append(
                self._agent_point_vector(
                    pre_x=pre[0],
                    pre_y=pre[1],
                    x=cur[0],
                    y=cur[1],
                    vx=cur[2],
                    vy=cur[3],
                    speed=cur[5],
                    yaw=cur[4],
                    poly_id=poly_id,
                    point_idx=t - 1,
                    is_ego=True,
                    is_other=False,
                    control=control[t],
                )
            )
        self._add_polyline(rows, spans, ego_rows)
        poly_id += 1

        # Surrounding agents.
        if "agent_hist" in s and "agent_mask" in s:
            agent = s["agent_hist"].float().numpy()[-T:]      # [T, K, 11]
            agent_mask = s["agent_mask"].bool().numpy()[-T:]  # [T, K]
            K = min(self.max_agents, agent.shape[1])

            for k in range(K):
                valid = agent_mask[:, k]
                if valid.sum() == 0:
                    continue

                a = agent[:, k, :]
                agent_rows = []
                valid_indices = np.where(valid)[0]
                for jj in range(1, len(valid_indices)):
                    prev_t = int(valid_indices[jj - 1])
                    t = int(valid_indices[jj])

                    # Do not connect observations across missing timesteps.
                    if t != prev_t + 1:
                        continue

                    pre = a[prev_t]
                    cur = a[t]
                    agent_rows.append(
                        self._agent_point_vector(
                            pre_x=pre[0],
                            pre_y=pre[1],
                            x=cur[0],
                            y=cur[1],
                            vx=cur[2],
                            vy=cur[3],
                            speed=cur[5],
                            yaw=cur[4],
                            poly_id=poly_id,
                            point_idx=len(agent_rows),
                            is_ego=False,
                            is_other=True,
                            control=None,
                        )
                    )

                if agent_rows:
                    self._add_polyline(rows, spans, agent_rows)
                    poly_id += 1

        lane_points_for_labels: list[np.ndarray] = []

        # --------------------------------------------------------------
        # WorkZone context participates in the global interaction graph,
        # but is placed before map_start_polyline_idx so it is excluded
        # from LAFormer's dense lane-scoring candidate set.
        # --------------------------------------------------------------
        if self.use_map and self.include_wz_as_map and "wz_feat" in s:
            wz = s["wz_feat"].float().numpy()

            corner_count = min(4, wz.shape[0])
            valid_corners = wz[:corner_count]
            valid_corners = valid_corners[valid_corners[:, 2] > 0.5, 0:2]
            valid_corners = valid_corners[
                np.isfinite(valid_corners).all(axis=1)
            ]

            if len(valid_corners) >= 3:
                center = valid_corners.mean(axis=0)
                angle = np.arctan2(
                    valid_corners[:, 1] - center[1],
                    valid_corners[:, 0] - center[0],
                )
                ordered = valid_corners[np.argsort(angle)]
                boundary = np.concatenate([ordered, ordered[:1]], axis=0)

                boundary_rows = []
                for j in range(1, len(boundary)):
                    pre = boundary[j - 1]
                    cur = boundary[j]
                    delta = cur - pre
                    norm = float(np.linalg.norm(delta))
                    if norm > 1e-6:
                        dir_x = float(delta[0] / norm)
                        dir_y = float(delta[1] / norm)
                    else:
                        dir_x = 0.0
                        dir_y = 0.0

                    boundary_rows.append(
                        self._map_point_vector(
                            pre_x=float(pre[0]),
                            pre_y=float(pre[1]),
                            x=float(cur[0]),
                            y=float(cur[1]),
                            dir_x=dir_x,
                            dir_y=dir_y,
                            poly_id=poly_id,
                            point_idx=j - 1,
                            map_type=10.0,
                        )
                    )

                if boundary_rows:
                    self._add_polyline(rows, spans, boundary_rows)
                    poly_id += 1

            # Fifth WorkZone row is the warning-sign anchor.
            if (
                wz.shape[0] > 4
                and wz.shape[1] >= 3
                and wz[4, 2] > 0.5
                and np.isfinite(wz[4, 0:2]).all()
            ):
                x, y = float(wz[4, 0]), float(wz[4, 1])
                sign_rows = [
                    self._map_point_vector(
                        pre_x=x,
                        pre_y=y,
                        x=x,
                        y=y,
                        dir_x=0.0,
                        dir_y=0.0,
                        poly_id=poly_id,
                        point_idx=0,
                        map_type=10.0,
                    )
                ]
                self._add_polyline(rows, spans, sign_rows)
                poly_id += 1

        if self.use_map and self.include_workers_as_map and "wz_worker_feat" in s:
            workers = s["wz_worker_feat"].float().numpy()
            for worker_idx in range(min(2, workers.shape[0])):
                if (
                    workers.shape[1] >= 3
                    and workers[worker_idx, 2] > 0.5
                    and np.isfinite(workers[worker_idx, 0:2]).all()
                ):
                    x = float(workers[worker_idx, 0])
                    y = float(workers[worker_idx, 1])
                    worker_rows = [
                        self._map_point_vector(
                            pre_x=x,
                            pre_y=y,
                            x=x,
                            y=y,
                            dir_x=0.0,
                            dir_y=0.0,
                            poly_id=poly_id,
                            point_idx=0,
                            map_type=20.0,
                        )
                    ]
                    self._add_polyline(rows, spans, worker_rows)
                    poly_id += 1

        # Only polylines from this index onward are lane-scoring candidates.
        map_start_polyline_idx = len(spans)

        # --------------------------------------------------------------
        # Road lanes: convert consecutive point pairs into vectors, then
        # divide each lane into short polylines of subdivide_length vectors.
        # --------------------------------------------------------------
        if self.use_map and "lane_feat" in s:
            lane_feat = s["lane_feat"].float().numpy()
            lane_point_mask = s["lane_point_mask"].bool().numpy()
            lane_mask = (
                s["lane_mask"].bool().numpy()
                if "lane_mask" in s
                else np.ones(lane_feat.shape[0], dtype=bool)
            )

            lane_count = min(self.max_lanes, lane_feat.shape[0])
            point_count = min(self.max_points, lane_feat.shape[1])

            for lane_idx in range(lane_count):
                if not bool(lane_mask[lane_idx]):
                    continue

                valid = lane_point_mask[lane_idx, :point_count]
                pts = lane_feat[lane_idx, :point_count, 0:2][valid]
                pts = pts[np.isfinite(pts).all(axis=1)]

                if len(pts) < 2:
                    continue

                # Remove consecutive duplicate points.
                keep = np.ones(len(pts), dtype=bool)
                keep[1:] = (
                    np.linalg.norm(pts[1:] - pts[:-1], axis=1) > 1e-6
                )
                pts = pts[keep]

                if len(pts) < 2:
                    continue

                continuous_lanes = self._split_on_large_gaps(
                    pts,
                    gap_threshold=2.0,
                )

                # subdivide_length counts points. Five points produce four
                # consecutive vector rows.
                vectors_per_piece = max(1, self.subdivide_length - 1)

                for continuous_pts in continuous_lanes:
                    continuous_pts = self._resample_polyline(
                        continuous_pts,
                        spacing=1.0,
                    )

                    if len(continuous_pts) < 2:
                        continue

                    num_vectors = len(continuous_pts) - 1

                    for segment_start in range(
                        0,
                        num_vectors,
                        vectors_per_piece,
                    ):
                        segment_end = min(
                            segment_start + vectors_per_piece,
                            num_vectors,
                        )

                        lane_rows = []

                        for segment_idx in range(
                            segment_start,
                            segment_end,
                        ):
                            pre = continuous_pts[segment_idx]
                            cur = continuous_pts[segment_idx + 1]

                            delta = cur - pre
                            norm = float(np.linalg.norm(delta))

                            if norm <= 1e-6:
                                continue

                            lane_rows.append(
                                self._map_point_vector(
                                    pre_x=float(pre[0]),
                                    pre_y=float(pre[1]),
                                    x=float(cur[0]),
                                    y=float(cur[1]),
                                    dir_x=float(delta[0] / norm),
                                    dir_y=float(delta[1] / norm),
                                    poly_id=poly_id,
                                    point_idx=len(lane_rows),
                                    map_type=1.0,
                                )
                            )

                        if lane_rows:
                            self._add_polyline(
                                rows,
                                spans,
                                lane_rows,
                            )

                            lane_points_for_labels.append(
                                continuous_pts[
                                    segment_start : segment_end + 1
                                ].copy()
                            )

                            poly_id += 1

        # LAFormer requires at least one true lane-scoring candidate.
        # WZ context does not satisfy this condition.
        if len(lane_points_for_labels) == 0:
            dummy = [
                self._map_point_vector(
                    pre_x=0.0,
                    pre_y=0.0,
                    x=0.0,
                    y=0.0,
                    dir_x=1.0,
                    dir_y=0.0,
                    poly_id=poly_id,
                    point_idx=0,
                    map_type=1.0,
                )
            ]
            self._add_polyline(rows, spans, dummy)
            lane_points_for_labels.append(
                np.zeros((1, 2), dtype=np.float32)
            )
            poly_id += 1

        matrix = np.asarray(rows, dtype=np.float32)
        dense_lane_labels = self._dense_lane_labels(future_xy, lane_points_for_labels)

        meta = s.get("meta", {})
        scene_id = str(meta.get("scene_id", path.stem))

        return {
            "file_name": scene_id,
            "scenario_id": scene_id,
            "city_name": "workzone",
            "cent_x": 0.0,
            "cent_y": 0.0,
            "angle": 0.0,
            "scale": 1.0,

            "matrix": matrix,
            "polyline_spans": spans,
            "map_start_polyline_idx": map_start_polyline_idx,

            "labels": future_xy.astype(np.float32),
            "origin_labels": future_xy.astype(np.float32),
            "labels_is_valid": np.ones(self.future_frame_num, dtype=np.int64),
            "eval_time": self.future_frame_num,
            "dense_lane_labels": dense_lane_labels,

            "past_traj": ego[:, 0:2].astype(np.float32),
            "trajs": [ego[:, 0:2].astype(np.float32)],
            "name": path.name,
        }


def collate_laformer(batch):
    return batch


def learning_rate_decay_workzone(args, i_epoch: int, optimizer):
    # Official Argoverse LAFormer schedule:
    # stage 1: decay every 3 epochs by 0.3
    # stage 2: decay every 4 epochs by 0.3
    if "stage_two" in args.other_params:
        if i_epoch > 0 and i_epoch % 4 == 0:
            for p in optimizer.param_groups:
                p["lr"] *= 0.3
    else:
        if i_epoch > 0 and i_epoch % 3 == 0:
            for p in optimizer.param_groups:
                p["lr"] *= 0.3


def metrics_from_preds(pred: torch.Tensor, scores: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    # pred: [B, K, T, 2], scores: [B, K], gt: [B, T, 2]
    T = min(pred.shape[2], gt.shape[1])
    pred = pred[:, :, :T, :]
    gt = gt[:, :T, :]

    dist = torch.linalg.norm(pred - gt[:, None, :, :], dim=-1)  # [B, K, T]
    ade_k = dist.mean(dim=-1)  # [B, K]
    fde_k = dist[:, :, -1]     # [B, K]

    min_ade, best_ade_idx = ade_k.min(dim=1)
    min_fde, best_fde_idx = fde_k.min(dim=1)

    b = torch.arange(pred.shape[0])
    fde_by_best_ade = fde_k[b, best_ade_idx]

    top_idx = scores.argmax(dim=1)
    top1_ade = ade_k[b, top_idx]
    top1_fde = fde_k[b, top_idx]

    return {
        "minADE": float(min_ade.mean()),
        "minFDE": float(min_fde.mean()),
        "minFDE_by_minADE": float(fde_by_best_ade.mean()),
        "P90_ADE": float(torch.quantile(min_ade, 0.90)),
        "P95_ADE": float(torch.quantile(min_ade, 0.95)),
        "top1_ADE": float(top1_ade.mean()),
        "top1_FDE": float(top1_fde.mean()),
    }


@torch.no_grad()
def evaluate(model, loader, args, device):
    old_do_train = args.do_train
    old_do_eval = args.do_eval
    args.do_train = False
    args.do_eval = True

    model.eval()

    all_pred = []
    all_scores = []
    all_gt = []

    for batch in loader:
        pred_np, score_np, _ = model(batch, device)
        pred = torch.as_tensor(pred_np, dtype=torch.float32)
        score = torch.as_tensor(score_np, dtype=torch.float32)
        gt = torch.as_tensor(np.asarray([b["labels"] for b in batch]), dtype=torch.float32)

        all_pred.append(pred.cpu())
        all_scores.append(score.cpu())
        all_gt.append(gt.cpu())

    pred = torch.cat(all_pred, dim=0)
    scores = torch.cat(all_scores, dim=0)
    gt = torch.cat(all_gt, dim=0)

    args.do_train = old_do_train
    args.do_eval = old_do_eval

    return metrics_from_preds(pred, scores, gt)


def build_loader(ds, batch_size: int, shuffle: bool, num_workers: int):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_laformer,
        pin_memory=False,
        drop_last=False,
    )


def main():
    parser = argparse.ArgumentParser()
    config.add_argument(parser)

    parser.add_argument("--data-roots", type=str, required=True)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=1)

    parser.add_argument("--max-agents", type=int, default=20)
    parser.add_argument("--max-lanes", type=int, default=74)
    parser.add_argument("--max-points", type=int, default=234)

    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--no-control", action="store_true")

    parser.add_argument("--no-wz-map", action="store_true")
    parser.add_argument("--no-worker-map", action="store_true")
    parser.add_argument("--stage-two-recover", type=str, default=None)

    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    seed_all(args.seed)

    if not torch.cuda.is_available() or args.no_cuda:
        raise RuntimeError("CUDA is required for this LAFormer run.")

    device = torch.device("cuda")

    # Convert official LAFormer other_params list into the dict expected by official modules.
    args.other_params = parse_other_params(args.other_params)

    if args.stage_two_recover is not None:
        args.other_params["stage_two"] = True
        args.other_params["stage-two-train_recover"] = args.stage_two_recover
        args.other_params["stage-two-epoch"] = int(args.num_train_epochs)

    args.do_train = True
    args.do_eval = False

    out_root = Path(args.output_dir)
    if out_root.exists():
        if args.overwrite:
            shutil.rmtree(out_root)
        else:
            raise RuntimeError(f"Output dir already exists: {out_root}. Use --overwrite or choose a new output_dir.")

    out_root.mkdir(parents=True, exist_ok=False)
    args.output_dir = str(out_root)
    args.log_dir = str(out_root)
    args.temp_file_dir = str(out_root / "temp_file")
    args.model_save_dir = str(out_root / "model_save")
    Path(args.model_save_dir).mkdir(parents=True, exist_ok=True)
    Path(args.temp_file_dir).mkdir(parents=True, exist_ok=True)

    # Official utils/global state required by LAFormer modules.
    utils.args = args
    utils.logger = None

    roots = parse_roots(args.data_roots)

    train_ds = WorkZoneLAFormerDataset(
        roots,
        "train",
        fps=args.fps,
        historical_steps=args.historical_steps,
        future_frame_num=args.future_frame_num,
        vector_size=args.vector_size,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        subdivide_length=args.subdivide_length,
        use_map=args.use_map,
        include_control=not args.no_control,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=args.limit_train,
    )
    val_ds = WorkZoneLAFormerDataset(
        roots,
        "val",
        fps=args.fps,
        historical_steps=args.historical_steps,
        future_frame_num=args.future_frame_num,
        vector_size=args.vector_size,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        subdivide_length=args.subdivide_length,
        use_map=args.use_map,
        include_control=not args.no_control,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=args.limit_val,
    )
    test_ds = WorkZoneLAFormerDataset(
        roots,
        "test",
        fps=args.fps,
        historical_steps=args.historical_steps,
        future_frame_num=args.future_frame_num,
        vector_size=args.vector_size,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        subdivide_length=args.subdivide_length,
        use_map=args.use_map,
        include_control=not args.no_control,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=args.limit_test,
    )

    train_loader = build_loader(train_ds, args.train_batch_size, True, args.num_workers)
    val_loader = build_loader(val_ds, args.eval_batch_size, False, args.num_workers)
    test_loader = build_loader(test_ds, args.eval_batch_size, False, args.num_workers)

    print("[data] train", len(train_ds), "val", len(val_ds), "test", len(test_ds))
    print("[model] official LAFormer ModelMain")
    print("[config] hidden_size", args.hidden_size, "vector_size", args.vector_size, "modes", args.mode_num)
    print("[config] future_frame_num", args.future_frame_num, "historical_steps", args.historical_steps)
    print("[config] subdivide_length", args.subdivide_length)
    print("[config] other_params", args.other_params)
    print("[ablation] use_controls", not args.no_control)
    print("[ablation] use_wz_map", not args.no_wz_map, "use_worker_map", not args.no_worker_map)
    print("[output]", out_root)

    model = ModelMain(args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best = float("inf")
    log = []
    n_epochs = int(args.num_train_epochs)

    for i_epoch in range(n_epochs):
        ep = i_epoch + 1
        args.do_train = True
        args.do_eval = False
        utils.i_epoch = i_epoch

        learning_rate_decay_workzone(args, i_epoch, optimizer)

        model.train()
        optimizer.zero_grad(set_to_none=True)

        losses = []
        t0 = time.time()

        for step, batch in enumerate(train_loader, start=1):
            loss, _, _ = model(batch, device)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep}, step {step}: {loss.item()}")

            raw_loss = float(loss.item())

            group_start = (
                ((step - 1) // args.grad_accum) * args.grad_accum
            ) + 1
            group_end = min(
                group_start + args.grad_accum - 1,
                len(train_loader),
            )
            group_size = group_end - group_start + 1

            (loss / float(group_size)).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            losses.append(raw_loss)

            if step == 1 or step % 50 == 0 or step == len(train_loader):
                lr = optimizer.param_groups[0]["lr"]
                print(f"[ep{ep:03d}] batch {step}/{len(train_loader)} loss={raw_loss:.4f} lr={lr:.8f}", flush=True)

        # Official LAFormer saves every epoch for <=16 epochs.
        model_to_save = model.module if hasattr(model, "module") else model
        epoch_model_path = Path(args.model_save_dir) / f"model.{ep}.bin"
        torch.save(model_to_save.state_dict(), epoch_model_path)

        val_m = evaluate(model, val_loader, args, device)
        train_loss = float(np.mean(losses))

        row = {
            "epoch": ep,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_m.items()},
        }
        log.append(row)

        mark = "*" if val_m["minADE"] < best else " "
        print(
            f"[ep{ep:03d}]{mark} loss={train_loss:.4f} "
            f"val minADE_6={val_m['minADE']:.3f} minFDE_6={val_m['minFDE']:.3f} "
            f"FDE_byADE={val_m['minFDE_by_minADE']:.3f} "
            f"P90={val_m['P90_ADE']:.3f} P95={val_m['P95_ADE']:.3f} "
            f"top1ADE={val_m['top1_ADE']:.3f} top1FDE={val_m['top1_FDE']:.3f} "
            f"time={(time.time() - t0):.1f}s",
            flush=True,
        )

        if val_m["minADE"] < best:
            best = val_m["minADE"]
            torch.save(model_to_save.state_dict(), out_root / "best.bin")
            (out_root / "best_val_metrics.json").write_text(json.dumps(val_m, indent=2), encoding="utf-8")

        (out_root / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    best_state = torch.load(out_root / "best.bin", map_location=device)
    model.load_state_dict(best_state, strict=False)
    model.to(device)

    test_m = evaluate(model, test_loader, args, device)
    (out_root / "metrics_test.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")

    print(
        f"[TEST] minADE_6={test_m['minADE']:.3f} minFDE_6={test_m['minFDE']:.3f} "
        f"FDE_byADE={test_m['minFDE_by_minADE']:.3f} "
        f"P90={test_m['P90_ADE']:.3f} P95={test_m['P95_ADE']:.3f} "
        f"top1ADE={test_m['top1_ADE']:.3f} top1FDE={test_m['top1_FDE']:.3f}"
    )
    print("saved:", out_root)


if __name__ == "__main__":
    main()