from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from easydict import EasyDict
from sklearn.cluster import KMeans

from mtr.models.model import MotionTransformer


TYPE_VEHICLE = 'TYPE_VEHICLE'


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_roots(s: str) -> list[Path]:
    return [Path(x.strip()) for x in s.split(',') if x.strip()]


def finite_diff_vel_xy(xy: torch.Tensor, fps: int, last_xy: torch.Tensor | None = None) -> torch.Tensor:
    # xy: [T, 2]
    vel = torch.zeros_like(xy)
    if xy.shape[0] == 0:
        return vel
    if last_xy is None:
        vel[0] = 0
    else:
        vel[0] = (xy[0] - last_xy) * float(fps)
    if xy.shape[0] > 1:
        vel[1:] = (xy[1:] - xy[:-1]) * float(fps)
    return vel


def pad_or_crop_time(x: torch.Tensor, T: int, D: int) -> torch.Tensor:
    out = torch.zeros(T, D, dtype=torch.float32)
    if x is None:
        return out
    x = x.float()
    n = min(T, x.shape[0])
    d = min(D, x.shape[1])
    out[:n, :d] = x[:n, :d]
    return out


class WorkZoneMTRDataset(Dataset):
    def __init__(
        self,
        roots: list[Path],
        split: str,
        fps: int = 5,
        history_steps: int = 10,
        max_agents: int = 20,
        max_lanes: int = 74,
        max_points: int = 234,
        max_lane_polylines: int = 768,
        polyline_points: int = 20,
        include_control: bool = True,
        include_wz_as_map: bool = True,
        include_workers_as_map: bool = True,
        limit: int = 0,
    ):
        self.paths = []
        self.fps = int(fps)
        self.history_steps = int(history_steps)

        if self.history_steps <= 0:
            raise ValueError(
                'history_steps must be positive'
            )

        self.max_agents = int(max_agents)
        self.max_lanes = int(max_lanes)
        self.max_points = int(max_points)
        self.max_lane_polylines = int(max_lane_polylines)
        self.polyline_points = int(polyline_points)

        if self.max_lane_polylines <= 0:
            raise ValueError(
                'max_lane_polylines must be positive'
            )

        if self.polyline_points < 5:
            raise ValueError(
                'polyline_points must be at least 5'
            )

        self.include_control = bool(include_control)
        self.include_wz_as_map = bool(include_wz_as_map)
        self.include_workers_as_map = bool(include_workers_as_map)

        for root in roots:
            d = root / f'{fps}hz' / split
            self.paths.extend(sorted(d.glob('*.pt')))

        if limit and limit > 0:
            self.paths = self.paths[:int(limit)]

        if not self.paths:
            raise RuntimeError(f'No .pt files found for split={split} roots={roots}')

        # Agent attributes before MTR appends the validity mask:
        # [x,y,z,vx,vy,speed,sin(yaw),cos(yaw),
        #  is_ego,steering,throttle,brake,
        #  timestep_one_hot[history_steps],relative_time]
        self.agent_dim = 12 + self.history_steps + 1

        # MTR map attributes:
        # [x,y,z,dir_x,dir_y,dir_z,
        #  is_lane,is_workzone,is_worker,is_driving_lane,
        #  pre_x,pre_y]
        self.map_dim = 12

    def __len__(self):
        return len(self.paths)

    def _build_objects(self, sample: dict):
        ego = sample['ego_hist'].float()          # [T, 6]
        agent = sample['agent_hist'].float()      # [T, K, 11]
        agent_mask = sample['agent_mask'].bool()  # [T, K]

        T = ego.shape[0]

        if T != self.history_steps:
            raise ValueError(
                f'Expected history length {self.history_steps}, '
                f'got {T}'
            )

        K = min(self.max_agents, agent.shape[1])
        N = 1 + K

        obj = torch.zeros(N, T, self.agent_dim, dtype=torch.float32)
        mask = torch.zeros(N, T, dtype=torch.bool)

        control = torch.zeros(T, 3, dtype=torch.float32)
        if self.include_control and 'control_hist' in sample:
            control = pad_or_crop_time(sample['control_hist'], T, 3)

        # Ego object at index 0.
        obj[0, :, 0] = ego[:, 0]  # x
        obj[0, :, 1] = ego[:, 1]  # y
        obj[0, :, 2] = 0.0
        obj[0, :, 3] = ego[:, 2]  # vx
        obj[0, :, 4] = ego[:, 3]  # vy
        obj[0, :, 5] = ego[:, 5]  # speed
        obj[0, :, 6] = torch.sin(ego[:, 4])
        obj[0, :, 7] = torch.cos(ego[:, 4])
        obj[0, :, 8] = 1.0       # is ego
        obj[0, :, 9:12] = control
        mask[0, :] = True

        # Surrounding agents.
        for k in range(K):
            a = agent[:, k, :]
            m = agent_mask[:, k]
            obj[1 + k, :, 0] = a[:, 0]
            obj[1 + k, :, 1] = a[:, 1]
            obj[1 + k, :, 2] = 0.0
            obj[1 + k, :, 3] = a[:, 2]
            obj[1 + k, :, 4] = a[:, 3]
            obj[1 + k, :, 5] = a[:, 5]
            obj[1 + k, :, 6] = torch.sin(a[:, 4])
            obj[1 + k, :, 7] = torch.cos(a[:, 4])
            obj[1 + k, :, 8] = 0.0
            mask[1 + k, :] = m

        # Explicit temporal encoding. At 5 Hz with ten observations,
        # relative_time is:
        # [-1.8, -1.6, ..., -0.2, 0.0].
        timestep_one_hot = torch.eye(
            self.history_steps,
            dtype=torch.float32,
        )

        relative_time = (
            torch.arange(
                self.history_steps,
                dtype=torch.float32,
            )
            - float(self.history_steps - 1)
        ) / float(self.fps)

        time_start = 12
        time_end = time_start + self.history_steps

        obj[:, :, time_start:time_end] = (
            timestep_one_hot.unsqueeze(0)
        )
        obj[:, :, time_end] = relative_time.unsqueeze(0)

        # Invalid historical states must not carry temporal features.
        obj = obj.masked_fill(
            ~mask.unsqueeze(-1),
            0.0,
        )

        last_pos = torch.zeros(N, 3, dtype=torch.float32)
        for n in range(N):
            valid_idx = torch.where(mask[n])[0]
            if len(valid_idx) > 0:
                ii = valid_idx[-1]
                last_pos[n, 0] = obj[n, ii, 0]
                last_pos[n, 1] = obj[n, ii, 1]

        return obj, mask, last_pos

    def _build_map(self, sample: dict):
        lane_feat = sample['lane_feat'].float()
        lane_point_mask = sample['lane_point_mask'].bool()
        lane_mask = sample['lane_mask'].bool()

        L_raw, P_raw, _ = lane_feat.shape
        L = min(self.max_lanes, L_raw)
        source_points = min(self.max_points, P_raw)

        # Number of points in each local MTR map polyline.
        P = self.polyline_points

        # Fixed capacity for both ablations:
        #   max_lane_polylines local lane chunks
        #   1 WorkZone boundary
        #   1 warning-sign anchor
        #   2 worker anchors
        #
        # The four semantic slots remain allocated but masked in the
        # no-WZ/no-worker condition.
        semantic_slots = 4
        M = self.max_lane_polylines + semantic_slots

        mp = torch.zeros(
            M,
            P,
            self.map_dim,
            dtype=torch.float32,
        )
        mm = torch.zeros(
            M,
            P,
            dtype=torch.bool,
        )
        mc = torch.zeros(
            M,
            3,
            dtype=torch.float32,
        )

        lane_attr = sample.get('lane_attr', None)
        if lane_attr is not None:
            lane_attr = lane_attr.float()

        ego_xy = sample['ego_hist'][-1, 0:2].float()

        # --------------------------------------------------------------
        # Build short local lane chunks.
        # --------------------------------------------------------------

        lane_chunks = []

        for lane_idx in range(L):
            if not bool(lane_mask[lane_idx]):
                continue

            valid_idx = torch.where(
                lane_point_mask[
                    lane_idx,
                    :source_points,
                ]
            )[0]

            if valid_idx.numel() == 0:
                continue

            xy_all = lane_feat[
                lane_idx,
                valid_idx,
                0:2,
            ]

            direction_all = lane_feat[
                lane_idx,
                valid_idx,
                2:4,
            ]

            driving_flag = 0.0

            if (
                lane_attr is not None
                and lane_idx < lane_attr.shape[0]
                and lane_attr.shape[1] > 5
            ):
                driving_flag = float(
                    lane_attr[lane_idx, 5].item()
                )

            for start in range(
                0,
                xy_all.shape[0],
                P,
            ):
                end = min(
                    start + P,
                    xy_all.shape[0],
                )

                xy = xy_all[start:end]
                direction = direction_all[start:end]

                if xy.shape[0] == 0:
                    continue

                center = xy.mean(dim=0)

                distance_to_ego = float(
                    torch.linalg.vector_norm(
                        center - ego_xy
                    ).item()
                )

                lane_chunks.append(
                    (
                        distance_to_ego,
                        xy,
                        direction,
                        driving_flag,
                    )
                )

        # Keep a deterministic fixed-capacity set of the nearest chunks.
        lane_chunks.sort(
            key=lambda item: item[0]
        )

        retained_chunks = lane_chunks[
            :self.max_lane_polylines
        ]

        for slot, item in enumerate(retained_chunks):
            _, xy, direction, driving_flag = item

            n = xy.shape[0]

            mp[slot, :n, 0:2] = xy
            mp[slot, :n, 2] = 0.0

            mp[slot, :n, 3:5] = direction
            mp[slot, :n, 5] = 0.0

            # Explicit semantic indicators.
            mp[slot, :n, 6] = 1.0
            mp[slot, :n, 7] = 0.0
            mp[slot, :n, 8] = 0.0
            mp[slot, :n, 9] = driving_flag

            # Previous point x/y.
            mp[slot, 0, 10:12] = xy[0]

            if n > 1:
                mp[slot, 1:n, 10:12] = xy[:-1]

            mm[slot, :n] = True
            mc[slot, 0:2] = xy.mean(dim=0)

        semantic_base = self.max_lane_polylines

        def write_anchor(
            slot: int,
            xy: torch.Tensor,
            semantic_channel: int,
        ):
            mp[slot, 0, 0:2] = xy
            mp[slot, 0, semantic_channel] = 1.0
            mp[slot, 0, 10:12] = xy

            mm[slot, 0] = True
            mc[slot, 0:2] = xy

        # --------------------------------------------------------------
        # WorkZone boundary and warning sign.
        # --------------------------------------------------------------

        if (
            self.include_wz_as_map
            and 'wz_feat' in sample
        ):
            wz = sample['wz_feat'].float()

            # The first four rows are WorkZone corners.
            num_corner_rows = min(
                4,
                wz.shape[0],
            )

            corner_rows = wz[:num_corner_rows]

            corner_valid = (
                corner_rows[:, 2] > 0.5
            )

            corners = corner_rows[
                corner_valid,
                0:2,
            ]

            if corners.shape[0] >= 3:
                center = corners.mean(dim=0)

                # Order corners around the polygon centroid.
                angles = torch.atan2(
                    corners[:, 1] - center[1],
                    corners[:, 0] - center[0],
                )

                order = torch.argsort(angles)
                ordered = corners[order]

                # Close the polygon by repeating the first corner.
                boundary = torch.cat(
                    [
                        ordered,
                        ordered[:1],
                    ],
                    dim=0,
                )

                boundary = boundary[:P]
                n = boundary.shape[0]

                delta = torch.zeros_like(boundary)

                if n > 1:
                    delta[:-1] = (
                        boundary[1:]
                        - boundary[:-1]
                    )
                    delta[-1] = delta[-2]

                direction = delta / (
                    torch.linalg.vector_norm(
                        delta,
                        dim=-1,
                        keepdim=True,
                    ).clamp_min(1e-6)
                )

                boundary_slot = semantic_base

                mp[
                    boundary_slot,
                    :n,
                    0:2,
                ] = boundary

                mp[
                    boundary_slot,
                    :n,
                    3:5,
                ] = direction

                # is_workzone
                mp[
                    boundary_slot,
                    :n,
                    7,
                ] = 1.0

                mp[
                    boundary_slot,
                    0,
                    10:12,
                ] = boundary[0]

                if n > 1:
                    mp[
                        boundary_slot,
                        1:n,
                        10:12,
                    ] = boundary[:-1]

                mm[
                    boundary_slot,
                    :n,
                ] = True

                mc[
                    boundary_slot,
                    0:2,
                ] = center

            # The fifth row is the warning-sign anchor.
            if (
                wz.shape[0] > 4
                and bool(wz[4, 2].item() > 0.5)
            ):
                write_anchor(
                    semantic_base + 1,
                    wz[4, 0:2],
                    7,
                )

        # --------------------------------------------------------------
        # Static worker anchors.
        # --------------------------------------------------------------

        if (
            self.include_workers_as_map
            and 'wz_worker_feat' in sample
        ):
            workers = sample[
                'wz_worker_feat'
            ].float()

            for worker_idx in range(
                min(2, workers.shape[0])
            ):
                if not bool(
                    workers[
                        worker_idx,
                        2,
                    ].item() > 0.5
                ):
                    continue

                write_anchor(
                    semantic_base + 2 + worker_idx,
                    workers[worker_idx, 0:2],
                    8,
                )

        return mp, mm, mc

    def _build_future(self, sample: dict):
        ego = sample['ego_hist'].float()
        fut = sample['future_xy'].float()  # [T_fut, 2]
        T_fut = fut.shape[0]

        gt = torch.zeros(T_fut, 4, dtype=torch.float32)
        gt[:, 0:2] = fut
        last_xy = ego[-1, 0:2]
        gt[:, 2:4] = finite_diff_vel_xy(fut, self.fps, last_xy=last_xy)

        gt_mask = torch.ones(T_fut, dtype=torch.bool)
        final_idx = torch.tensor(T_fut - 1, dtype=torch.long)

        return gt, gt_mask, final_idx

    def __getitem__(self, idx):
        path = self.paths[idx]
        sample = torch.load(path, map_location='cpu')

        obj, obj_mask, obj_last_pos = self._build_objects(sample)
        mp, mm, mc = self._build_map(sample)
        gt, gt_mask, final_idx = self._build_future(sample)

        N = obj.shape[0]
        T_fut = gt.shape[0]

        # Dense future labels: only ego has future labels. Agents are masked out.
        obj_future = torch.zeros(N, T_fut, 4, dtype=torch.float32)
        obj_future_mask = torch.zeros(N, T_fut, dtype=torch.bool)
        obj_future[0] = gt
        obj_future_mask[0] = True

        center_world = torch.zeros(10, dtype=torch.float32)
        center_world[0:2] = obj_last_pos[0, 0:2]
        center_world[6] = sample['ego_hist'][-1, 4].float()
        center_world[7:9] = sample['ego_hist'][-1, 2:4].float()
        center_world[9] = 1.0

        meta = sample.get('meta', {})
        sid = meta.get('scene_id', path.stem)

        return {
            'scenario_id': sid,
            'track_index_to_predict': torch.tensor(0, dtype=torch.long),

            'obj_trajs': obj,
            'obj_trajs_mask': obj_mask,
            'obj_trajs_pos': obj[:, :, 0:3],
            'obj_trajs_last_pos': obj_last_pos,

            'map_polylines': mp,
            'map_polylines_mask': mm,
            'map_polylines_center': mc,

            'obj_types': np.array([TYPE_VEHICLE] * N),
            'obj_ids': np.arange(N).astype(np.int64),

            'center_objects_world': center_world,
            'center_objects_type': np.array([TYPE_VEHICLE]),
            'center_objects_id': np.array([0]).astype(np.int64),

            'obj_trajs_future_state': obj_future,
            'obj_trajs_future_mask': obj_future_mask,

            'center_gt_trajs': gt,
            'center_gt_trajs_mask': gt_mask,
            'center_gt_final_valid_idx': final_idx,

            'name': path.name,
        }


def collate_workzone(batch):
    input_dict = {}

    tensor_cat_keys = [
        'track_index_to_predict',
        'center_objects_world',
        'obj_trajs',
        'obj_trajs_mask',
        'obj_trajs_pos',
        'obj_trajs_last_pos',
        'map_polylines',
        'map_polylines_mask',
        'map_polylines_center',
        'obj_trajs_future_state',
        'obj_trajs_future_mask',
        'center_gt_trajs',
        'center_gt_trajs_mask',
        'center_gt_final_valid_idx',
    ]

    for k in tensor_cat_keys:
        vals = [b[k] for b in batch]
        if vals[0].ndim == 0:
            input_dict[k] = torch.stack(vals, dim=0)
        else:
            input_dict[k] = torch.stack(vals, dim=0)

    # Shape fixes for center-object dimension. We have one center object per sample.
    # MTR expects [num_center_objects, ...], where num_center_objects = batch size here.
    input_dict['track_index_to_predict'] = input_dict['track_index_to_predict'].long()
    input_dict['center_gt_final_valid_idx'] = input_dict['center_gt_final_valid_idx'].long()

    input_dict['scenario_id'] = np.array([b['scenario_id'] for b in batch])
    input_dict['center_objects_type'] = np.concatenate([b['center_objects_type'] for b in batch], axis=0)
    input_dict['center_objects_id'] = np.concatenate([b['center_objects_id'] for b in batch], axis=0)

    # These are object-level per sample; not used by model loss, but kept for compatibility.
    input_dict['obj_types'] = np.array([b['obj_types'] for b in batch], dtype=object)
    input_dict['obj_ids'] = np.array([b['obj_ids'] for b in batch], dtype=object)

    return {
        'batch_size': len(batch),
        'input_dict': input_dict,
        'batch_sample_count': [1 for _ in batch],
    }


def create_intention_points(train_ds: WorkZoneMTRDataset, out_file: Path, num_queries: int, seed: int):
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if out_file.exists():
        print('[intention] using existing:', out_file)
        return

    print('[intention] creating:', out_file)
    endpoints = []
    for p in train_ds.paths:
        s = torch.load(p, map_location='cpu')
        endpoints.append(s['future_xy'][-1].float().numpy())

    endpoints = np.asarray(endpoints, dtype=np.float32)
    n_clusters = min(int(num_queries), len(endpoints))

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    km.fit(endpoints)
    centers = km.cluster_centers_.astype(np.float32)

    if centers.shape[0] < num_queries:
        pad = np.repeat(centers[-1][None, :], num_queries - centers.shape[0], axis=0)
        centers = np.concatenate([centers, pad], axis=0)

    with open(out_file, 'wb') as f:
        pickle.dump({TYPE_VEHICLE: centers}, f)

    print('[intention] saved:', out_file, centers.shape)


def make_config(agent_dim: int, map_dim: int, args):
    model_cfg = EasyDict()

    model_cfg.CONTEXT_ENCODER = EasyDict()
    ce = model_cfg.CONTEXT_ENCODER
    ce.NAME = 'MTREncoder'
    ce.NUM_INPUT_ATTR_AGENT = agent_dim
    ce.NUM_CHANNEL_IN_MLP_AGENT = args.mlp_dim
    ce.NUM_LAYER_IN_MLP_AGENT = 3
    ce.NUM_INPUT_ATTR_MAP = map_dim
    ce.NUM_CHANNEL_IN_MLP_MAP = args.map_mlp_dim
    ce.NUM_LAYER_IN_MLP_MAP = args.map_mlp_layers
    ce.NUM_LAYER_IN_PRE_MLP_MAP = args.map_pre_mlp_layers
    ce.D_MODEL = args.d_model
    ce.NUM_ATTN_LAYERS = args.encoder_layers
    ce.NUM_ATTN_HEAD = args.num_heads
    ce.DROPOUT_OF_ATTN = 0.1
    ce.USE_LOCAL_ATTN = True
    ce.NUM_OF_ATTN_NEIGHBORS = 16

    model_cfg.MOTION_DECODER = EasyDict()
    md = model_cfg.MOTION_DECODER
    md.NAME = 'MTRDecoder'
    md.OBJECT_TYPE = [TYPE_VEHICLE]
    md.NUM_FUTURE_FRAMES = args.pred_sec * args.fps
    md.NUM_MOTION_MODES = args.num_modes
    md.USE_PLACE_HOLDER = False
    md.D_MODEL = args.decoder_d_model
    md.MAP_D_MODEL = args.map_d_model
    md.NUM_DECODER_LAYERS = args.decoder_layers
    md.NUM_ATTN_HEAD = args.num_heads
    md.DROPOUT_OF_ATTN = 0.1
    md.INTENTION_POINTS_FILE = args.intention_relpath
    md.CENTER_OFFSET_OF_MAP = [0.0, 0.0]
    md.NUM_WAYPOINT_MAP_POLYLINES = args.num_waypoint_map_polylines
    md.NUM_BASE_MAP_POLYLINES = args.num_base_map_polylines
    md.NMS_DIST_THRESH = args.nms_dist_thresh
    md.LOSS_WEIGHTS = EasyDict({'cls': 1.0, 'reg': 1.0, 'vel': 0.5})

    return model_cfg


def metrics_from_preds(
    pred_scores,
    pred_trajs,
    gt,
):
    # pred_scores: [B, K]
    # pred_trajs:  [B, K, T, 7]
    # gt:          [B, T, 4]

    pred_xy = pred_trajs[
        ...,
        0:2,
    ].detach().cpu()

    gt_xy = gt[
        ...,
        0:2,
    ].detach().cpu()

    dist = torch.linalg.norm(
        pred_xy - gt_xy[:, None, :, :],
        dim=-1,
    )

    ade_k = dist.mean(dim=-1)
    fde_k = dist[:, :, -1]

    min_ade, best_ade_idx = ade_k.min(
        dim=1
    )

    min_fde, best_fde_idx = fde_k.min(
        dim=1
    )

    batch_idx = torch.arange(
        pred_xy.shape[0]
    )

    fde_at_minade = fde_k[
        batch_idx,
        best_ade_idx,
    ]

    ade_at_minfde = ade_k[
        batch_idx,
        best_fde_idx,
    ]

    top_idx = (
        pred_scores
        .detach()
        .cpu()
        .argmax(dim=1)
    )

    top_ade = ade_k[
        batch_idx,
        top_idx,
    ]

    top_fde = fde_k[
        batch_idx,
        top_idx,
    ]

    return {
        'minADE': float(min_ade.mean()),
        'minFDE': float(min_fde.mean()),
        'FDE_at_minADE': float(
            fde_at_minade.mean()
        ),
        'ADE_at_minFDE': float(
            ade_at_minfde.mean()
        ),
        'P90_ADE': float(
            torch.quantile(min_ade, 0.90)
        ),
        'P95_ADE': float(
            torch.quantile(min_ade, 0.95)
        ),
        'P90_FDE': float(
            torch.quantile(min_fde, 0.90)
        ),
        'P95_FDE': float(
            torch.quantile(min_fde, 0.95)
        ),
        'MR_2m': float(
            (min_fde > 2.0)
            .float()
            .mean()
        ),
        'top1_ADE': float(top_ade.mean()),
        'top1_FDE': float(top_fde.mean()),
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_scores = []
    all_trajs = []
    all_gt = []

    for batch in loader:
        out = model(batch)
        all_scores.append(out['pred_scores'].detach().cpu())
        all_trajs.append(out['pred_trajs'].detach().cpu())
        all_gt.append(batch['input_dict']['center_gt_trajs'].detach().cpu())

    pred_scores = torch.cat(all_scores, dim=0)
    pred_trajs = torch.cat(all_trajs, dim=0)
    gt = torch.cat(all_gt, dim=0)

    return metrics_from_preds(pred_scores, pred_trajs, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-roots', type=str, required=True)
    ap.add_argument('--fps', type=int, default=5)
    ap.add_argument('--history-steps', type=int, default=10)
    ap.add_argument('--pred-sec', type=int, default=5)

    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    # Patience 30 prevents premature stopping before the official
    # late-epoch learning-rate decays.
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--grad-clip', type=float, default=1000.0)

    # Official MTR dimensions.
    ap.add_argument('--d-model', type=int, default=256)
    ap.add_argument('--decoder-d-model', type=int, default=512)
    ap.add_argument('--map-d-model', type=int, default=256)

    ap.add_argument('--mlp-dim', type=int, default=256)
    ap.add_argument('--map-mlp-dim', type=int, default=64)
    ap.add_argument('--map-mlp-layers', type=int, default=5)
    ap.add_argument('--map-pre-mlp-layers', type=int, default=3)

    ap.add_argument('--num-heads', type=int, default=8)
    ap.add_argument('--encoder-layers', type=int, default=3)
    ap.add_argument('--decoder-layers', type=int, default=3)

    ap.add_argument('--num-queries', type=int, default=64)
    ap.add_argument('--num-modes', type=int, default=6)
    ap.add_argument('--nms-dist-thresh', type=float, default=2.5)
    ap.add_argument('--num-waypoint-map-polylines', type=int, default=128)
    ap.add_argument('--num-base-map-polylines', type=int, default=256)
    ap.add_argument('--no-control', action='store_true')
    ap.add_argument('--no-wz-map', action='store_true')
    ap.add_argument('--no-worker-map', action='store_true')

    ap.add_argument('--max-agents', type=int, default=20)
    ap.add_argument('--max-lanes', type=int, default=74)
    ap.add_argument('--max-points', type=int, default=234)
    ap.add_argument('--max-lane-polylines', type=int, default=768)
    ap.add_argument('--polyline-points', type=int, default=20)

    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--limit-val', type=int, default=0)
    ap.add_argument('--limit-test', type=int, default=0)

    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--run-tag', type=str, default='workzone_mtr_finalpt')
    args = ap.parse_args()

    seed_all(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for official MTR ops.')

    roots = parse_roots(args.data_roots)

    repo_root = Path(__file__).resolve().parents[1]
    out_root = repo_root / 'output' / 'workzone_mtr' / args.run_tag
    out_root.mkdir(parents=True, exist_ok=False)

    train_ds = WorkZoneMTRDataset(
        roots, 'train', fps=args.fps,
        history_steps=args.history_steps,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        max_lane_polylines=args.max_lane_polylines,
        polyline_points=args.polyline_points,
        include_control=not args.no_control,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=args.limit_train,
    )
    val_ds = WorkZoneMTRDataset(
        roots, 'val', fps=args.fps,
        history_steps=args.history_steps,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        max_lane_polylines=args.max_lane_polylines,
        polyline_points=args.polyline_points,
        include_control=not args.no_control,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=args.limit_val,
    )
    test_ds = WorkZoneMTRDataset(
        roots, 'test', fps=args.fps,
        history_steps=args.history_steps,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        max_lane_polylines=args.max_lane_polylines,
        polyline_points=args.polyline_points,
        include_control=not args.no_control,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=args.limit_test,
    )

    roots_tag = '__'.join(root.name for root in roots)

    args.intention_relpath = (
        f'data/workzone/intention_points_{roots_tag}_'
        f'h{args.history_steps}_'
        f'f{args.pred_sec * args.fps}_'
        f'n{len(train_ds)}_'
        f'k{args.num_queries}_'
        f'seed{args.seed}.pkl'
    )

    intention_file = repo_root / args.intention_relpath

    create_intention_points(
        train_ds,
        intention_file,
        args.num_queries,
        args.seed,
    )

    model_cfg = make_config(train_ds.agent_dim, train_ds.map_dim, args)
    model = MotionTransformer(model_cfg).cuda()

    print('[data] train', len(train_ds), 'val', len(val_ds), 'test', len(test_ds))
    print('[model] official MTR MotionTransformer')
    print(
        '[model dimensions]',
        'encoder',
        args.d_model,
        'decoder',
        args.decoder_d_model,
        'map_decoder',
        args.map_d_model,
    )
    print(
        '[map PointNet]',
        'channels',
        args.map_mlp_dim,
        'layers',
        args.map_mlp_layers,
        'pre_layers',
        args.map_pre_mlp_layers,
    )
    print(
        '[optimization]',
        'lr',
        args.lr,
        'decays',
        [22, 24, 26, 28],
        'factor',
        0.5,
        'vel_weight',
        0.5,
        'grad_clip',
        args.grad_clip,
    )
    print(
        '[queries]',
        args.num_queries,
        'output_modes',
        args.num_modes,
    )
    print(
        '[history]',
        args.history_steps,
        'agent_dim',
        train_ds.agent_dim,
    )
    print('[controls]', 'enabled' if not args.no_control else 'disabled')
    print(
        '[map]',
        'source_capacity',
        args.max_lane_polylines,
        'points_per_polyline',
        args.polyline_points,
        'base_budget',
        args.num_base_map_polylines,
        'waypoint_budget',
        args.num_waypoint_map_polylines,
        'map_dim',
        train_ds.map_dim,
    )
    print('[intention]', intention_file)
    print('[output]', out_root)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_workzone,
        pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_workzone,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_workzone,
        pin_memory=False,
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    official_decay_epochs = (22, 24, 26, 28)
    official_lr_decay = 0.5
    official_lr_clip = 1e-6

    def official_lr_multiplier(completed_epochs: int) -> float:
        multiplier = 1.0

        for decay_epoch in official_decay_epochs:
            if completed_epochs >= decay_epoch:
                multiplier *= official_lr_decay

        minimum_multiplier = official_lr_clip / args.lr
        return max(multiplier, minimum_multiplier)

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=official_lr_multiplier,
    )

    best = float('inf')
    bad = 0
    log = []

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        t0 = time.time()

        for i, batch in enumerate(train_loader, start=1):
            loss, tb, disp = model(batch)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            losses.append(float(loss.item()))

            if i == 1 or i % 50 == 0 or i == len(train_loader):
                print(f'[ep{ep:03d}] batch {i}/{len(train_loader)} loss={float(loss.item()):.4f}', flush=True)

        sched.step()

        val_m = evaluate(model, val_loader, torch.device('cuda'))
        train_loss = float(np.mean(losses))
        row = {'epoch': ep, 'train_loss': train_loss, **{f'val_{k}': v for k, v in val_m.items()}}
        log.append(row)

        mark = '*' if val_m['minADE'] < best else ' '
        print(
            f'[ep{ep:03d}]{mark} loss={train_loss:.4f} '
            f'lr={opt.param_groups[0]["lr"]:.2e} '
            f'val minADE={val_m["minADE"]:.3f} minFDE={val_m["minFDE"]:.3f} '
            f'P90={val_m["P90_ADE"]:.3f} P95={val_m["P95_ADE"]:.3f} '
            f'top1ADE={val_m["top1_ADE"]:.3f} top1FDE={val_m["top1_FDE"]:.3f} '
            f'time={(time.time()-t0):.1f}s',
            flush=True,
        )

        if val_m['minADE'] < best:
            best = val_m['minADE']
            bad = 0
            torch.save(
                {
                    'model': model.state_dict(),
                    'model_cfg': model_cfg,
                    'args': vars(args),
                    'val_metrics': val_m,
                },
                out_root / 'best.pt',
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f'early stop @ ep{ep} best val minADE={best:.3f}')
                break

        (out_root / 'train_log.json').write_text(json.dumps(log, indent=2), encoding='utf-8')

    ckpt = torch.load(out_root / 'best.pt', map_location='cpu')
    model.load_state_dict(ckpt['model'])
    model.cuda()

    test_m = evaluate(model, test_loader, torch.device('cuda'))
    (out_root / 'metrics_test.json').write_text(json.dumps(test_m, indent=2), encoding='utf-8')

    print(
        f'[TEST] minADE_6={test_m["minADE"]:.3f} minFDE_6={test_m["minFDE"]:.3f} '
        f'P90={test_m["P90_ADE"]:.3f} P95={test_m["P95_ADE"]:.3f} '
        f'top1ADE={test_m["top1_ADE"]:.3f} top1FDE={test_m["top1_FDE"]:.3f}'
    )
    print('saved:', out_root)


if __name__ == '__main__':
    main()