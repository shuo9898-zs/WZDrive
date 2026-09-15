"""Normalization constants and helpers (runtime, applied in collate).

Scales chosen so most values fall within [-1, 1]:
    POS  = 30 m       (ego-frame x,y; ~75m max trajectory / ~P95 ~30m)
    VEL  = 15 m/s     (urban / work-zone speed limit ~50 km/h)
    DIST = 50 m       (top-K agents are typically within 50m of ego)

yaw is replaced by (sin(yaw), cos(yaw)) to remove ±π discontinuity.
one-hot type flags and validity flags are NOT scaled.
"""
from __future__ import annotations

import torch

POS_SCALE = 30.0
VEL_SCALE = 15.0
DIST_SCALE = 50.0


def normalize_ego(ego_hist: torch.Tensor) -> torch.Tensor:
    """[*, T, 6] -> [*, T, 7]   (x, y, vx, vy, sin_yaw, cos_yaw, speed)."""
    x, y, vx, vy, yaw, spd = ego_hist.unbind(-1)
    return torch.stack(
        [x / POS_SCALE, y / POS_SCALE,
         vx / VEL_SCALE, vy / VEL_SCALE,
         torch.sin(yaw), torch.cos(yaw),
         spd / VEL_SCALE],
        dim=-1,
    )


def normalize_agent(agent_hist: torch.Tensor) -> torch.Tensor:
    """[*, T, K, 11] -> [*, T, K, 12]
    in : x,y,vx,vy,yaw,spd,dist, t_static_w,t_dyn_w,t_veh, valid
    out: x,y,vx,vy,sin,cos,spd,dist, t_static_w,t_dyn_w,t_veh, valid
    """
    x, y, vx, vy, yaw, spd, dist, ts, td, tv, valid = agent_hist.unbind(-1)
    return torch.stack(
        [x / POS_SCALE, y / POS_SCALE,
         vx / VEL_SCALE, vy / VEL_SCALE,
         torch.sin(yaw), torch.cos(yaw),
         spd / VEL_SCALE,
         dist / DIST_SCALE,
         ts, td, tv, valid],
        dim=-1,
    )


def normalize_wz(wz_feat: torch.Tensor) -> torch.Tensor:
    """[*, P, 3]  scale xy only, keep validity flag."""
    out = wz_feat.clone()
    out[..., :2] = out[..., :2] / POS_SCALE
    return out


def normalize_xy(xy: torch.Tensor) -> torch.Tensor:
    return xy / POS_SCALE


def denormalize_xy(xy_norm: torch.Tensor) -> torch.Tensor:
    return xy_norm * POS_SCALE
