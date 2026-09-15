from __future__ import annotations

import re
from pathlib import Path
from release_paths import data_path, external_path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


def parse_key_from_path(path: Path):
    participant = None
    scenario = None
    for part in path.parts:
        if re.fullmatch(r"P\d+", part):
            participant = part
        if re.fullmatch(r"S\d+_.+", part):
            scenario = part
    return participant, scenario


def datetime_series_to_epoch_seconds(series):
    """
    Robust timestamp parser for gaze files.

    Handles:
      - Unix seconds
      - Unix milliseconds
      - strings containing unix-like timestamps
      - normal datetime strings
    """
    s = pd.Series(series)

    num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)

    if np.isfinite(num).sum() < max(3, 0.1 * len(num)):
        extracted = s.astype(str).str.extract(r"(\d{10,}(?:\.\d+)?)")[0]
        num = pd.to_numeric(extracted, errors="coerce").to_numpy(dtype=np.float64)

    valid = np.isfinite(num)
    if valid.sum() >= 3:
        med = float(np.nanmedian(num[valid]))

        if med > 1e17:
            num = num / 1e9
        elif med > 1e14:
            num = num / 1e6
        elif med > 1e11:
            num = num / 1e3
        elif med > 1e9:
            num = num
        else:
            num = None

        if num is not None:
            valid2 = np.isfinite(num)
            med2 = np.nanmedian(num[valid2])
            if valid2.sum() >= 3 and 1577836800 < med2 < 2051222400:
                return num

    dt = pd.to_datetime(s, errors="coerce")
    if dt.notna().sum() == 0:
        return None

    try:
        if dt.dt.tz is None:
            dt = dt.dt.tz_localize("America/New_York", nonexistent="NaT", ambiguous="NaT")
        dt = dt.dt.tz_convert("UTC")
    except Exception:
        return None

    mask = dt.notna().to_numpy()
    if mask.sum() == 0:
        return None

    vals = np.full(len(dt), np.nan, dtype=np.float64)
    vals[mask] = np.array([x.timestamp() for x in dt[mask]], dtype=np.float64)
    return vals


def load_gaze_file(path: Path):
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if not {"gaze_x", "gaze_y"}.issubset(set(df.columns)):
        return None

    candidate_time_cols = [
        "pc_timestamp_str",
        "pc_timestamp",
        "timestamp_str",
        "timestamp",
        "time",
        "beam_timestamp",
        "beam_time",
    ]

    ts = None
    used_col = None
    for c in candidate_time_cols:
        if c not in df.columns:
            continue
        cand = datetime_series_to_epoch_seconds(df[c])
        if cand is None:
            continue
        valid = np.isfinite(cand)
        if valid.sum() < 5:
            continue
        ts = cand
        used_col = c
        break

    if ts is None:
        return None

    SCREEN_W = 1920.0
    SCREEN_H = 1080.0

    gx_raw = pd.to_numeric(df["gaze_x"], errors="coerce").to_numpy(dtype=np.float32)
    gy_raw = pd.to_numeric(df["gaze_y"], errors="coerce").to_numpy(dtype=np.float32)

    inside_screen = (
        np.isfinite(gx_raw)
        & np.isfinite(gy_raw)
        & (gx_raw >= 0)
        & (gx_raw <= SCREEN_W - 1)
        & (gy_raw >= 0)
        & (gy_raw <= SCREEN_H - 1)
    )

    gx = (gx_raw / SCREEN_W - 0.5) * 2.0
    gy = (gy_raw / SCREEN_H - 0.5) * 2.0

    if "confidence" in df.columns:
        conf_s = df["confidence"].astype(str).str.lower()
        conf = np.zeros(len(df), dtype=np.float32)
        conf[conf_s.str.contains("high", na=False).to_numpy()] = 1.0
        conf[conf_s.str.contains("medium", na=False).to_numpy()] = 0.5
        conf[conf_s.str.contains("low", na=False).to_numpy()] = 0.25
    else:
        conf = np.isfinite(gx).astype(np.float32)

    valid = np.isfinite(ts) & inside_screen & np.isfinite(gx) & np.isfinite(gy) & (conf > 0)
    if valid.sum() < 5:
        return None

    ts = ts[valid]
    feat = np.stack([gx[valid], gy[valid], conf[valid]], axis=1).astype(np.float32)

    order = np.argsort(ts)
    return {
        "t": ts[order],
        "feat": feat[order],
        "path": str(path),
        "time_col": used_col,
    }


def build_gaze_index(user_root: Path):
    index = {}
    if user_root is None or not user_root.exists():
        print("[gaze] user root missing:", user_root)
        return index

    files = sorted(user_root.rglob("gaze_data.csv"))
    print(f"[gaze] found gaze files: {len(files)}")

    for p in files:
        participant, scenario = parse_key_from_path(p)
        if participant is None or scenario is None:
            continue

        data = load_gaze_file(p)
        if data is None:
            continue

        key = (participant, scenario)
        if key not in index or len(data["t"]) > len(index[key]["t"]):
            index[key] = data

    print(f"[gaze] usable participant/scenario pairs: {len(index)}")
    return index


def query_gaze(gaze_index, meta, T_obs, fps):
    out = np.zeros((T_obs, 3), dtype=np.float32)

    participant = meta.get("participant")
    scenario = meta.get("scenario")
    t_anchor = meta.get("t_anchor", None)

    if participant is None or scenario is None or t_anchor is None:
        return out

    key = (participant, scenario)
    if key not in gaze_index:
        return out

    g = gaze_index[key]
    ts = g["t"]
    feat = g["feat"]

    obs_times = np.array(
        [float(t_anchor) - (T_obs - 1 - i) / float(fps) for i in range(T_obs)],
        dtype=np.float64,
    )

    if obs_times.max() < ts.min() - 1.0 or obs_times.min() > ts.max() + 1.0:
        return out

    idx = np.searchsorted(ts, obs_times)
    for i, j in enumerate(idx):
        cand = []
        if 0 <= j < len(ts):
            cand.append(j)
        if 0 <= j - 1 < len(ts):
            cand.append(j - 1)
        if not cand:
            continue

        best = min(cand, key=lambda k: abs(ts[k] - obs_times[i]))
        if abs(ts[best] - obs_times[i]) <= 0.50:
            out[i] = feat[best]

    return out


def agent_feature_dim(mode="summary", k_agents=8):
    if mode == "summary":
        return 12
    if mode == "topk":
        return int(k_agents) * 11
    raise ValueError(f"Unknown agent mode: {mode}")


def agent_summary(sample):
    """
    Original compact 12D nearest-agent/count summary.

    Output per timestep:
      nearest 3 agents: rel_x, rel_y, distance
      counts within 10m, 20m, 50m
    """
    return agent_features(sample, mode="summary", k_agents=3)


def agent_features(sample, mode="summary", k_agents=8):
    """
    Builds agent context features.

    mode="summary":
        Current lightweight hand-crafted 12D summary.

    mode="topk":
        Richer nearest-K representation.
        For each of K nearest agents, stores 11 values:

        [rel_x/50, rel_y/50,
         vx/15, vy/15,
         sin(yaw), cos(yaw),
         speed/15,
         dist/50,
         type_static_worker, type_dynamic_worker, type_vehicle]

        Output shape:
          summary -> [T, 12]
          topk    -> [T, K*11]
    """
    if "agent_hist" not in sample or "agent_mask" not in sample:
        T = sample["ego_hist"].shape[0]
        return torch.zeros(T, agent_feature_dim(mode, k_agents))

    ego = sample["ego_hist"].float()
    agents = sample["agent_hist"].float()
    mask = sample["agent_mask"].bool()

    T = ego.shape[0]
    ego_xy = ego[:, :2]

    if mode == "summary":
        out = torch.zeros(T, 12)

        for t in range(T):
            valid = mask[t]
            if valid.sum() == 0:
                continue

            xy = agents[t, valid, :2]
            rel = xy - ego_xy[t:t+1]
            dist = torch.linalg.norm(rel, dim=1)

            order = torch.argsort(dist)
            rel = rel[order]
            dist = dist[order]

            for k in range(min(3, rel.shape[0])):
                out[t, 3*k + 0] = rel[k, 0] / 50.0
                out[t, 3*k + 1] = rel[k, 1] / 50.0
                out[t, 3*k + 2] = dist[k] / 50.0

            out[t, 9] = (dist < 10).float().sum() / 10.0
            out[t, 10] = (dist < 20).float().sum() / 10.0
            out[t, 11] = (dist < 50).float().sum() / 10.0

        return out

    if mode == "topk":
        k_agents = int(k_agents)
        out = torch.zeros(T, k_agents * 11)

        for t in range(T):
            valid = mask[t]
            if valid.sum() == 0:
                continue

            valid_agents = agents[t, valid]
            xy = valid_agents[:, :2]
            rel = xy - ego_xy[t:t+1]
            dist = torch.linalg.norm(rel, dim=1)

            order = torch.argsort(dist)[:k_agents]
            valid_agents = valid_agents[order]
            rel = rel[order]
            dist = dist[order]

            n = valid_agents.shape[0]
            for k in range(n):
                a = valid_agents[k]

                rel_x = rel[k, 0] / 50.0
                rel_y = rel[k, 1] / 50.0
                vx = a[2] / 15.0
                vy = a[3] / 15.0
                yaw = a[4]
                speed = a[5] / 15.0
                dist_n = dist[k] / 50.0

                # agent_hist columns:
                # x,y,vx,vy,yaw,spd,dist,type_static_worker,type_dynamic_worker,type_vehicle,valid
                type_static_worker = a[7]
                type_dynamic_worker = a[8]
                type_vehicle = a[9]

                j = k * 11
                out[t, j:j+11] = torch.stack([
                    rel_x,
                    rel_y,
                    vx,
                    vy,
                    torch.sin(yaw),
                    torch.cos(yaw),
                    speed,
                    dist_n,
                    type_static_worker,
                    type_dynamic_worker,
                    type_vehicle,
                ])

        return out

    raise ValueError(f"Unknown agent mode: {mode}. Use 'summary' or 'topk'.")








def load_control_file(path: Path):
    """
    Load ego driver controls while preserving the scene timestep timeline.

    Critical rule:
      Do NOT drop invalid rows before indexing with sample_idx.

    This version first tries to create one control row per frame/time by grouping
    the raw scene CSV by a frame/time column and taking the finite ego controls
    within each timestep. Missing controls are interpolated/filled.

    This fixes Lap2, where dropping NaN rows can make ctrl_len shorter than
    sample_idx + T_obs.
    """
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    control_cols = ["steering", "throttle", "brake"]
    if not set(control_cols).issubset(set(df.columns)):
        return None

    for c in control_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    valid_any = df[control_cols].notna().any(axis=1)
    valid_all = df[control_cols].notna().all(axis=1)

    if int(valid_any.sum()) < 10:
        return None

    def _clean_control_frame(cdf: pd.DataFrame) -> np.ndarray:
        cdf = cdf[control_cols].copy()
        for c in control_cols:
            cdf[c] = pd.to_numeric(cdf[c], errors="coerce")

        cdf = (
            cdf.interpolate(axis=0, limit_direction="both")
               .ffill()
               .bfill()
               .fillna(0.0)
        )

        arr = cdf.to_numpy(dtype=np.float32)

        arr[:, 0] = np.clip(arr[:, 0], -1.0, 1.0)  # steering
        arr[:, 1] = np.clip(arr[:, 1], 0.0, 1.0)   # throttle
        arr[:, 2] = np.clip(arr[:, 2], 0.0, 1.0)   # brake

        return arr

    # First choice: one row per timestep/frame.
    # This preserves the indexing used by sample_idx.
    time_candidates = [
        "frame",
        "frame_id",
        "frame_idx",
        "frame_num",
        "timestep",
        "time_step",
        "step",
        "tick",
        "sim_frame",
        "sim_time",
        "timestamp",
        "time",
        "t",
        "seconds",
        "elapsed_time",
    ]

    for tc in time_candidates:
        if tc not in df.columns:
            continue

        tnum = pd.to_numeric(df[tc], errors="coerce")
        if tnum.notna().sum() < 10:
            continue

        tmp = df.loc[tnum.notna(), [tc] + control_cols].copy()
        tmp["__time__"] = pd.to_numeric(tmp[tc], errors="coerce")
        tmp = tmp.dropna(subset=["__time__"])

        if len(tmp) < 10:
            continue

        # Group all rows at the same timestep. Pandas mean skips NaN, so if only
        # the ego row has controls, that ego control is retained.
        grouped = (
            tmp.groupby("__time__", sort=True)[control_cols]
               .mean(numeric_only=True)
               .reset_index(drop=True)
        )

        if len(grouped) >= 10 and grouped[control_cols].notna().any(axis=1).sum() >= 10:
            return _clean_control_frame(grouped)

    # Second choice: actor-id grouping, preserving all rows for the controlled actor.
    preferred_id_cols = [
        "id",
        "agent_id",
        "track_id",
        "actor_id",
        "vehicle_id",
        "object_id",
        "ped_id",
        "person_id",
    ]

    id_candidates = []
    for c in preferred_id_cols:
        if c in df.columns:
            id_candidates.append(c)

    for c in df.columns:
        cl = str(c).lower()
        bad_id = any(x in cl for x in ["road", "lane", "edge", "section", "scenario", "wz"])
        looks_like_id = cl == "id" or cl.endswith("_id") or cl in {"actorid", "trackid", "vehicleid"}
        if looks_like_id and not bad_id and c not in id_candidates:
            id_candidates.append(c)

    for id_col in id_candidates:
        try:
            counts = df.loc[valid_any].groupby(df.loc[valid_any, id_col]).size()
        except Exception:
            continue

        if len(counts) == 0:
            continue

        counts = counts.sort_values(ascending=False)
        best_id = counts.index[0]
        best_count = int(counts.iloc[0])

        if best_count < 10:
            continue

        try:
            ego_mask = df[id_col] == best_id
        except Exception:
            ego_mask = df[id_col].astype(str) == str(best_id)

        ego_rows = df.loc[ego_mask].copy()

        if len(ego_rows) < 10:
            continue

        # Sort ego rows by frame/time if possible.
        for tc in time_candidates:
            if tc in ego_rows.columns:
                sort_key = pd.to_numeric(ego_rows[tc], errors="coerce")
                if sort_key.notna().sum() >= max(3, 0.5 * len(ego_rows)):
                    ego_rows = ego_rows.assign(__sort_key__=sort_key)
                    ego_rows = ego_rows.sort_values("__sort_key__").drop(columns=["__sort_key__"])
                    break

        return _clean_control_frame(ego_rows)

    # Last fallback: old behavior. This may be short, but avoids crashing.
    if int(valid_all.sum()) < 10:
        return None

    ctrl = df.loc[valid_all, control_cols].to_numpy(dtype=np.float32)
    ctrl[:, 0] = np.clip(ctrl[:, 0], -1.0, 1.0)
    ctrl[:, 1] = np.clip(ctrl[:, 1], 0.0, 1.0)
    ctrl[:, 2] = np.clip(ctrl[:, 2], 0.0, 1.0)
    return ctrl


def build_control_index(prep_root: Path, fps: int):



    """



    Builds:



      scene_id -> control array







    Example scene_id:



      P10_S1_normal_WZ1







    Looks under:



      <prep_root>/<fps>hz/rawdata/**/<scene_id>.csv



    """



    index = {}



    prep_root = Path(prep_root)



    raw_root = prep_root / f"{fps}hz" / "rawdata"







    if not raw_root.exists():



        print("[control] raw root missing:", raw_root)



        return index







    files = sorted(raw_root.rglob("*.csv"))



    for p in files:



        ctrl = load_control_file(p)



        if ctrl is None:



            continue



        index[p.stem] = ctrl







    print(f"[control] usable scene control files: {len(index)}")



    return index











def query_control(control_index, meta, T_obs):



    """



    Align controls to one processed sample using meta["scene_id"] and meta["sample_idx"].







    Important:



      Uses only observed past control rows:



        sample_idx : sample_idx + T_obs







      Does NOT use future steering/throttle/brake.



    """



    out = np.zeros((T_obs, 3), dtype=np.float32)







    scene_id = meta.get("scene_id")



    sample_idx = meta.get("sample_idx", None)







    if scene_id is None or sample_idx is None:



        return out







    if scene_id not in control_index:



        return out







    ctrl = control_index[scene_id]



    start = int(sample_idx)



    end = start + int(T_obs)







    if start < 0 or start >= len(ctrl):



        return out







    chunk = ctrl[start:min(end, len(ctrl))]



    out[:len(chunk)] = chunk



    return out




# ======================================================================================
# Rich-map feature helpers
# ======================================================================================

RICH_CENTER_PER_LANE_DIM = 9
RICH_BOUNDARY_PER_LANE_DIM = 6
RICH_TOPOLOGY_PER_LANE_DIM = 6
WORKER_POINT_DIM = 3

FEATURE_ALIASES = {
    "centerline": "map_center",
    "centerlines": "map_center",
    "rich_center": "map_center",
    "rich_lane": "map_center",
    "rich_lanes": "map_center",
    "map": "map_center",

    "boundary": "map_boundary",
    "boundaries": "map_boundary",
    "rich_boundary": "map_boundary",

    "topology": "map_topology",
    "graph": "map_topology",
    "edges": "map_topology",
    "rich_topology": "map_topology",

    "worker": "wz_worker",
    "workers": "wz_worker",
    "wz_workers": "wz_worker",
    "rich_worker": "wz_worker",
}


def canonical_context_feature(name: str) -> str:
    name = str(name).strip().lower()
    return FEATURE_ALIASES.get(name, name)


def _repeat_static_feature(vec: torch.Tensor, T: int) -> torch.Tensor:
    vec = vec.float().reshape(1, -1)
    return vec.repeat(T, 1)


def _safe_tensor(sample, key, default=None):
    if key not in sample:
        return default
    x = sample[key]
    if isinstance(x, torch.Tensor):
        return x
    try:
        return torch.as_tensor(x)
    except Exception:
        return default


def _lane_scores(sample):
    lane_feat = _safe_tensor(sample, "lane_feat")
    lane_point_mask = _safe_tensor(sample, "lane_point_mask")
    lane_mask = _safe_tensor(sample, "lane_mask")

    if lane_feat is None or lane_point_mask is None or lane_mask is None:
        return None, None, None

    lane_feat = lane_feat.float()
    lane_point_mask = lane_point_mask.bool()
    lane_mask = lane_mask.bool()

    if lane_feat.ndim != 3 or lane_feat.shape[-1] < 8:
        return None, None, None

    L = lane_feat.shape[0]
    scores = torch.full((L,), float("inf"))

    for i in range(L):
        if not lane_mask[i]:
            continue
        pm = lane_point_mask[i]
        if pm.sum() == 0:
            continue
        xy = lane_feat[i, pm, :2]
        scores[i] = torch.linalg.norm(xy, dim=-1).min()

    return lane_feat, lane_point_mask, scores


def _select_nearest_lanes(sample, map_k: int):
    lane_feat, lane_point_mask, scores = _lane_scores(sample)
    if lane_feat is None:
        return [], None, None

    valid = torch.isfinite(scores)
    if valid.sum() == 0:
        return [], lane_feat, lane_point_mask

    idx = torch.argsort(scores)[:int(map_k)]
    idx = [int(i.item()) for i in idx if torch.isfinite(scores[i])]
    return idx, lane_feat, lane_point_mask


def _nearest_point_index(lane_feat: torch.Tensor, lane_point_mask: torch.Tensor, lane_i: int):
    pm = lane_point_mask[lane_i].bool()
    if pm.sum() == 0:
        return None

    valid_idx = torch.nonzero(pm, as_tuple=False).reshape(-1)
    xy = lane_feat[lane_i, valid_idx, :2]
    d = torch.linalg.norm(xy, dim=-1)
    best_local = int(torch.argmin(d).item())
    return int(valid_idx[best_local].item())


def rich_map_center_features(sample, T: int, map_k: int = 16) -> torch.Tensor:
    map_k = int(map_k)
    out = torch.zeros((map_k, RICH_CENTER_PER_LANE_DIM), dtype=torch.float32)

    idxs, lane_feat, lane_point_mask = _select_nearest_lanes(sample, map_k)
    if lane_feat is None:
        return _repeat_static_feature(out.reshape(-1), T)

    lane_cont_attr = _safe_tensor(sample, "lane_cont_attr")
    lane_attr = _safe_tensor(sample, "lane_attr")
    point_max = max(1, int(lane_feat.shape[1]))

    for slot, lane_i in enumerate(idxs[:map_k]):
        pidx = _nearest_point_index(lane_feat, lane_point_mask, lane_i)
        if pidx is None:
            continue

        lf = lane_feat[lane_i, pidx].float()
        xy = lf[:2]
        tan = lf[2:4]
        dist = torch.linalg.norm(xy)

        point_count = 0.0
        width = 0.0
        if lane_cont_attr is not None and lane_cont_attr.ndim == 2 and lane_i < lane_cont_attr.shape[0]:
            point_count = float(lane_cont_attr[lane_i, 0].item()) / float(point_max)
            width = float(lane_cont_attr[lane_i, 4].item()) / 5.0

        is_driving = 0.0
        if lane_attr is not None and lane_attr.ndim == 2 and lane_i < lane_attr.shape[0] and lane_attr.shape[1] > 5:
            is_driving = float(lane_attr[lane_i, 5].item())

        out[slot, 0] = xy[0] / 100.0
        out[slot, 1] = xy[1] / 100.0
        out[slot, 2] = tan[0]
        out[slot, 3] = tan[1]
        out[slot, 4] = dist / 100.0
        out[slot, 5] = point_count
        out[slot, 6] = width
        out[slot, 7] = is_driving
        out[slot, 8] = 1.0

    return _repeat_static_feature(out.reshape(-1), T)


def rich_map_boundary_features(sample, T: int, map_k: int = 16, true_only: bool = True) -> torch.Tensor:
    map_k = int(map_k)
    out = torch.zeros((map_k, RICH_BOUNDARY_PER_LANE_DIM), dtype=torch.float32)

    idxs, lane_feat, lane_point_mask = _select_nearest_lanes(sample, map_k)
    if lane_feat is None:
        return _repeat_static_feature(out.reshape(-1), T)

    boundary_source = _safe_tensor(sample, "lane_boundary_source")
    if boundary_source is None:
        return _repeat_static_feature(out.reshape(-1), T)

    boundary_source = boundary_source.long()

    for slot, lane_i in enumerate(idxs[:map_k]):
        pidx = _nearest_point_index(lane_feat, lane_point_mask, lane_i)
        if pidx is None:
            continue

        src = int(boundary_source[lane_i].item()) if lane_i < boundary_source.shape[0] else 0
        is_true = 1.0 if src == 1 else 0.0

        if true_only and src != 1:
            continue

        lf = lane_feat[lane_i, pidx].float()
        out[slot, 0] = lf[4] / 5.0
        out[slot, 1] = lf[5] / 5.0
        out[slot, 2] = lf[6] / 5.0
        out[slot, 3] = lf[7] / 5.0
        out[slot, 4] = is_true
        out[slot, 5] = 1.0

    return _repeat_static_feature(out.reshape(-1), T)


def rich_map_topology_features(sample, T: int, map_k: int = 16) -> torch.Tensor:
    map_k = int(map_k)
    out = torch.zeros((map_k, RICH_TOPOLOGY_PER_LANE_DIM), dtype=torch.float32)

    idxs, lane_feat, lane_point_mask = _select_nearest_lanes(sample, map_k)
    if lane_feat is None:
        return _repeat_static_feature(out.reshape(-1), T)

    edge_index = _safe_tensor(sample, "lane_edge_index")
    edge_type = _safe_tensor(sample, "lane_edge_type")
    edge_mask = _safe_tensor(sample, "lane_edge_mask")

    if edge_index is None or edge_type is None or edge_mask is None:
        return _repeat_static_feature(out.reshape(-1), T)

    edge_index = edge_index.long()
    edge_type = edge_type.long()
    edge_mask = edge_mask.bool()

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        return _repeat_static_feature(out.reshape(-1), T)

    src = edge_index[0, edge_mask]
    dst = edge_index[1, edge_mask]
    typ = edge_type[edge_mask]

    for slot, lane_i in enumerate(idxs[:map_k]):
        is_src = src == lane_i
        is_dst = dst == lane_i

        succ = ((is_src) & (typ == 0)).float().sum()
        pred = ((is_src) & (typ == 1)).float().sum()
        left = ((is_src) & (typ == 2)).float().sum()
        right = ((is_src) & (typ == 3)).float().sum()
        degree = is_src.float().sum() + is_dst.float().sum()

        out[slot, 0] = succ / 4.0
        out[slot, 1] = pred / 4.0
        out[slot, 2] = left / 2.0
        out[slot, 3] = right / 2.0
        out[slot, 4] = degree / 8.0
        out[slot, 5] = 1.0

    return _repeat_static_feature(out.reshape(-1), T)


def rich_wz_worker_features(sample, T: int, worker_max: int = 2) -> torch.Tensor:
    worker_max = int(worker_max)
    out = torch.zeros((worker_max, WORKER_POINT_DIM), dtype=torch.float32)

    workers = _safe_tensor(sample, "wz_worker_feat")
    if workers is None:
        return _repeat_static_feature(out.reshape(-1), T)

    workers = workers.float()
    n = min(worker_max, int(workers.shape[0]))

    for i in range(n):
        if workers.shape[1] < 3:
            continue
        out[i, 0] = workers[i, 0] / 100.0
        out[i, 1] = workers[i, 1] / 100.0
        out[i, 2] = workers[i, 2]

    return _repeat_static_feature(out.reshape(-1), T)


def build_control_index_for_split(prep_root: Path, fps: int, split_dir: Path):
    prep_root = Path(prep_root)
    split_s = str(split_dir).lower()

    if "lap2" in split_s:
        raw_roots = [
            # Full Lap2 model-cache scenes. Correct source for sample_idx alignment.
            prep_root / "lap2_model_cache" / f"{fps}hz" / "scenes_rich_lap2",

            # Usually missing, kept as fallback.
            prep_root / "lap2_model_cache" / f"{fps}hz" / "rawdata",

            # Cropped visualization/event scenes. Fallback only.
            external_path('aman_outputs', "scenes_rich_lap2"),
        ]
    else:
        raw_roots = [
            prep_root / f"{fps}hz" / "rawdata",
        ]

    index = {}

    for raw_root in raw_roots:
        if not raw_root.exists():
            print("[control] raw root missing:", raw_root)
            continue

        files = sorted(raw_root.rglob("*.csv"))
        for p in files:
            ctrl = load_control_file(p)
            if ctrl is None:
                continue

            # If duplicates exist, keep the longest timeline.
            # This prevents cropped Aman_Outputs CSVs from replacing full cache CSVs.
            old = index.get(p.stem)
            if old is None or len(ctrl) > len(old):
                index[p.stem] = ctrl

    print(f"[control] usable scene control files: {len(index)} for split {split_dir}")
    return index




# ======================================================================================
# Self-contained final .pt feature readers
# ======================================================================================

def _sample_has_key(path: Path, key: str) -> bool:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    except Exception:
        return False
    return key in obj


def _pt_control_features(sample, T: int) -> torch.Tensor:
    if "control_hist" not in sample:
        raise KeyError("Requested control from final .pt, but sample has no control_hist.")

    x = sample["control_hist"].float()
    if x.ndim != 2 or x.shape[0] != T or x.shape[1] < 3:
        raise ValueError(f"Bad control_hist shape: expected [T,>=3] with T={T}, got {tuple(x.shape)}")

    x = torch.nan_to_num(x[:, :3], nan=0.0, posinf=0.0, neginf=0.0)
    return x


def _pt_gaze_features(sample, T: int) -> torch.Tensor:
    if "gaze_feat" not in sample:
        raise KeyError("Requested gaze from final .pt, but sample has no gaze_feat.")

    x = sample["gaze_feat"].float()
    if x.ndim != 2 or x.shape[0] != T or x.shape[1] < 3:
        raise ValueError(f"Bad gaze_feat shape: expected [T,>=3] with T={T}, got {tuple(x.shape)}")

    x = torch.nan_to_num(x[:, :3], nan=0.0, posinf=0.0, neginf=0.0)
    return x


def _pt_compact_lane_features(sample, T: int) -> torch.Tensor:
    """
    Final-pt-only compact lane feature.

    Output [T,3]:
      nearest lane point x_rel / 100
      nearest lane point y_rel / 100
      nearest lane tangent angle / pi

    This avoids LaneAware/external lane files. It uses only lane_feat/lane_point_mask/lane_mask
    already stored inside the final .pt.
    """
    out = torch.zeros(T, 3, dtype=torch.float32)

    lane_feat = _safe_tensor(sample, "lane_feat")
    lane_point_mask = _safe_tensor(sample, "lane_point_mask")
    lane_mask = _safe_tensor(sample, "lane_mask")

    if lane_feat is None or lane_point_mask is None or lane_mask is None:
        return out

    lane_feat = lane_feat.float()
    lane_point_mask = lane_point_mask.bool()
    lane_mask = lane_mask.bool()

    if lane_feat.ndim != 3 or lane_feat.shape[-1] < 4:
        return out

    best_dist = None
    best_vec = None

    L = lane_feat.shape[0]
    for li in range(L):
        if li >= lane_mask.shape[0] or not bool(lane_mask[li]):
            continue

        pm = lane_point_mask[li]
        if pm.sum() == 0:
            continue

        pts = lane_feat[li, pm, :]
        xy = pts[:, :2]
        d = torch.linalg.norm(xy, dim=-1)
        j = int(torch.argmin(d).item())
        dist = float(d[j].item())

        if best_dist is None or dist < best_dist:
            lf = pts[j]
            tx = float(lf[2].item())
            ty = float(lf[3].item())
            angle = float(torch.atan2(torch.tensor(ty), torch.tensor(tx)).item())
            best_dist = dist
            best_vec = torch.tensor(
                [float(lf[0].item()) / 100.0, float(lf[1].item()) / 100.0, angle / 3.141592653589793],
                dtype=torch.float32,
            )

    if best_vec is not None:
        out[:] = best_vec.view(1, 3)

    return out


class ContextDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        features,
        fps: int,
        prep_root: Path,
        user_root: Path | None,
        agent_mode: str = "summary",
        agent_k: int = 8,
        map_k: int = 16,
        worker_max: int = 2,
    ):
        self.split_dir = Path(split_dir)
        self.paths = sorted(self.split_dir.glob("*.pt"))
        self.features = {canonical_context_feature(f) for f in features}
        self.fps = fps
        self.prep_root = Path(prep_root)
        self.user_root = Path(user_root) if user_root is not None else None
        self.agent_mode = agent_mode
        self.agent_k = int(agent_k)
        self.map_k = int(map_k)
        self.worker_max = int(worker_max)

        if len(self.paths) == 0:
            raise RuntimeError(f"No .pt files found in {self.split_dir}")

        # Final self-contained datasets already contain control_hist/gaze_feat/lane/map tensors.
        # Prefer those stored .pt fields. Only fall back to external lookups for old non-final datasets.
        first_sample = None
        try:
            first_sample = torch.load(self.paths[0], map_location="cpu", weights_only=False)
        except TypeError:
            first_sample = torch.load(self.paths[0], map_location="cpu")
        except Exception:
            first_sample = {}

        self.use_pt_control = "control_hist" in first_sample
        self.use_pt_gaze = "gaze_feat" in first_sample
        self.use_pt_lane = (
            "lane_feat" in first_sample
            and "lane_point_mask" in first_sample
            and "lane_mask" in first_sample
        )

        self.gaze_index = {}
        if "gaze" in self.features:
            if self.use_pt_gaze:
                print(f"[final-pt] using gaze_feat from .pt for split {self.split_dir}")
            else:
                self.gaze_index = build_gaze_index(self.user_root)

        self.control_index = {}
        if "control" in self.features:
            if self.use_pt_control:
                print(f"[final-pt] using control_hist from .pt for split {self.split_dir}")
            else:
                self.control_index = build_control_index_for_split(self.prep_root, self.fps, self.split_dir)

        self.lane_ds = None
        if "lane" in self.features:
            if self.use_pt_lane:
                print(f"[final-pt] using lane_feat/lane_point_mask/lane_mask from .pt for compact lane split {self.split_dir}")
            else:
                try:
                    from LaneAware.lane_dataset import LaneDataset
                    rel_split = self.split_dir.relative_to(self.prep_root)
                    self.lane_ds = LaneDataset(str(rel_split), fps=fps, data_root=".")
                    print(f"[lane] loaded LaneDataset for {rel_split}, n={len(self.lane_ds)}")
                    if len(self.lane_ds) != len(self.paths):
                        print("[lane] WARNING: LaneDataset length differs from raw pt length.")
                except Exception as e:
                    print("[lane] FAILED to load LaneDataset:", repr(e))
                    self.lane_ds = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        sample = torch.load(path, map_location="cpu", weights_only=False)

        ego = sample["ego_hist"].float()
        T = ego.shape[0]

        parts = [ego]

        if "agent" in self.features:
            parts.append(agent_features(sample, mode=self.agent_mode, k_agents=self.agent_k))

        if "control" in self.features:
            if self.use_pt_control:
                parts.append(_pt_control_features(sample, T))
            else:
                meta = sample.get("meta", {})
                control_np = query_control(self.control_index, meta, T)
                parts.append(torch.from_numpy(control_np).float())

        if "lane" in self.features:
            if self.use_pt_lane:
                lane_feat = _pt_compact_lane_features(sample, T)
            else:
                lane_feat = torch.zeros(T, 3)
                if self.lane_ds is not None and idx < len(self.lane_ds):
                    try:
                        item = self.lane_ds[idx]
                        if "lane_feat_n" in item:
                            lane_feat = item["lane_feat_n"].float()
                        elif "ego_combined_n" in item and item["ego_combined_n"].shape[-1] >= ego.shape[-1] + 3:
                            lane_feat = item["ego_combined_n"][..., -3:].float()
                    except Exception:
                        pass
            parts.append(lane_feat)

        if "map_center" in self.features:
            parts.append(rich_map_center_features(sample, T, map_k=self.map_k))

        if "map_boundary" in self.features:
            parts.append(rich_map_boundary_features(sample, T, map_k=self.map_k, true_only=True))

        if "map_topology" in self.features:
            parts.append(rich_map_topology_features(sample, T, map_k=self.map_k))

        if "gaze" in self.features:
            if self.use_pt_gaze:
                parts.append(_pt_gaze_features(sample, T))
            else:
                meta = sample.get("meta", {})
                gaze_np = query_gaze(self.gaze_index, meta, T, self.fps)
                parts.append(torch.from_numpy(gaze_np).float())

        if "wz" in self.features:
            if "wz_feat" in sample:
                wz = sample["wz_feat"].float().reshape(-1)
                wz_rep = wz.unsqueeze(0).repeat(T, 1)
            else:
                wz_rep = torch.zeros(T, 15)
            parts.append(wz_rep)

        if "wz_worker" in self.features:
            parts.append(rich_wz_worker_features(sample, T, worker_max=self.worker_max))

        x = torch.cat(parts, dim=-1)

        return {
            "x": x,
            "ego_hist_m": ego,
            "future_xy_m": sample["future_xy"].float(),
            "name": path.name,
        }


def collate_ctx(batch):
    return {
        "x": torch.stack([b["x"] for b in batch], dim=0),
        "ego_hist_m": torch.stack([b["ego_hist_m"] for b in batch], dim=0),
        "future_xy_m": torch.stack([b["future_xy_m"] for b in batch], dim=0),
        "name": [b["name"] for b in batch],
    }


def fit_scaler(ds, batch_size=512, num_workers=0):
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_ctx,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
    )

    xs = []
    total = len(loader)

    for i, b in enumerate(loader, start=1):
        if i == 1 or i % 20 == 0 or i == total:
            print(f"[scaler] batch {i}/{total}", flush=True)
        xs.append(b["x"])

    x = torch.cat(xs, dim=0)
    mean = x.reshape(-1, x.shape[-1]).mean(dim=0)
    std = x.reshape(-1, x.shape[-1]).std(dim=0).clamp_min(1e-4)
    return mean, std

