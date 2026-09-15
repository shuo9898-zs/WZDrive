"""
Context ablation GRU for WorkZone.

Feature construction lives in context_features.py.

This file:
  - trains GRU context ablations
  - predicts residual over a CV anchor
  - supports cv-mode last/smooth
  - supports agent modes:
      summary: old compact 12D hand summary
      topk:    raw top-K agent concatenation
      embed:   learned pooled low-dimensional top-K agent embedding
  - saves each run with feature/cv/agent/architecture/seed tags
  - refuses to overwrite an existing run directory
"""

from __future__ import annotations

import argparse
import json
import re
import random
from pathlib import Path
from release_paths import data_path, external_path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset

from data import metrics_per_horizon, fmt_metrics
from normalize import POS_SCALE
from context_features import ContextDataset, collate_ctx, fit_scaler


AGENT_RAW_DIM = 11

MAP_CENTER_PER_LANE_DIM = 9
MAP_BOUNDARY_PER_LANE_DIM = 6
MAP_TOPOLOGY_PER_LANE_DIM = 6
WORKER_POINT_DIM = 3

FEATURE_ORDER = [
    "ego",
    "agent",
    "control",
    "lane",
    "map_center",
    "map_boundary",
    "map_topology",
    "gaze",
    "wz",
    "wz_worker",
]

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


def canonical_feature_name(name: str) -> str:
    name = str(name).strip().lower()
    return FEATURE_ALIASES.get(name, name)




def cv_baseline_m(ego_hist_m, t_pred, fps, mode="smooth", n_avg=5, control_hist=None):
    """
    Anchor / rollout baseline in meters.

    Modes:
      none     : no anchor; model predicts absolute future directly
      smooth   : smoothed constant velocity anchor
      accel    : constant acceleration from recent motion
      unicycle : Trajectron++-style dynamic rollout using yaw-rate + acceleration
      bicycle  : kinematic bicycle using observed steering/throttle/brake held constant
    """
    pos = ego_hist_m[..., :2]
    B, T, _ = pos.shape
    last = pos[:, -1, :]
    dt = 1.0 / float(fps)

    steps = torch.arange(
        1,
        t_pred + 1,
        device=ego_hist_m.device,
        dtype=ego_hist_m.dtype,
    ).view(1, -1, 1)

    if mode == "none":
        return torch.zeros(B, t_pred, 2, device=ego_hist_m.device, dtype=ego_hist_m.dtype)

    if mode == "smooth":
        n = min(n_avg, T - 1)
        prev = pos[:, -1 - n, :]
        v_per_step = (last - prev) / n
        return last.unsqueeze(1) + v_per_step.unsqueeze(1) * steps

    if mode == "accel":
        m = min(n_avg, (T - 1) // 2)

        if m < 1:
            prev = pos[:, -2, :]
            v_per_step = last - prev
            return last.unsqueeze(1) + v_per_step.unsqueeze(1) * steps

        v_prev = (pos[:, -1 - m, :] - pos[:, -1 - 2 * m, :]) / m
        v_recent = (last - pos[:, -1 - m, :]) / m
        a_per_step2 = (v_recent - v_prev) / m

        # Clamp to roughly 3 m/s^2 converted to m/frame^2.
        max_a = 3.0 / float(fps * fps)
        a_norm = torch.linalg.norm(a_per_step2, dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(max_a / a_norm, max=1.0)
        a_per_step2 = a_per_step2 * scale

        return (
            last.unsqueeze(1)
            + v_recent.unsqueeze(1) * steps
            + 0.5 * a_per_step2.unsqueeze(1) * (steps ** 2)
        )

    if mode == "unicycle":
        if ego_hist_m.size(-1) < 6:
            raise ValueError("unicycle mode needs ego columns [x,y,vx,vy,yaw,speed].")

        yaw_hist = ego_hist_m[..., 4]
        speed_hist = torch.nan_to_num(
            ego_hist_m[..., 5],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(min=0.0)

        yaw = yaw_hist[:, -1]
        v = speed_hist[:, -1]

        n = min(n_avg, T - 1)

        dyaw = yaw_hist[:, -1] - yaw_hist[:, -1 - n]
        dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))
        yaw_step = (dyaw / n).clamp(min=-0.7, max=0.7)

        dv_per_frame = (speed_hist[:, -1] - speed_hist[:, -1 - n]) / n
        a = (dv_per_frame * float(fps)).clamp(min=-5.0, max=4.0)

        xy = last
        outs = []

        for _ in range(t_pred):
            yaw = yaw + yaw_step
            xy = xy + torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1) * v.unsqueeze(-1) * dt
            v = (v + a * dt).clamp(min=0.0, max=40.0)
            outs.append(xy)

        return torch.stack(outs, dim=1)

    if mode == "bicycle":
        if control_hist is None:
            raise ValueError("bicycle mode needs control_hist from the control feature slice.")
        if ego_hist_m.size(-1) < 6:
            raise ValueError("bicycle mode needs ego columns [x,y,vx,vy,yaw,speed].")
        if control_hist.size(-1) < 3:
            raise ValueError("bicycle mode needs controls [steering, throttle, brake].")

        yaw = ego_hist_m[:, -1, 4]
        v = torch.nan_to_num(
            ego_hist_m[:, -1, 5],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(min=0.0)

        n = min(n_avg, control_hist.size(1))
        ctrl = torch.nan_to_num(
            control_hist[:, -n:, :],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).mean(dim=1)

        steering = ctrl[:, 0].clamp(min=-1.0, max=1.0)
        throttle = ctrl[:, 1].clamp(min=0.0, max=1.0)
        brake = ctrl[:, 2].clamp(min=0.0, max=1.0)

        # Simple CARLA-style control mapping.
        # steering raw [-1,1] -> wheel angle about +/-31.5 degrees.
        wheelbase = 2.8
        max_steer_rad = 0.55
        steer_angle = steering * max_steer_rad

        # Match Trajectron++ pasted VEHICLE limits approximately.
        a = (4.0 * throttle - 5.0 * brake).clamp(min=-5.0, max=4.0)

        xy = last
        outs = []

        for _ in range(t_pred):
            yaw_delta = (v / wheelbase) * torch.tan(steer_angle) * dt
            yaw_delta = yaw_delta.clamp(min=-0.7, max=0.7)

            yaw = yaw + yaw_delta
            xy = xy + torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1) * v.unsqueeze(-1) * dt
            v = (v + a * dt).clamp(min=0.0, max=40.0)

            outs.append(xy)

        return torch.stack(outs, dim=1)

    raise ValueError(
        f"Unknown anchor mode: {mode}. "
        "Use none, smooth, accel, unicycle, or bicycle."
    )

class ContextGRU(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden=128,
        layers=2,
        t_pred=25,
        dropout=0.1,
        agent_slice=None,
        agent_k=8,
        agent_embed_dim=8,
    ):
        super().__init__()

        self.t_pred = t_pred
        self.agent_slice = agent_slice
        self.agent_k = agent_k
        self.agent_embed_dim = agent_embed_dim

        self.use_agent_embed = agent_slice is not None

        if self.use_agent_embed:
            start, end = agent_slice
            agent_flat_dim = end - start
            expected = agent_k * AGENT_RAW_DIM

            if agent_flat_dim != expected:
                raise ValueError(
                    f"Agent slice has dim {agent_flat_dim}, expected {expected} "
                    f"for agent_k={agent_k}, raw_dim={AGENT_RAW_DIM}."
                )

            self.agent_mlp = nn.Sequential(
                nn.Linear(AGENT_RAW_DIM, 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.ReLU(),
            )

            self.agent_pool = nn.Sequential(
                nn.Linear(64, agent_embed_dim),
                nn.ReLU(),
            )

            gru_input_dim = input_dim - agent_flat_dim + agent_embed_dim
        else:
            self.agent_mlp = None
            self.agent_pool = None
            gru_input_dim = input_dim

        self.model_input_dim = gru_input_dim

        self.gru = nn.GRU(
            gru_input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, t_pred * 2),
        )

    def forward(self, x):
        if self.use_agent_embed:
            start, end = self.agent_slice

            before = x[:, :, :start]
            agent_flat = x[:, :, start:end]
            after = x[:, :, end:]

            B, T, _ = agent_flat.shape
            agent = agent_flat.view(B, T, self.agent_k, AGENT_RAW_DIM)

            h = self.agent_mlp(agent)

            h_mean = h.mean(dim=2)
            h_max = h.max(dim=2).values

            agent_emb = self.agent_pool(torch.cat([h_mean, h_max], dim=-1))

            x = torch.cat([before, agent_emb, after], dim=-1)

        _, h = self.gru(x)
        return self.head(h[-1]).view(-1, self.t_pred, 2)


def train_one_epoch(model, loader, opt, loss_fn, device, mean, std, t_pred, fps, cv_mode, control_slice=None):
    model.train()
    losses = []

    mean = mean.to(device)
    std = std.to(device)

    for b in loader:
        x_raw = b["x"].to(device)
        x = x_raw
        ego = b["ego_hist_m"].to(device)
        gt = b["future_xy_m"].to(device)[:, :t_pred, :]

        control_hist = None
        if control_slice is not None:
            cs0, cs1 = control_slice
            control_hist = x_raw[..., cs0:cs1]

        x = (x - mean) / std

        cv = cv_baseline_m(ego, t_pred, fps, mode=cv_mode, control_hist=control_hist)
        delta_n = model(x)

        pred_n = cv / POS_SCALE + delta_n
        gt_n = gt / POS_SCALE

        loss = loss_fn(pred_n, gt_n)

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        losses.append(float(loss.item()))

    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def evaluate(model, loader, device, mean, std, t_pred, fps, cv_mode, control_slice=None):
    model.eval()
    preds = []
    gts = []

    mean = mean.to(device)
    std = std.to(device)

    for b in loader:
        x_raw = b["x"].to(device)
        x = x_raw
        ego = b["ego_hist_m"].to(device)
        gt = b["future_xy_m"][:, :t_pred, :]

        control_hist = None
        if control_slice is not None:
            cs0, cs1 = control_slice
            control_hist = x_raw[..., cs0:cs1]

        x = (x - mean) / std

        cv = cv_baseline_m(ego, t_pred, fps, mode=cv_mode, control_hist=control_hist)
        delta_n = model(x)
        pred = cv + delta_n * POS_SCALE

        preds.append(pred.cpu())
        gts.append(gt.cpu())

    return metrics_per_horizon(torch.cat(preds), torch.cat(gts), fps)


def dataset_agent_mode(agent_mode: str) -> str:
    if agent_mode == "embed":
        return "topk"
    return agent_mode


def feature_dim_for(f, args, ds_agent_mode):
    if f == "ego":
        return 6
    if f == "agent":
        if ds_agent_mode == "summary":
            return 12
        if ds_agent_mode == "topk":
            return args.agent_k * AGENT_RAW_DIM
        raise ValueError(f"Bad dataset agent mode: {ds_agent_mode}")
    if f == "control":
        return 3
    if f == "lane":
        return 3
    if f == "map_center":
        return args.map_k * MAP_CENTER_PER_LANE_DIM
    if f == "map_boundary":
        return args.map_k * MAP_BOUNDARY_PER_LANE_DIM
    if f == "map_topology":
        return args.map_k * MAP_TOPOLOGY_PER_LANE_DIM
    if f == "gaze":
        return 3
    if f == "wz":
        return 15
    if f == "wz_worker":
        return args.worker_max * WORKER_POINT_DIM
    raise ValueError(f"Unknown feature: {f}")

def compute_agent_slice(features, args, ds_agent_mode):
    if "agent" not in features or args.agent_mode != "embed":
        return None

    offset = 0
    for f in features:
        d = feature_dim_for(f, args, ds_agent_mode)
        if f == "agent":
            return (offset, offset + d)
        offset += d

    return None


def compute_feature_slice(features, target, args, ds_agent_mode):
    offset = 0
    for f in features:
        d = feature_dim_for(f, args, ds_agent_mode)
        if f == target:
            return (offset, offset + d)
        offset += d
    return None


def root_tag(root: Path) -> str:
    name = Path(root).name.lower()
    known = {
        "processed": "base_lap1",
        "processed_lap2": "base_lap2",
        "processed_richmap_lap1": "rich_lap1",
        "processed_richmap_lap2": "rich_lap2",
    }
    if name in known:
        return known[name]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def parse_data_roots(args):
    if args.data_roots:
        roots = [Path(x.strip()) for x in str(args.data_roots).split(",") if x.strip()]
    else:
        roots = [Path(args.data_root)]
    if not roots:
        raise ValueError("No data roots provided.")
    return roots


def build_split_dataset(data_roots, split, args, features, ds_agent_mode):
    datasets = []
    for root in data_roots:
        split_dir = Path(root) / f"{args.fps}hz" / split
        ds = ContextDataset(
            split_dir,
            features,
            args.fps,
            args.prep_root,
            args.user_root,
            agent_mode=ds_agent_mode,
            agent_k=args.agent_k,
            map_k=args.map_k,
            worker_max=args.worker_max,
        )
        datasets.append(ds)
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def build_run_dir(args, features, data_roots):
    feat_tag = "_".join(features)
    cv_tag = f"_cv{args.cv_mode}"
    data_tag = "_".join(root_tag(r) for r in data_roots)

    if "agent" in features:
        if args.agent_mode == "embed":
            agent_tag = f"_agentembed{args.agent_embed_dim}k{args.agent_k}"
        else:
            agent_tag = f"_agent{args.agent_mode}{args.agent_k}"
    else:
        agent_tag = ""

    map_tag = f"_mapk{args.map_k}" if any(f.startswith("map_") for f in features) else ""
    worker_tag = f"_w{args.worker_max}" if "wz_worker" in features else ""
    arch_tag = f"_h{args.hidden}_l{args.layers}"
    seed_tag = f"_seed{args.seed}" if args.seed is not None else ""

    user_tag = ""
    if args.run_tag:
        clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.run_tag).strip())
        user_tag = f"_{clean}"

    return Path("runs") / (
        f"gru_ablation_{data_tag}_{args.fps}hz_{args.pred_sec}s_"
        f"{feat_tag}{cv_tag}{agent_tag}{map_tag}{worker_tag}{arch_tag}{seed_tag}{user_tag}"
    )


class PreloadedDataset(torch.utils.data.Dataset):
    """
    Materializes an existing dataset into RAM once so training epochs do not
    repeatedly reload thousands of individual .pt files from disk.
    """
    def __init__(self, ds, name="dataset"):
        self.name = name
        self.items = []
        n = len(ds)
        print(f"[preload] {name}: loading {n} samples into RAM...", flush=True)

        for i in range(n):
            if i == 0 or (i + 1) % 2000 == 0 or (i + 1) == n:
                print(f"[preload] {name}: {i+1}/{n}", flush=True)

            item = ds[i]

            if isinstance(item, dict):
                cached = {}
                for k, v in item.items():
                    if torch.is_tensor(v):
                        cached[k] = v.detach().cpu().clone()
                    else:
                        cached[k] = v
                self.items.append(cached)

            elif isinstance(item, tuple):
                cached = []
                for v in item:
                    if torch.is_tensor(v):
                        cached.append(v.detach().cpu().clone())
                    else:
                        cached.append(v)
                self.items.append(tuple(cached))

            else:
                raise TypeError(f"Unsupported dataset item type: {type(item)}")

        print(f"[preload] {name}: done.", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def maybe_preload_dataset(ds, enabled: bool, name: str):
    if not enabled:
        return ds
    return PreloadedDataset(ds, name=name)


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--fps", type=int, default=5, choices=(2, 5))
    p.add_argument("--pred-sec", type=int, default=5)
    p.add_argument("--data-root", type=Path, default=Path("processed"))
    p.add_argument(
        "--data-roots",
        type=str,
        default=None,
        help="Comma-separated roots for combined training, e.g. processed_richmap_lap1,processed_richmap_lap2",
    )
    p.add_argument("--prep-root", type=Path, default=Path("."))
    p.add_argument("--user-root", type=Path, default=external_path('user_data'))
    p.add_argument("--run-tag", type=str, default="", help="Optional suffix for the run directory.")

    p.add_argument(
        "--features",
        type=str,
        required=True,
        help="comma list: ego,agent,lane,gaze,wz,control",
    )

    p.add_argument(
        "--cv-mode",
        type=str,
        default="smooth",
        choices=("none", "smooth", "accel", "unicycle", "bicycle"),
    )

    p.add_argument(
        "--agent-mode",
        type=str,
        default="summary",
        choices=("summary", "topk", "embed"),
        help="summary=old 12D, topk=raw top-K concat, embed=learned pooled top-K embedding",
    )
    p.add_argument("--agent-k", type=int, default=8)
    p.add_argument("--agent-embed-dim", type=int, default=8)

    p.add_argument("--map-k", type=int, default=16, help="Nearest lanes used for rich-map features.")
    p.add_argument("--worker-max", type=int, default=2, help="Max static WZ worker anchors.")

    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--preload-dataset", action="store_true", help="Load train/val/test datasets into RAM once before scaler/training.")
    p.add_argument("--seed", type=int, default=None)

    args = p.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    requested = [
        canonical_feature_name(f)
        for f in args.features.split(",")
        if f.strip()
    ]

    if "ego" not in requested:
        requested = ["ego"] + requested

    allowed = set(FEATURE_ORDER)
    bad = set(requested) - allowed
    if bad:
        raise ValueError(f"Unknown features: {bad}")

    requested_set = set(requested)
    features = [f for f in FEATURE_ORDER if f in requested_set]

    ds_agent_mode = dataset_agent_mode(args.agent_mode)
    agent_slice = compute_agent_slice(features, args, ds_agent_mode)
    control_slice = compute_feature_slice(features, "control", args, ds_agent_mode)

    data_roots = parse_data_roots(args)
    run_dir = build_run_dir(args, features, data_roots)
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists and will not be overwritten: {run_dir}\n"
            "Change the seed/config, or manually delete/rename that folder only if this rerun is intentional."
        )

    t_pred = args.pred_sec * args.fps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[data_roots]", [str(r) for r in data_roots])

    train_ds = build_split_dataset(data_roots, "train", args, features, ds_agent_mode)
    val_ds = build_split_dataset(data_roots, "val", args, features, ds_agent_mode)
    test_ds = build_split_dataset(data_roots, "test", args, features, ds_agent_mode)

    if args.preload_dataset:
        train_ds = maybe_preload_dataset(train_ds, True, "train")
        val_ds = maybe_preload_dataset(val_ds, True, "val")
        test_ds = maybe_preload_dataset(test_ds, True, "test")

    print("[scaler] fitting train scaler...")
    mean, std = fit_scaler(train_ds, args.batch_size, args.num_workers)

    raw_input_dim = train_ds[0]["x"].shape[-1]

    model = ContextGRU(
        input_dim=raw_input_dim,
        hidden=args.hidden,
        layers=args.layers,
        t_pred=t_pred,
        agent_slice=agent_slice,
        agent_k=args.agent_k,
        agent_embed_dim=args.agent_embed_dim,
    ).to(device)

    pin = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_ctx,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_ctx,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_ctx,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss()

    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"[ablation] features={features} cv={args.cv_mode} "
        f"agent_mode={args.agent_mode} ds_agent_mode={ds_agent_mode} "
        f"agent_k={args.agent_k} agent_embed_dim={args.agent_embed_dim} "
        f"hidden={args.hidden} layers={args.layers} "
        f"map_k={args.map_k} worker_max={args.worker_max} "
        f"raw_input_dim={raw_input_dim} model_input_dim={model.model_input_dim} "
        f"agent_slice={agent_slice} device={device} params={n_params/1e3:.1f}k"
    )
    print(f"[run_dir] {run_dir}")
    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    best, bad_count, log = float("inf"), 0, []

    for ep in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model,
            train_loader,
            opt,
            loss_fn,
            device,
            mean,
            std,
            t_pred,
            args.fps,
            args.cv_mode,
            control_slice,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            mean,
            std,
            t_pred,
            args.fps,
            args.cv_mode,
            control_slice,
        )

        sched.step()

        row = {"epoch": ep, "train_loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        log.append(row)

        mark = "*" if val_metrics["ADE"] < best else " "
        print(f"[ep{ep:03d}]{mark} loss={loss:.4f}  val {fmt_metrics(val_metrics)}")

        if val_metrics["ADE"] < best:
            best = val_metrics["ADE"]
            bad_count = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "args": vars(args),
                    "features": features,
                    "input_dim": raw_input_dim,
                    "raw_input_dim": raw_input_dim,
                    "model_input_dim": model.model_input_dim,
                    "cv_mode": args.cv_mode,
                    "agent_mode": args.agent_mode,
                    "dataset_agent_mode": ds_agent_mode,
                    "agent_k": args.agent_k,
                    "agent_embed_dim": args.agent_embed_dim,
                    "agent_slice": agent_slice,
                    "control_slice": control_slice,
                    "data_roots": [str(r) for r in data_roots],
                    "map_k": args.map_k,
                    "worker_max": args.worker_max,
                    "run_tag": args.run_tag,
                    "hidden": args.hidden,
                    "layers": args.layers,
                    "val_metrics": val_metrics,
                },
                run_dir / "best.pt",
            )
        else:
            bad_count += 1
            if bad_count >= args.patience:
                print(f"early stop @ ep{ep} best val ADE={best:.3f}")
                break

    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    mean = ckpt["mean"]
    std = ckpt["std"]

    test_metrics = evaluate(
        model,
        test_loader,
        device,
        mean,
        std,
        t_pred,
        args.fps,
        args.cv_mode,
        control_slice,
    )

    (run_dir / "metrics_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    print(f"[TEST] features={features} cv={args.cv_mode} {fmt_metrics(test_metrics)}")
    print("saved:", run_dir)


if __name__ == "__main__":
    main()
