"""Physics baselines for WorkZone trajectory prediction.

Baselines:
    ca       Constant acceleration in x/y.
    ctrv     Constant turn-rate and velocity.
    bicycle  Control-based kinematic bicycle rollout.
    all      Run all three.

Supports:
    --data-root processed
or:
    --data-roots root1,root2

Examples:
    python physics_baselines.py --fps 5 --data-roots processed,processed_lap2 --model all
    python physics_baselines.py --fps 5 --data-roots %FINAL_ROOTS% --model all
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch


def _clean_tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def _parse_roots(data_root: Path, data_roots: str | None) -> list[Path]:
    if data_roots:
        roots = [Path(x.strip()) for x in data_roots.split(",") if x.strip()]
    else:
        roots = [data_root]
    if not roots:
        raise ValueError("No data roots provided.")
    return roots


def _root_tag(root: Path) -> str:
    name = Path(root).name
    known = {
        "processed": "base_lap1",
        "processed_lap2": "base_lap2",
        "processed_richmap_lap1": "rich_lap1",
        "processed_richmap_lap2": "rich_lap2",
        "processed_final_lap1": "final_lap1",
        "processed_final_lap2": "final_lap2",
    }
    return known.get(name, _clean_tag(name))


def _get_key(sample: dict, *names: str):
    for n in names:
        if n in sample:
            return sample[n]
    raise KeyError(f"None of these keys found: {names}. Available keys: {list(sample.keys())}")


def list_pt_files(roots: list[Path], fps: int, split: str) -> list[Path]:
    paths: list[Path] = []
    for root in roots:
        d = root / f"{fps}hz" / split
        paths.extend(sorted(d.glob("*.pt")))
    if not paths:
        raise RuntimeError(f"No .pt files found for split={split}, roots={roots}")
    return paths


def load_sample(path: Path):
    s = torch.load(path, map_location="cpu")

    ego = _get_key(s, "ego_hist_m", "ego_hist").float().cpu().numpy()
    fut = _get_key(s, "future_xy_m", "future_xy").float().cpu().numpy()

    if "control_hist" in s:
        ctrl = s["control_hist"].float().cpu().numpy()
    elif "control_hist_m" in s:
        ctrl = s["control_hist_m"].float().cpu().numpy()
    else:
        ctrl = np.zeros((ego.shape[0], 3), dtype=np.float32)

    return ego.astype(np.float32), fut.astype(np.float32), ctrl.astype(np.float32)


def finite_diff_vel(xy: np.ndarray, fps: int) -> np.ndarray:
    vel = np.zeros_like(xy, dtype=np.float32)
    if len(xy) > 1:
        vel[1:] = (xy[1:] - xy[:-1]) * float(fps)
        vel[0] = vel[1]
    return vel


def get_xy_vel(ego: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray]:
    xy = ego[:, :2].astype(np.float32)

    if ego.shape[1] >= 4:
        vel = ego[:, 2:4].astype(np.float32)
    else:
        vel = finite_diff_vel(xy, fps)

    # If stored velocity is empty/near zero, fall back to finite difference.
    if np.nanmean(np.linalg.norm(vel, axis=1)) < 1e-4:
        vel = finite_diff_vel(xy, fps)

    return xy, vel


def get_speed_heading(ego: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray]:
    xy, vel = get_xy_vel(ego, fps)
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    if ego.shape[1] >= 6:
        speed_from_file = ego[:, 5].astype(np.float32)
        if np.nanmean(np.abs(speed_from_file)) > 1e-4:
            speed = speed_from_file

    heading = np.zeros(len(ego), dtype=np.float32)

    if np.nanmean(np.linalg.norm(vel, axis=1)) > 1e-4:
        heading = np.arctan2(vel[:, 1], vel[:, 0]).astype(np.float32)
    elif ego.shape[1] >= 5:
        heading = ego[:, 4].astype(np.float32)
    else:
        dxy = finite_diff_vel(xy, fps)
        heading = np.arctan2(dxy[:, 1], dxy[:, 0]).astype(np.float32)

    # Fill low-speed heading values with nearest valid heading.
    valid = np.isfinite(heading) & (speed > 1e-3)
    if valid.any():
        last = heading[np.where(valid)[0][0]]
        for i in range(len(heading)):
            if valid[i]:
                last = heading[i]
            else:
                heading[i] = last

    heading = np.unwrap(heading).astype(np.float32)
    return speed, heading


def constant_acceleration_rollout(ego: np.ndarray, t_pred: int, fps: int, last_n: int = 5) -> np.ndarray:
    xy, vel = get_xy_vel(ego, fps)
    dt = 1.0 / float(fps)

    n = min(last_n, len(ego))
    v_hist = vel[-n:]

    v0 = v_hist.mean(axis=0)

    if len(v_hist) >= 2:
        acc_hist = (v_hist[1:] - v_hist[:-1]) * float(fps)
        a = acc_hist.mean(axis=0)
    else:
        a = np.zeros(2, dtype=np.float32)

    # Avoid insane accelerations from noisy frame differences.
    a = np.clip(a, -8.0, 8.0)

    pos = xy[-1].copy()
    v = v0.copy()

    pred = np.zeros((t_pred, 2), dtype=np.float32)
    for t in range(t_pred):
        pos = pos + v * dt + 0.5 * a * dt * dt
        v = v + a * dt
        pred[t] = pos

    return pred


def ctrv_rollout(ego: np.ndarray, t_pred: int, fps: int, last_n: int = 5) -> np.ndarray:
    xy, _ = get_xy_vel(ego, fps)
    speed, heading = get_speed_heading(ego, fps)

    dt = 1.0 / float(fps)
    n = min(last_n, len(ego))

    v = float(np.nanmean(speed[-n:]))
    v = max(0.0, v)

    theta = float(heading[-1])

    if n >= 3:
        h = heading[-n:]
        yaw_rates = (h[1:] - h[:-1]) * float(fps)
        omega = float(np.nanmean(yaw_rates))
    else:
        omega = 0.0

    omega = float(np.clip(omega, -1.5, 1.5))

    x, y = float(xy[-1, 0]), float(xy[-1, 1])
    pred = np.zeros((t_pred, 2), dtype=np.float32)

    for t in range(t_pred):
        if abs(omega) < 1e-5:
            x += v * math.cos(theta) * dt
            y += v * math.sin(theta) * dt
        else:
            x += v / omega * (math.sin(theta + omega * dt) - math.sin(theta))
            y += v / omega * (-math.cos(theta + omega * dt) + math.cos(theta))
            theta += omega * dt

        pred[t, 0] = x
        pred[t, 1] = y

    return pred


def calibrate_bicycle(train_paths: list[Path], fps: int, max_files: int = 0) -> dict:
    """Fit simple control-to-acceleration and control-to-yaw-rate gains from train history only.

    Acceleration model:
        accel = b0 + b1*steering + b2*throttle + b3*brake + b4*speed

    Yaw-rate model:
        yaw_rate = c0 + c1*steering + c2*speed*steering
    """
    if max_files and max_files > 0:
        train_paths = train_paths[:max_files]

    X_acc, y_acc = [], []
    X_yaw, y_yaw = [], []

    dt = 1.0 / float(fps)

    for p in train_paths:
        try:
            ego, _, ctrl = load_sample(p)
        except Exception:
            continue

        T = min(len(ego), len(ctrl))
        if T < 3:
            continue

        ego = ego[:T]
        ctrl = ctrl[:T]

        speed, heading = get_speed_heading(ego, fps)

        for t in range(T - 1):
            steer = float(ctrl[t, 0])
            throttle = float(ctrl[t, 1])
            brake = float(ctrl[t, 2])
            spd = float(speed[t])

            acc = float((speed[t + 1] - speed[t]) / dt)
            yaw_rate = float((heading[t + 1] - heading[t]) / dt)

            if not np.isfinite(acc) or not np.isfinite(yaw_rate):
                continue

            if abs(acc) <= 20.0:
                X_acc.append([1.0, steer, throttle, brake, spd])
                y_acc.append(acc)

            if abs(yaw_rate) <= 3.0:
                X_yaw.append([1.0, steer, spd * steer])
                y_yaw.append(yaw_rate)

    if len(X_acc) >= 10:
        acc_coef = np.linalg.lstsq(np.asarray(X_acc), np.asarray(y_acc), rcond=None)[0]
    else:
        # fallback: bias, steering, throttle, brake, drag
        acc_coef = np.asarray([0.0, 0.0, 3.0, -6.0, -0.1], dtype=np.float32)

    if len(X_yaw) >= 10:
        yaw_coef = np.linalg.lstsq(np.asarray(X_yaw), np.asarray(y_yaw), rcond=None)[0]
    else:
        # fallback: bias, steering, speed*steering
        yaw_coef = np.asarray([0.0, 0.0, 0.15], dtype=np.float32)

    return {
        "acc_coef": [float(x) for x in acc_coef],
        "yaw_coef": [float(x) for x in yaw_coef],
        "n_acc": int(len(X_acc)),
        "n_yaw": int(len(X_yaw)),
    }


def bicycle_rollout(
    ego: np.ndarray,
    control: np.ndarray,
    t_pred: int,
    fps: int,
    calib: dict,
    control_mode: str = "last",
) -> np.ndarray:
    xy, _ = get_xy_vel(ego, fps)
    speed_hist, heading_hist = get_speed_heading(ego, fps)

    dt = 1.0 / float(fps)

    x, y = float(xy[-1, 0]), float(xy[-1, 1])
    speed = max(0.0, float(speed_hist[-1]))
    heading = float(heading_hist[-1])

    if control is None or len(control) == 0:
        u = np.zeros(3, dtype=np.float32)
    else:
        if control_mode == "mean3":
            u = control[-min(3, len(control)):].mean(axis=0)
        elif control_mode == "mean5":
            u = control[-min(5, len(control)):].mean(axis=0)
        else:
            u = control[-1]

    steer = float(u[0])
    throttle = float(u[1])
    brake = float(u[2])

    acc_coef = np.asarray(calib["acc_coef"], dtype=np.float32)
    yaw_coef = np.asarray(calib["yaw_coef"], dtype=np.float32)

    pred = np.zeros((t_pred, 2), dtype=np.float32)

    for t in range(t_pred):
        acc_features = np.asarray([1.0, steer, throttle, brake, speed], dtype=np.float32)
        yaw_features = np.asarray([1.0, steer, speed * steer], dtype=np.float32)

        accel = float(acc_features @ acc_coef)
        yaw_rate = float(yaw_features @ yaw_coef)

        accel = float(np.clip(accel, -8.0, 5.0))
        yaw_rate = float(np.clip(yaw_rate, -1.5, 1.5))

        mid_speed = max(0.0, speed + 0.5 * accel * dt)
        mid_heading = heading + 0.5 * yaw_rate * dt

        x += mid_speed * math.cos(mid_heading) * dt
        y += mid_speed * math.sin(mid_heading) * dt

        speed = max(0.0, speed + accel * dt)
        heading = heading + yaw_rate * dt

        pred[t, 0] = x
        pred[t, 1] = y

    return pred


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor, fps: int, pred_sec: int) -> dict:
    # pred, gt: [N, T, 2]
    out = {}

    T = min(pred.shape[1], gt.shape[1])
    pred = pred[:, :T]
    gt = gt[:, :T]

    final_dist = torch.linalg.norm(pred - gt, dim=-1)  # [N, T]

    horizons = {}
    for sec in range(1, pred_sec + 1):
        h = min(sec * fps, T)
        if h <= 0:
            continue
        ade_i = final_dist[:, :h].mean(dim=1)
        fde_i = final_dist[:, h - 1]
        horizons[f"{sec}s"] = {
            "ADE": float(ade_i.mean()),
            "FDE": float(fde_i.mean()),
            "P90_ADE": float(torch.quantile(ade_i, 0.90)),
            "P95_ADE": float(torch.quantile(ade_i, 0.95)),
        }

    ade_i = final_dist.mean(dim=1)
    fde_i = final_dist[:, -1]
    out["ADE"] = float(ade_i.mean())
    out["FDE"] = float(fde_i.mean())
    out["P90_ADE"] = float(torch.quantile(ade_i, 0.90))
    out["P95_ADE"] = float(torch.quantile(ade_i, 0.95))
    out["horizons"] = horizons

    return out


def fmt_metrics(m: dict) -> str:
    return (
        f"ADE={m['ADE']:.3f} FDE={m['FDE']:.3f} "
        f"P90={m['P90_ADE']:.3f} P95={m['P95_ADE']:.3f}"
    )


def run_one_model(model_name: str, paths: list[Path], args, calib: dict | None = None) -> dict:
    t_pred = args.pred_sec * args.fps

    preds = []
    gts = []

    for i, p in enumerate(paths, start=1):
        ego, fut, ctrl = load_sample(p)

        fut = fut[:t_pred]

        if model_name == "ca":
            pred = constant_acceleration_rollout(ego, t_pred, args.fps, last_n=args.last_n)
        elif model_name == "ctrv":
            pred = ctrv_rollout(ego, t_pred, args.fps, last_n=args.last_n)
        elif model_name == "bicycle":
            assert calib is not None
            pred = bicycle_rollout(
                ego,
                ctrl,
                t_pred,
                args.fps,
                calib,
                control_mode=args.control_mode,
            )
        else:
            raise ValueError(model_name)

        preds.append(torch.as_tensor(pred, dtype=torch.float32))
        gts.append(torch.as_tensor(fut, dtype=torch.float32))

        if i % 1000 == 0:
            print(f"[{model_name}] processed {i}/{len(paths)}")

    pred_t = torch.stack(preds, dim=0)
    gt_t = torch.stack(gts, dim=0)

    return compute_metrics(pred_t, gt_t, args.fps, args.pred_sec)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fps", type=int, choices=(2, 5), required=True)
    p.add_argument("--pred-sec", type=int, default=5)
    p.add_argument("--data-root", type=Path, default=Path("processed"))
    p.add_argument("--data-roots", type=str, default=None)
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--calib-split", choices=("train", "val"), default="train")
    p.add_argument("--model", choices=("ca", "ctrv", "bicycle", "all"), default="all")
    p.add_argument("--last-n", type=int, default=5)
    p.add_argument("--control-mode", choices=("last", "mean3", "mean5"), default="last")
    p.add_argument("--max-calib-files", type=int, default=0)
    args = p.parse_args()

    roots = _parse_roots(args.data_root, args.data_roots)
    eval_paths = list_pt_files(roots, args.fps, args.split)

    print(f"[Physics] roots={[str(r) for r in roots]} split={args.split} n={len(eval_paths)}")

    calib = None
    if args.model in ("bicycle", "all"):
        train_paths = list_pt_files(roots, args.fps, args.calib_split)
        print(f"[Bicycle] calibrating from {args.calib_split} n={len(train_paths)}")
        calib = calibrate_bicycle(train_paths, args.fps, max_files=args.max_calib_files)
        print("[Bicycle] calibration:", calib)

    models = ["ca", "ctrv", "bicycle"] if args.model == "all" else [args.model]

    tag = "_".join(_root_tag(r) for r in roots)

    for mname in models:
        metrics = run_one_model(mname, eval_paths, args, calib=calib)

        out_dir = Path("runs") / f"{mname}_{tag}_{args.fps}hz_{args.pred_sec}s"
        out_dir.mkdir(parents=True, exist_ok=True)

        out = {
            "model": mname,
            "roots": [str(r) for r in roots],
            "split": args.split,
            "fps": args.fps,
            "pred_sec": args.pred_sec,
            "last_n": args.last_n,
            "control_mode": args.control_mode if mname == "bicycle" else None,
            "calibration": calib if mname == "bicycle" else None,
            "metrics": metrics,
        }

        out_path = out_dir / f"metrics_{args.split}.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

        print(f"[{mname.upper()}/{args.split}] {fmt_metrics(metrics)}")
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()