from __future__ import annotations

import math
import os
import random
from pathlib import Path

import torch


FPS = 5
MAX_SAMPLES = 1000
SEED = 2026
MOVING_THRESHOLD_MPS = 0.5


def load_pt(path: Path) -> dict:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def wrap_angle(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(
        torch.sin(x),
        torch.cos(x),
    )


def quantile(
    values: torch.Tensor,
    probability: float,
) -> float:
    return float(
        torch.quantile(values, probability)
    )


def empty_stats() -> dict[str, list[torch.Tensor]]:
    return {
        "velocity_direction_error": [],
        "heading_direction_error": [],
        "speed_error": [],
        "speed_ratio": [],
        "recorded_heading": [],
    }


def add_motion_series(
    stats: dict[str, list[torch.Tensor]],
    xy: torch.Tensor,
    recorded_velocity: torch.Tensor,
    recorded_heading: torch.Tensor,
    valid: torch.Tensor,
) -> None:
    xy = xy.float()
    recorded_velocity = recorded_velocity.float()
    recorded_heading = recorded_heading.float()
    valid = valid.bool()

    if xy.shape[0] < 2:
        return

    pair_valid = valid[1:] & valid[:-1]

    fd_velocity = (
        xy[1:] - xy[:-1]
    ) * float(FPS)

    rec_velocity = recorded_velocity[1:]
    rec_heading = recorded_heading[1:]

    fd_speed = torch.linalg.vector_norm(
        fd_velocity,
        dim=-1,
    )

    rec_speed = torch.linalg.vector_norm(
        rec_velocity,
        dim=-1,
    )

    moving = (
        pair_valid
        & (fd_speed > MOVING_THRESHOLD_MPS)
        & torch.isfinite(fd_velocity).all(dim=-1)
        & torch.isfinite(rec_velocity).all(dim=-1)
        & torch.isfinite(rec_heading)
    )

    if not bool(moving.any()):
        return

    fd_velocity = fd_velocity[moving]
    rec_velocity = rec_velocity[moving]
    rec_heading = rec_heading[moving]

    fd_speed = fd_speed[moving]
    rec_speed = rec_speed[moving]

    fd_direction = torch.atan2(
        fd_velocity[:, 1],
        fd_velocity[:, 0],
    )

    recorded_velocity_direction = torch.atan2(
        rec_velocity[:, 1],
        rec_velocity[:, 0],
    )

    velocity_direction_error = wrap_angle(
        recorded_velocity_direction
        - fd_direction
    ).abs()

    heading_direction_error = wrap_angle(
        rec_heading
        - fd_direction
    ).abs()

    speed_error = (
        rec_speed - fd_speed
    ).abs()

    speed_ratio = (
        rec_speed
        / fd_speed.clamp_min(0.1)
    )

    stats["velocity_direction_error"].append(
        velocity_direction_error.cpu()
    )
    stats["heading_direction_error"].append(
        heading_direction_error.cpu()
    )
    stats["speed_error"].append(
        speed_error.cpu()
    )
    stats["speed_ratio"].append(
        speed_ratio.cpu()
    )
    stats["recorded_heading"].append(
        rec_heading.cpu()
    )


def combine(
    stats: dict[str, list[torch.Tensor]],
    key: str,
) -> torch.Tensor:
    values = stats[key]

    if not values:
        return torch.empty(0)

    return torch.cat(values)


def summarize(
    name: str,
    stats: dict[str, list[torch.Tensor]],
) -> bool:
    velocity_error = combine(
        stats,
        "velocity_direction_error",
    )
    heading_error = combine(
        stats,
        "heading_direction_error",
    )
    speed_error = combine(
        stats,
        "speed_error",
    )
    speed_ratio = combine(
        stats,
        "speed_ratio",
    )
    recorded_heading = combine(
        stats,
        "recorded_heading",
    )

    if velocity_error.numel() == 0:
        print(f"[{name}] no valid moving pairs")
        return False

    velocity_median = quantile(
        velocity_error,
        0.50,
    )
    velocity_p90 = quantile(
        velocity_error,
        0.90,
    )

    heading_median = quantile(
        heading_error,
        0.50,
    )
    heading_p90 = quantile(
        heading_error,
        0.90,
    )

    speed_error_median = quantile(
        speed_error,
        0.50,
    )
    speed_error_p90 = quantile(
        speed_error,
        0.90,
    )

    speed_ratio_median = quantile(
        speed_ratio,
        0.50,
    )
    speed_ratio_p10 = quantile(
        speed_ratio,
        0.10,
    )
    speed_ratio_p90 = quantile(
        speed_ratio,
        0.90,
    )

    large_heading_fraction = float(
        (
            recorded_heading.abs()
            > (2.0 * math.pi + 0.25)
        ).float().mean()
    )

    print()
    print(f"[{name}] moving pairs={velocity_error.numel()}")

    print(
        f"[{name}] velocity-direction error: "
        f"median={velocity_median:.4f} rad, "
        f"p90={velocity_p90:.4f} rad"
    )

    print(
        f"[{name}] heading-direction error: "
        f"median={heading_median:.4f} rad, "
        f"p90={heading_p90:.4f} rad"
    )

    print(
        f"[{name}] speed absolute error: "
        f"median={speed_error_median:.4f} m/s, "
        f"p90={speed_error_p90:.4f} m/s"
    )

    print(
        f"[{name}] recorded/finite-difference speed ratio: "
        f"p10={speed_ratio_p10:.4f}, "
        f"median={speed_ratio_median:.4f}, "
        f"p90={speed_ratio_p90:.4f}"
    )

    print(
        f"[{name}] fraction |recorded heading| > 2pi: "
        f"{large_heading_fraction:.6f}"
    )

    # Conservative diagnostic heuristic.
    appears_aligned = (
        velocity_median < 0.25
        and velocity_p90 < 0.75
        and heading_median < 0.40
        and heading_p90 < 1.00
        and speed_error_median < 1.00
        and 0.75 < speed_ratio_median < 1.25
        and large_heading_fraction < 0.01
    )

    print(
        f"[{name}] VERDICT:",
        (
            "LIKELY SAME FRAME/UNITS"
            if appears_aligned
            else "DO NOT USE RECORDED MOTION YET"
        ),
    )

    return appears_aligned


roots_text = os.environ.get("FINAL_ROOTS")

if not roots_text:
    raise RuntimeError(
        "FINAL_ROOTS is not set in this PowerShell process"
    )

roots = [
    Path(item.strip().strip('"'))
    for item in roots_text.split(",")
    if item.strip()
]

paths: list[Path] = []

for root in roots:
    candidates = [
        root / f"{FPS}hz" / "train",
        root / "train",
    ]

    split_path = next(
        (
            candidate
            for candidate in candidates
            if candidate.is_dir()
        ),
        None,
    )

    if split_path is None:
        raise FileNotFoundError(
            f"Could not find train split under {root}"
        )

    root_paths = sorted(
        split_path.glob("*.pt")
    )

    print(
        f"[data] {root.name}: "
        f"{len(root_paths)} train samples"
    )

    paths.extend(root_paths)

if not paths:
    raise RuntimeError(
        "No training .pt files found"
    )

random.Random(SEED).shuffle(paths)
paths = paths[:min(MAX_SAMPLES, len(paths))]

print(
    f"[diagnostic] checking {len(paths)} samples"
)

ego_stats = empty_stats()
agent_stats = empty_stats()

ego_final_heading_error = []
ego_final_velocity_direction_error = []

for sample_index, path in enumerate(paths, 1):
    sample = load_pt(path)

    ego = sample["ego_hist"].float()

    if ego.shape[-1] < 5:
        raise RuntimeError(
            f"ego_hist has fewer than five columns: {path}"
        )

    ego_valid = torch.ones(
        ego.shape[0],
        dtype=torch.bool,
    )

    add_motion_series(
        ego_stats,
        xy=ego[:, :2],
        recorded_velocity=ego[:, 2:4],
        recorded_heading=ego[:, 4],
        valid=ego_valid,
    )

    # In a frame anchored to the final observed ego pose,
    # final heading and final velocity direction should normally be near zero.
    final_heading = ego[-1, 4]

    if torch.isfinite(final_heading):
        ego_final_heading_error.append(
            wrap_angle(final_heading).abs().reshape(1)
        )

    final_velocity = ego[-1, 2:4]

    if (
        torch.isfinite(final_velocity).all()
        and torch.linalg.vector_norm(final_velocity) > 0.5
    ):
        final_velocity_direction = torch.atan2(
            final_velocity[1],
            final_velocity[0],
        )

        ego_final_velocity_direction_error.append(
            wrap_angle(
                final_velocity_direction
            ).abs().reshape(1)
        )

    agents = sample["agent_hist"].float()
    agent_mask = sample["agent_mask"].bool()

    if agents.shape[-1] < 5:
        raise RuntimeError(
            f"agent_hist has fewer than five columns: {path}"
        )

    for agent_index in range(agents.shape[1]):
        valid = agent_mask[:, agent_index]

        if int(valid.sum()) < 2:
            continue

        agent = agents[:, agent_index]

        add_motion_series(
            agent_stats,
            xy=agent[:, :2],
            recorded_velocity=agent[:, 2:4],
            recorded_heading=agent[:, 4],
            valid=valid,
        )

    if (
        sample_index == 1
        or sample_index % 100 == 0
        or sample_index == len(paths)
    ):
        print(
            f"[diagnostic] "
            f"{sample_index}/{len(paths)}"
        )

ego_ok = summarize(
    "ego",
    ego_stats,
)

agent_ok = summarize(
    "agents",
    agent_stats,
)

if ego_final_heading_error:
    final_heading = torch.cat(
        ego_final_heading_error
    )

    print()
    print(
        "[ego anchor] final recorded heading |error from 0|: "
        f"median={quantile(final_heading, 0.50):.4f} rad, "
        f"p90={quantile(final_heading, 0.90):.4f} rad"
    )

if ego_final_velocity_direction_error:
    final_velocity_direction = torch.cat(
        ego_final_velocity_direction_error
    )

    print(
        "[ego anchor] final recorded velocity direction |error from 0|: "
        f"median={quantile(final_velocity_direction, 0.50):.4f} rad, "
        f"p90={quantile(final_velocity_direction, 0.90):.4f} rad"
    )

print()
print("=" * 80)

if ego_ok and agent_ok:
    print(
        "OVERALL: RECORDED VX/VY/YAW APPEAR CONSISTENT "
        "WITH EGO-LOCAL POSITION MOTION."
    )
elif ego_ok and not agent_ok:
    print(
        "OVERALL: EGO RECORDED MOTION LOOKS USABLE, "
        "BUT AGENT RECORDED MOTION DOES NOT."
    )
else:
    print(
        "OVERALL: KEEP FINITE-DIFFERENCE MOTION. "
        "DO NOT USE THE CURRENT RECORDED-MOTION OVERRIDES."
    )

print("=" * 80)

