"""Constant Velocity baseline (no training).

Takes the last 5 frames average velocity from ego history and rolls out for
T_pred steps. Reports ADE / FDE per horizon.

Supports either:
    --data-root processed
or combined roots:
    --data-roots processed,processed_lap2

Usage:
    python cv.py --fps 5
    python cv.py --fps 5 --data-roots processed,processed_lap2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from data import TrajDataset, collate, cv_baseline_m, fmt_metrics, metrics_per_horizon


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
    }
    return known.get(name, _clean_tag(name))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fps", type=int, choices=(2, 5), required=True)
    p.add_argument("--pred-sec", type=int, default=5)
    p.add_argument("--data-root", type=Path, default=Path("processed"))
    p.add_argument(
        "--data-roots",
        type=str,
        default=None,
        help="Comma-separated roots for combined evaluation, e.g. processed,processed_lap2",
    )
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--batch-size", type=int, default=1024)
    args = p.parse_args()

    roots = _parse_roots(args.data_root, args.data_roots)
    t_pred = args.pred_sec * args.fps

    datasets = [
        TrajDataset(root / f"{args.fps}hz" / args.split)
        for root in roots
    ]
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    print(f"[CV] roots={[str(r) for r in roots]} split={args.split} n={len(dataset)}")

    preds, gts = [], []
    for b in loader:
        preds.append(cv_baseline_m(b["ego_hist_m"], t_pred, args.fps))
        gts.append(b["future_xy_m"][:, :t_pred, :])

    metrics = metrics_per_horizon(torch.cat(preds), torch.cat(gts), args.fps)

    tag = "_".join(_root_tag(r) for r in roots)
    out_dir = Path("runs") / f"cv_{tag}_{args.fps}hz_{args.pred_sec}s"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"metrics_{args.split}.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"[CV/{args.split}] {fmt_metrics(metrics)}")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
