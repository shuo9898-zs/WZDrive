from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mtr.models.model import MotionTransformer
from tools.run_workzone_mtr_finalpt import (
    WorkZoneMTRDataset,
    collate_workzone,
    parse_roots,
)


def load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump per-sample MTR test predictions from an existing best.pt."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-roots", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--max-agents", type=int, default=20)
    parser.add_argument("--max-lanes", type=int, default=74)
    parser.add_argument("--max-points", type=int, default=234)
    parser.add_argument("--no-wz-map", action="store_true")
    parser.add_argument("--no-worker-map", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for official MTR inference.")

    checkpoint_path = args.run_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = load_torch(checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")
    if "model" not in checkpoint or "model_cfg" not in checkpoint:
        raise KeyError(
            f"{checkpoint_path} must contain 'model' and 'model_cfg'. "
            f"Found keys: {list(checkpoint.keys())}"
        )

    roots = parse_roots(args.data_roots)
    dataset = WorkZoneMTRDataset(
        roots=roots,
        split="test",
        fps=args.fps,
        max_agents=args.max_agents,
        max_lanes=args.max_lanes,
        max_points=args.max_points,
        include_wz_as_map=not args.no_wz_map,
        include_workers_as_map=not args.no_worker_map,
        limit=0,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_workzone,
        pin_memory=False,
        drop_last=False,
    )

    model = MotionTransformer(checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.cuda()
    model.eval()

    sample_ids: list[str] = []
    predictions: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    offset = 0
    total = len(dataset)
    for batch_index, batch in enumerate(loader, start=1):
        output = model(batch)
        pred = output["pred_trajs"].detach().cpu()[..., :2]
        score = output["pred_scores"].detach().cpu()
        target = batch["input_dict"]["center_gt_trajs"].detach().cpu()[..., :2]

        batch_size = pred.shape[0]
        paths = dataset.paths[offset: offset + batch_size]

        for path in paths:
            root_name = path.parents[2].name.lower()
            if "lap1" in root_name:
                lap = "lap1"
            elif "lap2" in root_name:
                lap = "lap2"
            else:
                raise RuntimeError(f"Could not infer lap from path: {path}")
            sample_ids.append(f"{lap}__{path.stem}")
        offset += batch_size

        predictions.append(pred)
        scores.append(score)
        targets.append(target)

        if batch_index == 1 or batch_index % 25 == 0 or offset == total:
            print(f"[MTR dump] {offset}/{total}", flush=True)

    bundle = {
        "sample_ids": sample_ids,
        "predictions": torch.cat(predictions, dim=0).float(),
        "scores": torch.cat(scores, dim=0).float(),
        "targets": torch.cat(targets, dim=0).float(),
        "checkpoint": str(checkpoint_path),
        "include_wz_as_map": not args.no_wz_map,
        "include_workers_as_map": not args.no_worker_map,
    }

    n = len(sample_ids)
    if bundle["predictions"].shape[0] != n:
        raise RuntimeError("Prediction count does not match sample ID count.")
    if bundle["targets"].shape[0] != n:
        raise RuntimeError("Target count does not match sample ID count.")

    output_path = args.output or (args.run_dir / "predictions_test.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)

    print(f"SAVED: {output_path}")
    print(f"sample_ids : {len(bundle['sample_ids'])}")
    print(f"predictions: {tuple(bundle['predictions'].shape)}")
    print(f"scores     : {tuple(bundle['scores'].shape)}")
    print(f"targets    : {tuple(bundle['targets'].shape)}")


if __name__ == "__main__":
    main()