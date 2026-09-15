from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load(path: Path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def report(path: Path):
    bundle = load(path)

    pred = torch.as_tensor(bundle["predictions"]).float()
    scores = torch.as_tensor(bundle["scores"]).float()
    target = torch.as_tensor(bundle["targets"]).float()

    if pred.ndim != 4:
        raise ValueError(
            f"Expected predictions [N,K,T,2], got {pred.shape}"
        )

    expected_target_shape = (
        pred.shape[0],
        pred.shape[2],
        2,
    )

    if tuple(target.shape) != expected_target_shape:
        raise ValueError(
            f"Target mismatch: predictions={pred.shape}, "
            f"targets={target.shape}"
        )

    distance = torch.linalg.vector_norm(
        pred - target[:, None, :, :],
        dim=-1,
    )

    ade_k = distance.mean(dim=-1)
    fde_k = distance[:, :, -1]

    minade, minade_idx = ade_k.min(dim=1)
    minfde, minfde_idx = fde_k.min(dim=1)

    fde_at_minade = fde_k.gather(
        1,
        minade_idx[:, None],
    ).squeeze(1)

    ade_at_minfde = ade_k.gather(
        1,
        minfde_idx[:, None],
    ).squeeze(1)

    top1_idx = scores.argmax(dim=1)

    top1_ade = ade_k.gather(
        1,
        top1_idx[:, None],
    ).squeeze(1)

    top1_fde = fde_k.gather(
        1,
        top1_idx[:, None],
    ).squeeze(1)

    metrics = {
        "K": int(pred.shape[1]),
        "num_samples": int(pred.shape[0]),
        "minADE": float(minade.mean()),
        "minFDE": float(minfde.mean()),
        "FDE_at_minADE": float(fde_at_minade.mean()),
        "ADE_at_minFDE": float(ade_at_minfde.mean()),
        "P90_minADE": float(torch.quantile(minade, 0.90)),
        "P95_minADE": float(torch.quantile(minade, 0.95)),
        "P90_minFDE": float(torch.quantile(minfde, 0.90)),
        "P95_minFDE": float(torch.quantile(minfde, 0.95)),
        "MR_2m": float((minfde > 2.0).float().mean()),
        "top1_ADE": float(top1_ade.mean()),
        "top1_FDE": float(top1_fde.mean()),
    }

    output = path.parent / "metrics_test_corrected.json"
    output.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print(path.parent.name)
    print("=" * 72)
    print(json.dumps(metrics, indent=2))
    print(f"[saved] {output}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "prediction_files",
        nargs="+",
        type=Path,
    )
    args = parser.parse_args()

    reports = {
        path.parent.name: report(path)
        for path in args.prediction_files
    }

    print()
    print("PAPER TABLE")
    print(
        f"{'Run':<52} {'K':>3} {'minADE':>9} "
        f"{'minFDE':>9} {'P90 ADE':>9} "
        f"{'P95 ADE':>9} {'FDE@ADE':>9}"
    )

    for name, metrics in reports.items():
        print(
            f"{name:<52} "
            f"{metrics['K']:>3d} "
            f"{metrics['minADE']:>9.3f} "
            f"{metrics['minFDE']:>9.3f} "
            f"{metrics['P90_minADE']:>9.3f} "
            f"{metrics['P95_minADE']:>9.3f} "
            f"{metrics['FDE_at_minADE']:>9.3f}"
        )


if __name__ == "__main__":
    main()