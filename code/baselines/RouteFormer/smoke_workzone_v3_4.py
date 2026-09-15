"""One-real-batch V3/V4 forward/loss/backward check without saving checkpoints."""

from __future__ import annotations

import argparse

import torch

from routeformer.losses import RouteFormerK6TrainingLoss
from train_workzone_k6 import build_model, loader, move


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("v3", "v4"), required=True)
    parser.add_argument("--data-roots", required=True)
    parser.add_argument("--multimodal-root", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--vision-minibatch", type=int, default=4)
    parser.add_argument(
        "--vision-backbone",
        default="swinv2_base_window12to16_192to256.ms_in22k_ft_in1k",
    )
    parser.add_argument("--discount", type=float, default=0.97)
    args = parser.parse_args()
    args.train_vision = False
    args.homography = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = next(iter(loader(args, args.data_roots, "train", False)))
    batch = move(batch, device)
    model = build_model(args).to(device).train()
    criterion = RouteFormerK6TrainingLoss(
        num_modes=6,
        discount_factor=args.discount,
        classification_weight=1.0,
        loss_function="smooth_l1",
    ).to(device)

    pred_trajs, mode_logits = model(batch)
    losses = criterion(pred_trajs, mode_logits, batch["future_xy"])
    losses["loss"].backward()
    finite = all(torch.isfinite(value).all() for value in losses.values())
    if not finite:
        raise FloatingPointError(f"Non-finite smoke-test loss: {losses}")

    print(
        {
            "variant": args.variant,
            "visual_variant": "v1",
            "device": str(device),
            "pt_file": batch["pt_file"],
            "pred_trajs": list(pred_trajs.shape),
            "mode_logits": list(mode_logits.shape),
            "informer_input": model.routeformer.configs.gps_backbone_config.enc_in,
            "loss": float(losses["loss"].detach()),
            "reg_loss": float(losses["reg_loss"].detach()),
            "cls_loss": float(losses["cls_loss"].detach()),
            "backward": "ok",
            "explicit_wz": args.variant == "v4",
        }
    )


if __name__ == "__main__":
    main()
