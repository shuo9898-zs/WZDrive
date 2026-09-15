"""Correct V1: Vanilla-rate visuals, dense visual loss, and K=6 trajectories."""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from routeformer.io.workzone_dataset import WorkZoneDataConfig, make_dataloader
from routeformer.losses import (
    FutureDiscountedLoss,
    RouteFormerK6TrainingLoss,
    routeformer_k6_testing_loss,
)
from routeformer.models import Routeformer, RouteformerConfig, RouteformerK6
from routeformer.models.gps_backbone import GPSBackboneConfig
from routeformer.models.video_backbone import SwinV2, TimmBackboneConfig
from routeformer.optimizers import LinearWarmupCosineAnnealingLR


def _roots(value: str) -> tuple[str, ...]:
    return tuple(part.strip().strip('"') for part in value.split(","))


class DenseRouteformer(Routeformer):
    """RouteFormer with a target-only 25-step visual encoder view."""

    @contextmanager
    def _visual_length(self, length: int):
        config = self.configs.gps_backbone_config
        modules = (self.gaze_encoder, self.gaze_video_decoder, self.video_encoder)
        old = (config.seq_len, *(module.pred_len for module in modules))
        config.seq_len = length
        for module in modules:
            module.pred_len = length
        try:
            yield
        finally:
            config.seq_len = old[0]
            for module, pred_len in zip(modules, old[1:]):
                module.pred_len = pred_len

    @torch.no_grad()
    def future_visual_target(self, batch: dict[str, torch.Tensor], length: int) -> torch.Tensor:
        target = {
            "gps": batch["future_xy"],
            "left_video": batch["future_left_video"],
            "right_video": batch["future_right_video"],
            "front_video": batch["future_front_video"],
            "gaze": batch["future_gaze"],
        }
        with self._visual_length(length):
            _, features = self.preprocess_batch(target, training=False)
        if features.shape[1] != length:
            raise ValueError(f"Expected {length} visual targets, got {features.shape[1]}")
        return features.detach()


class DenseK6(RouteformerK6):
    """Preserve the shared dense visual output instead of discarding it."""

    def forward(self, batch):
        base, future_visual = self.routeformer(batch)
        features = self.point_encoder(base)
        residuals = self.residual_head(features).view(
            base.shape[0], base.shape[1], self.num_modes, 2
        ).permute(0, 2, 1, 3)
        trajectories = base[:, None] + residuals
        logits = self.mode_head(features.mean(dim=1))
        return trajectories, logits, future_visual


class V1Loss(RouteFormerK6TrainingLoss):
    """WTA discounted trajectory + mode CE + shared dense visual loss."""

    def __init__(self, discount: float, cls_weight: float, dense_ratio: float = 0.5):
        super().__init__(
            num_modes=6,
            discount_factor=discount,
            classification_weight=cls_weight,
            loss_function="smooth_l1",
        )
        self.dense_ratio = dense_ratio
        self.visual_loss = FutureDiscountedLoss(discount, loss_function="smooth_l1")

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self.visual_loss.set_epoch(epoch)

    def forward(
        self,
        pred_trajs,
        mode_logits,
        target,
        valid_mask=None,
        epoch=None,
        pred_visual=None,
        target_visual=None,
    ):
        losses = super().forward(pred_trajs, mode_logits, target, valid_mask, epoch)
        if pred_visual is None or target_visual is None:
            return losses
        visual = self.visual_loss(pred_visual, target_visual.detach(), epoch=epoch)
        current_epoch = self._resolve_epoch(epoch)
        weight = visual.new_zeros(()) if current_epoch < 10 else (
            self.dense_ratio * losses["reg_loss"].detach() / visual.detach().clamp_min(1e-6)
        )
        losses.update(
            visual_loss=visual,
            visual_weight=weight,
            weighted_visual_loss=weight * visual,
        )
        losses["loss"] = losses["loss"] + losses["weighted_visual_loss"]
        return losses


def build_model(args) -> DenseK6:
    gps = GPSBackboneConfig(
        seq_len=10, label_len=5, pred_len=25,
        d_model=128, n_heads=8, e_layers=2, d_layers=1, d_ff=512, dropout=0.1,
    )
    vision = TimmBackboneConfig(
        model_type=args.vision_backbone,
        train_backbone=args.train_vision,
        backbone_minibatch_size=args.vision_minibatch,
        torchcache_enabled=False,
    )
    config = RouteformerConfig(
        gps_backbone_config=gps,
        video_backbone_config=vision,
        with_video=True,
        with_scene=True,
        with_gaze=True,
        output_fps=5,
        video_fps=1,
        gaze_fps=1,
        rotate_motion=False,
        decoder_mode="smart",
        dense_prediction=True,
        dense_loss_ratio=0.5,
        image_embedding_size=64,
        encoder_hidden_size=64,
        loss_function="smooth_l1",
        discount_factor={0: args.discount},
    )
    return DenseK6(DenseRouteformer(config, video_backbone=SwinV2), num_modes=6)


def loader(args, roots: str, split: str, training: bool):
    config = WorkZoneDataConfig(
        data_roots=_roots(roots),
        multimodal_root=args.multimodal_root,
        split=split,
        variant="v1",
        visual_variant="v1",
        media_fps=1,
        load_media=True,
        load_future_media=training,
    )
    return make_dataloader(
        config,
        args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        prefetch_factor=args.prefetch_factor,
    )


def move(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate(model, data, criterion, device, limit=0, log_every=50):
    model.eval()
    totals, samples = {}, 0
    total_batches = min(len(data), limit) if limit else len(data)
    started = time.perf_counter()
    for index, batch in enumerate(data):
        if limit and index >= limit:
            break
        batch = move(batch, device)
        pred, logits, _ = model(batch)
        metrics = routeformer_k6_testing_loss(pred, logits, batch["future_xy"], criterion=criterion)
        size = len(batch["future_xy"])
        totals = {key: totals.get(key, 0.0) + float(value) * size for key, value in metrics.items()}
        samples += size
        if (index + 1) % log_every == 0 or index + 1 == total_batches:
            elapsed = time.perf_counter() - started
            eta = elapsed / (index + 1) * (total_batches - index - 1)
            print(f"  val {index + 1}/{total_batches} | ETA {eta / 60:.1f} min", flush=True)
    if not samples:
        raise RuntimeError("Validation loader produced no samples")
    return {key: value / samples for key, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-roots", required=True)
    parser.add_argument("--val-roots", required=True)
    parser.add_argument("--multimodal-root", required=True)
    parser.add_argument("--log-dir")
    parser.add_argument("--resume")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--accumulate-grad-batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--discount", type=float, default=0.97)
    parser.add_argument("--cls-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=2.5)
    parser.add_argument("--vision-minibatch", type=int, default=32)
    parser.add_argument("--train-vision", action="store_true")
    parser.add_argument("--vision-backbone", default="swinv2_base_window12to16_192to256.ms_in22k_ft_in1k")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_training(
    args,
    build_model_fn=build_model,
    loader_fn=loader,
    run_label="V1: motion/output=5Hz, camera_front/driving_ui=1Hz, dense_visual=on, K=6",
    default_log_root="Aug3_logging/V1_correct",
):
    if args.warmup_epochs >= args.epochs:
        raise ValueError("warmup_epochs must be smaller than epochs")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")

    run = args.log_dir or f"{default_log_root}/{datetime.now():%Y%m%d_%H%M%S}"
    log_dir = Path(run)
    checkpoint_dir = log_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_fn(args).to(device)
    criterion = V1Loss(args.discount, args.cls_weight).to(device)
    train_data = loader_fn(args, args.train_roots, "train", True)
    val_data = loader_fn(args, args.val_roots, "val", False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=args.warmup_epochs, max_epochs=args.epochs, eta_min=0.0
    )
    start_epoch, best = 0, (float("inf"), float("inf"))
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best = tuple(state.get("best", best))

    print(run_label, flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        criterion.set_epoch(epoch)
        running = {key: 0.0 for key in (
            "loss", "reg_loss", "cls_loss", "visual_loss", "weighted_visual_loss"
        )}
        batches, started = 0, time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        limit = min(len(train_data), args.max_train_batches) if args.max_train_batches else len(train_data)
        print(f"Epoch {epoch + 1}/{args.epochs} | train batches: {limit}", flush=True)
        for index, batch in enumerate(train_data):
            if index >= limit:
                break
            batch = move(batch, device)
            pred, logits, pred_visual = model(batch)
            target_visual = model.routeformer.future_visual_target(batch, pred_visual.shape[1])
            losses = criterion(
                pred, logits, batch["future_xy"],
                pred_visual=pred_visual, target_visual=target_visual, epoch=epoch,
            )
            group_start = index // args.accumulate_grad_batches * args.accumulate_grad_batches
            group_size = min(args.accumulate_grad_batches, limit - group_start)
            (losses["loss"] / group_size).backward()
            if (index + 1) % args.accumulate_grad_batches == 0 or index + 1 == limit:
                torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for key in running:
                running[key] += float(losses[key].detach())
            batches += 1
            if batches % args.log_every == 0 or batches == limit:
                elapsed = time.perf_counter() - started
                eta = elapsed / batches * (limit - batches)
                print(
                    f"  train {batches}/{limit} | loss {running['loss'] / batches:.4f} "
                    f"| ETA {eta / 60:.1f} min",
                    flush=True,
                )
        if not batches:
            raise RuntimeError("Training loader produced no samples")

        print("Validation", flush=True)
        metrics = evaluate(
            model, val_data, criterion, device, args.max_val_batches, args.log_every
        )
        averages = {f"train_{key}": value / batches for key, value in running.items()}
        row = {
            "epoch": epoch + 1,
            "seconds": time.perf_counter() - started,
            "lr": optimizer.param_groups[0]["lr"],
            **averages,
            **metrics,
        }
        with (log_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

        score = (metrics["minADE6"], metrics["minFDE6"])
        improved = score < best
        if improved:
            best = score
        scheduler.step()
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best": best,
            "config": vars(args),
        }
        torch.save(state, checkpoint_dir / "last.pt")
        if improved:
            torch.save(state, checkpoint_dir / "best.pt")


def main():
    run_training(parse_args())


if __name__ == "__main__":
    main()
