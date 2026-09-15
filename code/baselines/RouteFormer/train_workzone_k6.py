"""Train/evaluate RouteFormer-K6 on the aligned work-zone dataset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from routeformer.io.workzone_dataset import WorkZoneDataConfig, make_dataloader
from routeformer.losses import RouteFormerK6TrainingLoss, routeformer_k6_testing_loss
from routeformer.models import (
    Routeformer,
    RouteformerConfig,
    RouteformerK6,
    RouteformerV34,
)
from routeformer.models.gps_backbone import GPSBackboneConfig
from routeformer.models.video_backbone import SwinV2, TimmBackboneConfig
from routeformer.optimizers import LinearWarmupCosineAnnealingLR


MACHINE_PROFILES = {
    # Keep optimization hyperparameters identical; tune only input throughput.
    "lianli": {"workers": 4, "prefetch_factor": 2, "vision_minibatch": 32,
                "recommended_power_limit_w": 350},
    "alienware": {"workers": 4, "prefetch_factor": 2, "vision_minibatch": 32,
                   "recommended_power_limit_w": 350},
    "4070ti": {"workers": 3, "prefetch_factor": 2, "vision_minibatch": 16,
                "recommended_power_limit_w": 240},
}


def roots(value: str) -> tuple[str, ...]:
    return tuple(part.strip().strip('"') for part in value.split(","))


def build_model(args) -> RouteformerK6:
    gps = GPSBackboneConfig(
        seq_len=10, label_len=5, pred_len=25, d_model=128, n_heads=8,
        e_layers=2, d_layers=1, d_ff=512, dropout=0.1,
    )
    vision = TimmBackboneConfig(
        model_type=args.vision_backbone, train_backbone=args.train_vision,
        backbone_minibatch_size=args.vision_minibatch, torchcache_enabled=False,
    )
    config = RouteformerConfig(
        gps_backbone_config=gps, video_backbone_config=vision,
        with_video=True, with_scene=True, with_gaze=True,
        output_fps=5, video_fps=5, gaze_fps=5,
        decoder_mode="smart", dense_prediction=False,
        image_embedding_size=64, encoder_hidden_size=64,
        loss_function="smooth_l1", discount_factor={0: args.discount},
    )
    if args.variant in {"v3", "v4"}:
        routeformer = RouteformerV34(
            config,
            variant=args.variant,
            video_backbone=SwinV2,
            stream_dim=5,
        )
    else:
        routeformer = Routeformer(config, video_backbone=SwinV2)
    return RouteformerK6(routeformer, num_modes=6)


def loader(args, data_roots: str, split: str, shuffle: bool):
    config = WorkZoneDataConfig(
        data_roots=roots(data_roots), multimodal_root=args.multimodal_root,
        split=split, variant=args.variant, gaze_homography=args.homography,
        visual_variant="v1",
        load_media=True,
    )
    return make_dataloader(
        config, args.batch_size, shuffle=shuffle, num_workers=args.workers,
        prefetch_factor=args.prefetch_factor,
    )


def move(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, data, criterion, device, max_batches=0, collect_predictions=False):
    model.eval()
    totals, count = {}, 0
    records = {"pt_file": [], "pred_trajs": [], "mode_logits": [], "target": []}
    for batch_index, batch in enumerate(data):
        if max_batches and batch_index >= max_batches:
            break
        batch = move(batch, device)
        pred, logits = model(batch)
        metrics = routeformer_k6_testing_loss(
            pred, logits, batch["future_xy"], criterion=criterion,
        )
        size = len(batch["future_xy"])
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * size
        count += size
        if collect_predictions:
            records["pt_file"].extend(batch["pt_file"])
            records["pred_trajs"].append(pred.cpu())
            records["mode_logits"].append(logits.cpu())
            records["target"].append(batch["future_xy"].cpu())
    metrics = {key: value / count for key, value in totals.items()}
    if collect_predictions:
        for key in ("pred_trajs", "mode_logits", "target"):
            records[key] = torch.cat(records[key])
    return metrics, records if collect_predictions else None


def append_metrics(log_dir: Path, row: dict):
    jsonl = log_dir / "metrics.jsonl"
    with jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    csv_path = log_dir / "metrics.csv"
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-roots")
    p.add_argument("--val-roots", required=True)
    p.add_argument("--multimodal-root", required=True)
    p.add_argument("--variant", choices=("v1", "v2", "v3", "v4"), default="v1")
    p.add_argument("--machine", choices=tuple(MACHINE_PROFILES), default="lianli")
    p.add_argument("--homography", help="V2 Driving-UI to camera_front 3x3 .npy/.json/.pt")
    p.add_argument("--checkpoint")
    p.add_argument("--resume", help="Resume model/optimizer/scaler from a training checkpoint")
    p.add_argument("--log-dir")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--eval-split", choices=("val", "test"), default="test")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int)
    p.add_argument("--prefetch-factor", type=int)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--discount", type=float, default=0.97)
    p.add_argument("--cls-weight", type=float, default=1.0)
    p.add_argument("--vision-backbone", default="swinv2_base_window12to16_192to256.ms_in22k_ft_in1k")
    p.add_argument("--vision-minibatch", type=int)
    p.add_argument("--train-vision", action="store_true")
    p.add_argument("--max-train-batches", type=int, default=0)
    p.add_argument("--max-val-batches", type=int, default=0)
    p.add_argument("--print-every", type=int, default=100)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp-init-scale", type=float, default=4096.0)
    p.add_argument(
        "--accumulate-grad-batches", type=int, default=8,
        help="Microbatches per optimizer step; batch-size 2 x 8 = effective batch 16",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    profile = MACHINE_PROFILES[args.machine]
    for key in ("workers", "prefetch_factor", "vision_minibatch"):
        if getattr(args, key) is None:
            setattr(args, key, profile[key])
    args.recommended_power_limit_w = profile["recommended_power_limit_w"]

    if not args.evaluate and not args.train_roots:
        p.error("--train-roots is required for training")
    if args.variant == "v2" and not args.homography:
        p.error("--homography is required for V2")
    if args.evaluate and args.checkpoint is None:
        p.error("--checkpoint is required for evaluation")
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs:
        p.error("--warmup-epochs must be >= 0 and less than --epochs")
    if args.accumulate_grad_batches < 1:
        p.error("--accumulate-grad-batches must be >= 1")

    metadata_path = args.resume or (args.checkpoint if args.evaluate else None)
    previous_config = {}
    if metadata_path:
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        previous_config = metadata.get("config", {})
    if args.log_dir is None:
        args.log_dir = previous_config.get("log_dir")
    if args.log_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_dir = f"Aug3_logging/{args.variant.upper()}/{args.machine}/{run_id}"
    if args.checkpoint is None:
        args.checkpoint = previous_config.get("checkpoint")
    if args.checkpoint is None:
        args.checkpoint = str(Path(args.log_dir) / "checkpoints" / "best.pt")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    print(
        f"machine={args.machine} batch_size={args.batch_size} workers={args.workers} "
        f"prefetch={args.prefetch_factor} vision_minibatch={args.vision_minibatch} "
        f"effective_batch_size={args.batch_size * args.accumulate_grad_batches} "
        f"recommended_power_limit={args.recommended_power_limit_w}W",
        flush=True,
    )
    print(
        f"optimizer=AdamW max_lr={args.lr:g} weight_decay={args.weight_decay:g} "
        f"warmup_epochs={args.warmup_epochs} scheduler=cosine "
        f"discount={args.discount:g} grad_clip={args.grad_clip:g} "
        f"amp_init_scale={args.amp_init_scale:g}",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    if args.variant in {"v3", "v4"}:
        print(
            f"structured_fusion=motion5+control5+agent5+lane5+wz5+visual64 "
            f"informer_input=89 visual_variant=v1 "
            f"explicit_wz_enabled={args.variant == 'v4'}",
            flush=True,
        )
    criterion = RouteFormerK6TrainingLoss(
        num_modes=6, discount_factor=args.discount,
        classification_weight=args.cls_weight, loss_function="smooth_l1",
    ).to(device)
    checkpoint = Path(args.checkpoint)
    if args.evaluate:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        metrics, predictions = evaluate(
            model, loader(args, args.val_roots, args.eval_split, False), criterion,
            device, args.max_val_batches, collect_predictions=True,
        )
        result = {"variant": args.variant, "split": args.eval_split, **metrics}
        (log_dir / f"evaluation_{args.eval_split}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        torch.save(predictions, log_dir / f"predictions_{args.eval_split}.pt")
        print(json.dumps(result, indent=2))
        print(f"saved_predictions={log_dir / f'predictions_{args.eval_split}.pt'}")
        return

    train_data = loader(args, args.train_roots, "train", True)
    val_data = loader(args, args.val_roots, "val", False)
    trainable_parameters = [parameter for parameter in model.parameters()
                            if parameter.requires_grad]
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    frozen_count = sum(parameter.numel() for parameter in model.parameters()
                       if not parameter.requires_grad)
    print(
        f"parameters_trainable={trainable_count} parameters_frozen={frozen_count} "
        f"swinv2_trainable={args.train_vision}", flush=True,
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=args.warmup_epochs,
        max_epochs=args.epochs, eta_min=args.min_lr,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda", init_scale=args.amp_init_scale
    )
    best = (float("inf"), float("inf"))
    start_epoch = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state.get("variant", args.variant) != args.variant:
            raise ValueError(
                f"Cannot resume {state.get('variant')} checkpoint as {args.variant}"
            )
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best = (
            float(state.get("best_minADE6", state.get("minADE6", float("inf")))),
            float(state.get("best_minFDE6", state.get("minFDE6", float("inf")))),
        )
        print(f"resumed={args.resume} start_epoch={start_epoch+1} "
              f"target_epochs={args.epochs} best_minADE6={best[0]:.5f} "
              f"best_minFDE6={best[1]:.5f}", flush=True)
    if start_epoch >= args.epochs:
        raise ValueError(
            f"Checkpoint already reached {start_epoch} epochs; --epochs must be larger"
        )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    consecutive_amp_overflows = 0
    for epoch in range(start_epoch, args.epochs):
        model.train(); criterion.set_epoch(epoch)
        epoch_start = time.perf_counter()
        running = {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0}
        train_batches = 0
        amp_overflow_skips = 0
        optimizer.zero_grad(set_to_none=True)
        total_microbatches = (
            min(len(train_data), args.max_train_batches)
            if args.max_train_batches else len(train_data)
        )
        for batch_index, batch in enumerate(train_data):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            batch = move(batch, device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred, logits = model(batch)
                losses = criterion(pred, logits, batch["future_xy"])
            if not torch.isfinite(losses["loss"]):
                pt_files = batch.get("pt_file", [])
                raise FloatingPointError(
                    f"Non-finite loss at epoch={epoch+1} batch={batch_index+1}; "
                    f"pt_file={pt_files}"
                )
            group_start = (
                batch_index // args.accumulate_grad_batches
            ) * args.accumulate_grad_batches
            group_size = min(
                args.accumulate_grad_batches, total_microbatches - group_start
            )
            scaler.scale(losses["loss"] / group_size).backward()
            for key in running:
                running[key] += float(losses[key].detach())
            train_batches += 1

            optimizer_boundary = (
                (batch_index + 1) % args.accumulate_grad_batches == 0
                or batch_index + 1 == total_microbatches
            )
            if not optimizer_boundary:
                if args.print_every and train_batches % args.print_every == 0:
                    elapsed = time.perf_counter() - epoch_start
                    samples_per_second = train_batches * args.batch_size / elapsed
                    print(
                        f"epoch={epoch+1}/{args.epochs} "
                        f"batch={train_batches}/{total_microbatches} "
                        f"lr={optimizer.param_groups[0]['lr']:.3e} "
                        f"loss={running['loss']/train_batches:.5f} "
                        f"samples/s={samples_per_second:.2f}", flush=True,
                    )
                continue

            scaler.unscale_(optimizer)
            try:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, max_norm=args.grad_clip,
                    error_if_nonfinite=True,
                )
            except RuntimeError as exc:
                # A finite FP16 loss can still overflow during scaled backward.
                # GradScaler is designed to skip that optimizer step and reduce
                # its scale; abort only if it cannot recover repeatedly.
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                new_scale = scaler.get_scale()
                amp_overflow_skips += 1
                consecutive_amp_overflows += 1
                print(
                    f"amp_overflow_skip epoch={epoch+1} batch={batch_index+1} "
                    f"scale={old_scale:g}->{new_scale:g} "
                    f"pt_file={batch.get('pt_file', [])}", flush=True,
                )
                if (new_scale >= old_scale or new_scale < 1.0 or
                        consecutive_amp_overflows >= 8):
                    raise FloatingPointError(
                        f"AMP failed to recover after gradient overflow at "
                        f"epoch={epoch+1} batch={batch_index+1}"
                    ) from exc
                continue
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
            consecutive_amp_overflows = 0
            if scaler.is_enabled() and scaler.get_scale() <= 0:
                raise FloatingPointError(
                    f"AMP GradScaler reached invalid scale={scaler.get_scale()} "
                    f"at epoch={epoch+1} batch={batch_index+1}"
                )
            if args.print_every and train_batches % args.print_every == 0:
                elapsed = time.perf_counter() - epoch_start
                samples_per_second = train_batches * args.batch_size / elapsed
                print(
                    f"epoch={epoch+1}/{args.epochs} "
                    f"batch={train_batches}/{total_microbatches} "
                    f"lr={optimizer.param_groups[0]['lr']:.3e} "
                    f"loss={running['loss']/train_batches:.5f} "
                    f"samples/s={samples_per_second:.2f}", flush=True,
                )
        train_seconds = time.perf_counter() - epoch_start
        metrics, _ = evaluate(model, val_data, criterion, device, args.max_val_batches)
        epoch_seconds = time.perf_counter() - epoch_start
        score = (metrics["minADE6"], metrics["minFDE6"])
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "variant": args.variant, "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": running["loss"] / train_batches,
            "train_reg_loss": running["reg_loss"] / train_batches,
            "train_cls_loss": running["cls_loss"] / train_batches,
            "train_seconds": train_seconds,
            "epoch_seconds": epoch_seconds,
            "train_samples_per_second": train_batches * args.batch_size / train_seconds,
            "amp_overflow_skips": amp_overflow_skips,
            **metrics,
        }
        append_metrics(log_dir, row)
        print(json.dumps(row), flush=True)
        improved = score < best
        if improved:
            best = score
        scheduler.step()
        last_path = (
            checkpoint.with_name("last" + checkpoint.suffix)
            if checkpoint.stem == "best"
            else checkpoint.with_name(checkpoint.stem + "_last" + checkpoint.suffix)
        )
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch,
                    "variant": args.variant, "metrics": row,
                    "best_minADE6": best[0], "best_minFDE6": best[1],
                    "config": vars(args)}, last_path)
        if improved:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch,
                        "variant": args.variant, "metrics": row,
                        "config": vars(args), "minADE6": best[0],
                        "minFDE6": best[1], "best_minADE6": best[0],
                        "best_minFDE6": best[1]}, checkpoint)
            print(f"saved_best={checkpoint}", flush=True)


if __name__ == "__main__":
    main()
