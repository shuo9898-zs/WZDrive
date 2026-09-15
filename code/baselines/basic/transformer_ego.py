"""Transformer ego-only trajectory predictor (residual over CV).

Encoder: linear proj + sinusoidal PE + N TransformerEncoder layers, then
mean-pool over time -> [B, hidden].

Supports either:
    --data-root processed
or combined roots:
    --data-roots processed,processed_lap2

Usage:
    python transformer_ego.py --fps 5
    python transformer_ego.py --fps 5 --data-roots processed,processed_lap2
    python transformer_ego.py --fps 5 --data-roots processed,processed_lap2 --eval-only
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from data import (
    TrajDataset,
    collate,
    cv_baseline_m,
    fmt_metrics,
    metrics_per_horizon,
)
from normalize import denormalize_xy, normalize_xy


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


def _make_dataset(roots: list[Path], fps: int, split: str):
    datasets = [
        TrajDataset(root / f"{fps}hz" / split)
        for root in roots
    ]
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def _posenc(t: int, d: int, device) -> torch.Tensor:
    pe = torch.zeros(t, d, device=device)
    pos = torch.arange(t, device=device).unsqueeze(1).float()
    div = torch.exp(
        torch.arange(0, d, 2, device=device).float()
        * -(math.log(10000.0) / d)
    )
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerEgo(nn.Module):
    def __init__(
        self,
        ego_dim: int = 7,
        hidden: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        t_pred: int = 25,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.t_pred = t_pred
        self.proj = nn.Linear(ego_dim, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden,
            n_heads,
            hidden * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.tx = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, t_pred * 2),
        )

    def forward(self, ego_hist: torch.Tensor) -> torch.Tensor:
        x = self.proj(ego_hist)
        x = x + _posenc(x.size(1), x.size(-1), x.device)
        h = self.tx(x).mean(dim=1)
        return self.head(h).view(-1, self.t_pred, 2)


def train_one_epoch(model, loader, opt, loss_fn, device, t_pred, fps):
    model.train()
    losses = []

    for b in loader:
        ego = b["ego_hist"].to(device)
        gt_n = b["future_xy"].to(device)[:, :t_pred, :]

        cv_m = cv_baseline_m(b["ego_hist_m"].to(device), t_pred, fps)
        cv_n = normalize_xy(cv_m)

        delta = model(ego)
        loss = loss_fn(cv_n + delta, gt_n)

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        losses.append(loss.item())

    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def evaluate(model, loader, device, t_pred, fps):
    model.eval()
    preds_m, gts_m = [], []

    for b in loader:
        ego = b["ego_hist"].to(device)

        cv_m = cv_baseline_m(b["ego_hist_m"].to(device), t_pred, fps)
        delta = model(ego)

        preds_m.append((cv_m + denormalize_xy(delta)).cpu())
        gts_m.append(b["future_xy_m"][:, :t_pred, :])

    return metrics_per_horizon(torch.cat(preds_m), torch.cat(gts_m), fps)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fps", type=int, choices=(2, 5), required=True)
    p.add_argument("--pred-sec", type=int, default=5)
    p.add_argument("--data-root", type=Path, default=Path("processed"))
    p.add_argument(
        "--data-roots",
        type=str,
        default=None,
        help="Comma-separated roots for combined training/eval, e.g. processed,processed_lap2",
    )
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--run-tag", type=str, default="")
    args = p.parse_args()

    roots = _parse_roots(args.data_root, args.data_roots)
    root_tag = "_".join(_root_tag(r) for r in roots)
    user_tag = f"_{_clean_tag(args.run_tag)}" if args.run_tag else ""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_pred = args.pred_sec * args.fps

    run_dir = Path("runs") / (
        f"transformer_ego_{root_tag}_{args.fps}hz_{args.pred_sec}s{user_tag}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    model = TransformerEgo(
        t_pred=t_pred,
        hidden=args.hidden,
        n_layers=args.layers,
        n_heads=args.heads,
    ).to(device)

    pin = device.type == "cuda"

    if args.eval_only:
        ckpt = args.ckpt or (run_dir / "best.pt")
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=False)["model"]
        )

        test_ds = _make_dataset(roots, args.fps, "test")
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=args.num_workers,
            pin_memory=pin,
        )

        metrics = evaluate(model, test_loader, device, t_pred, args.fps)
        (run_dir / "metrics_test.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        print(f"[Transformer-ego/test] {fmt_metrics(metrics)}")
        print(f"  -> {run_dir / 'metrics_test.json'}")
        return

    train_ds = _make_dataset(roots, args.fps, "train")
    val_ds = _make_dataset(roots, args.fps, "val")
    test_ds = _make_dataset(roots, args.fps, "test")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Transformer-ego] device={device} fps={args.fps} hidden={args.hidden} "
        f"layers={args.layers} heads={args.heads} t_pred={t_pred} "
        f"params={n_params/1e3:.1f}k roots={[str(r) for r in roots]} "
        f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
    )
    print(f"[run_dir] {run_dir}")

    best, bad, log = float("inf"), 0, []

    for ep in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, loss_fn, device, t_pred, args.fps)
        metrics = evaluate(model, val_loader, device, t_pred, args.fps)
        sched.step()

        log.append({"epoch": ep, "train_loss": loss, **metrics})
        mark = "*" if metrics["ADE"] < best else " "
        print(f"[ep{ep:03d}]{mark} loss={loss:.4f}  val {fmt_metrics(metrics)}")

        if metrics["ADE"] < best:
            best, bad = metrics["ADE"], 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "roots": [str(r) for r in roots],
                    "metrics": metrics,
                },
                run_dir / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop @ ep{ep} (best val ADE={best:.3f}m)")
                break

    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    test_metrics = evaluate(model, test_loader, device, t_pred, args.fps)
    (run_dir / "metrics_test.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )

    print(f"[Transformer-ego/test] {fmt_metrics(test_metrics)}")
    print(f"done -> {run_dir}  best val ADE={best:.3f}m")


if __name__ == "__main__":
    main()
