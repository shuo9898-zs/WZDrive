from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from release_paths import data_path, external_path

import torch
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset

from context_features import ContextDataset


def parse_features(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def safe_tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def build_one_dataset(split_dir: Path, args):
    features = parse_features(args.features)
    prep_root = Path.cwd()
    user_root = external_path('user_data', "Dec2025")

    attempts = [
        dict(agent_mode=args.agent_mode, agent_k=args.agent_k, map_k=args.map_k, worker_max=args.worker_max),
        dict(agent_mode=args.agent_mode, agent_k=args.agent_k, map_k=args.map_k),
        dict(agent_mode=args.agent_mode, agent_k=args.agent_k),
        {},
    ]

    last_err = None
    for kw in attempts:
        try:
            return ContextDataset(split_dir, features, args.fps, prep_root, user_root, **kw)
        except TypeError as e:
            last_err = e
        except Exception:
            raise

    raise TypeError(f"Could not construct ContextDataset. Last error: {last_err}")


def build_dataset(split: str, args):
    roots = [Path(x.strip()) for x in args.data_roots.split(",") if x.strip()]
    datasets = []
    for root in roots:
        split_dir = root / f"{args.fps}hz" / split
        datasets.append(build_one_dataset(split_dir, args))
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def unpack_item(item):
    if isinstance(item, dict):
        # ContextDataset returns:
        #   x           : feature tensor [T_obs, D]
        #   future_xy_m : raw future trajectory in metres [T_pred, 2]
        x = item.get("x", None)
        if x is None:
            x = item.get("features", None)
        if x is None:
            x = item.get("input", None)

        y = item.get("future_xy_m", None)
        if y is None:
            y = item.get("future_xy", None)
        if y is None:
            y = item.get("y", None)
        if y is None:
            y = item.get("target", None)

        if x is None or y is None:
            raise KeyError(f"Could not find x/future in dict keys: {list(item.keys())}")
        return x, y

    if isinstance(item, (tuple, list)):
        tensors = [v for v in item if torch.is_tensor(v)]
        if len(tensors) < 2:
            raise ValueError(f"Could not unpack item with {len(tensors)} tensors.")
        return tensors[0], tensors[1]

    raise TypeError(f"Unsupported dataset item type: {type(item)}")


def collate_context(batch):
    xs, ys = [], []
    for item in batch:
        x, y = unpack_item(item)
        xs.append(torch.as_tensor(x, dtype=torch.float32))
        ys.append(torch.as_tensor(y, dtype=torch.float32))
    return {
        "x_raw": torch.stack(xs, dim=0),
        "y": torch.stack(ys, dim=0),
    }


def fit_x_scaler(loader):
    total = None
    total_sq = None
    count = 0

    for i, b in enumerate(loader, start=1):
        x = b["x_raw"]  # [B,T,D]
        flat = x.reshape(-1, x.shape[-1])
        if total is None:
            total = flat.sum(dim=0)
            total_sq = (flat * flat).sum(dim=0)
        else:
            total += flat.sum(dim=0)
            total_sq += (flat * flat).sum(dim=0)
        count += flat.shape[0]
        if i == 1 or i % 20 == 0:
            print(f"[scaler] batch {i}/{len(loader)}", flush=True)

    mean = total / count
    var = total_sq / count - mean * mean
    std = torch.sqrt(torch.clamp(var, min=1e-8))
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean, std


def scale_x(x, mean, std, device):
    mean = mean.to(device).view(1, 1, -1)
    std = std.to(device).view(1, 1, -1)
    return (x - mean) / std


def cv_from_xraw(x_raw: torch.Tensor, t_pred: int):
    # Assumes ego is first in feature list and first 6 dims are ego_hist:
    # x, y, vx, vy, yaw, speed.
    ego = x_raw[:, :, :6]
    last_xy = ego[:, -1, :2]
    n_avg = min(5, ego.size(1) - 1)
    v_step = (ego[:, -1, :2] - ego[:, -1 - n_avg, :2]) / max(1, n_avg)
    steps = torch.arange(1, t_pred + 1, device=x_raw.device, dtype=x_raw.dtype).view(1, -1, 1)
    return last_xy.unsqueeze(1) + v_step.unsqueeze(1) * steps


class MMGRUContext(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int, t_pred: int, k: int, dropout: float):
        super().__init__()
        self.t_pred = t_pred
        self.k = k
        self.gru = nn.GRU(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, k * t_pred * 2),
        )

    def forward(self, x):
        _, h = self.gru(x)
        out = self.head(h[-1])
        return out.view(-1, self.k, self.t_pred, 2)


class MMTransformerContext(nn.Module):
    def __init__(self, input_dim: int, hidden: int, layers: int, t_pred: int, k: int, dropout: float, nhead: int = 4):
        super().__init__()
        self.t_pred = t_pred
        self.k = k
        self.in_proj = nn.Linear(input_dim, hidden)
        self.pos = nn.Parameter(torch.zeros(1, 10, hidden))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, k * t_pred * 2),
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.pos[:, : h.size(1), :]
        h = self.encoder(h)
        pooled = h[:, -1]
        out = self.head(pooled)
        return out.view(-1, self.k, self.t_pred, 2)


def wta_loss(pred_m, gt_m, eps: float):
    # pred_m: [B,K,T,2], gt_m: [B,T,2]
    diff = pred_m - gt_m.unsqueeze(1)
    smooth = nn.functional.smooth_l1_loss(
        pred_m,
        gt_m.unsqueeze(1).expand_as(pred_m),
        reduction="none",
    ).mean(dim=(-1, -2))  # [B,K]

    fde = torch.linalg.norm(diff[:, :, -1, :], dim=-1)  # [B,K]
    winner = fde.argmin(dim=1)
    win_loss = smooth.gather(1, winner.view(-1, 1)).squeeze(1)
    loser_loss = smooth.mean(dim=1)
    return (win_loss + eps * loser_loss).mean()


def metrics_topk(pred_m, gt_m, fps: int):
    K = pred_m.size(1)
    err = torch.linalg.norm(pred_m - gt_m.unsqueeze(1), dim=-1)  # [N,K,T]
    sample_minade = err.mean(-1).min(-1).values
    sample_minfde = err[:, :, -1].min(-1).values

    out = {
        f"minADE_{K}": sample_minade.mean().item(),
        f"minFDE_{K}": sample_minfde.mean().item(),
        f"minADE_P90_{K}": sample_minade.quantile(0.90).item(),
        f"minADE_P95_{K}": sample_minade.quantile(0.95).item(),
        f"minADE_max_{K}": sample_minade.max().item(),
        f"minFDE_P90_{K}": sample_minfde.quantile(0.90).item(),
        f"minFDE_P95_{K}": sample_minfde.quantile(0.95).item(),
        f"minFDE_max_{K}": sample_minfde.max().item(),
    }

    T = pred_m.size(2)
    for sec in (1, 2, 3, 4, 5):
        i = min(sec * fps, T)
        out[f"minADE@{sec}s_{K}"] = err[:, :, :i].mean(-1).min(-1).values.mean().item()
        out[f"minFDE@{sec}s_{K}"] = err[:, :, i - 1].min(-1).values.mean().item()

    return out


def fmt_metrics(m):
    k_key = next(k for k in m if k.startswith("minADE_") and k.split("_")[-1].isdigit())
    K = k_key.split("_")[-1]
    return (
        f"minADE_{K}={m[f'minADE_{K}']:.3f}  "
        f"minFDE_{K}={m[f'minFDE_{K}']:.3f}  "
        f"P90={m[f'minADE_P90_{K}']:.3f}  "
        f"P95={m[f'minADE_P95_{K}']:.3f}  "
        f"max={m[f'minADE_max_{K}']:.2f}  "
        f"@1s={m.get(f'minADE@1s_{K}', 0):.3f}  "
        f"@3s={m.get(f'minADE@3s_{K}', 0):.3f}  "
        f"@5s={m.get(f'minADE@5s_{K}', 0):.3f}"
    )


def train_one_epoch(model, loader, opt, mean, std, device, t_pred, eps):
    model.train()
    losses = []
    for b in loader:
        x_raw = b["x_raw"].to(device)
        y = b["y"].to(device)
        x = scale_x(x_raw, mean, std, device)
        cv = cv_from_xraw(x_raw, t_pred)
        deltas = model(x)
        pred = cv.unsqueeze(1) + deltas
        loss = wta_loss(pred, y, eps)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())

    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def evaluate(model, loader, mean, std, device, t_pred, fps):
    model.eval()
    preds, gts = [], []
    for b in loader:
        x_raw = b["x_raw"].to(device)
        y = b["y"].to(device)
        x = scale_x(x_raw, mean, std, device)
        cv = cv_from_xraw(x_raw, t_pred)
        deltas = model(x)
        pred = cv.unsqueeze(1) + deltas
        preds.append(pred.cpu())
        gts.append(y.cpu())
    return metrics_topk(torch.cat(preds, dim=0), torch.cat(gts, dim=0), fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gru", "transformer"], required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--pred-sec", type=int, default=5)
    p.add_argument("--data-roots", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--map-k", type=int, default=16)
    p.add_argument("--agent-mode", default="summary")
    p.add_argument("--agent-k", type=int, default=8)
    p.add_argument("--worker-max", type=int, default=2)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--wta-eps", type=float, default=0.05)
    p.add_argument("--run-tag", default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_pred = args.pred_sec * args.fps

    print(f"[device] {device}")
    print(f"[model] MM-{args.model}")
    print(f"[features] {parse_features(args.features)}")
    print(f"[K] {args.k}")
    print(f"[map_k] {args.map_k}")
    print(f"[data_roots] {args.data_roots}")

    train_ds = build_dataset("train", args)
    val_ds = build_dataset("val", args)
    test_ds = build_dataset("test", args)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_context,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_context,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_context,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    print("[scaler] fitting train x scaler...")
    scaler_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_context,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    mean, std = fit_x_scaler(scaler_loader)

    first = next(iter(train_loader))
    input_dim = first["x_raw"].shape[-1]

    if args.model == "gru":
        model = MMGRUContext(input_dim, args.hidden, args.layers, t_pred, args.k, args.dropout).to(device)
    else:
        model = MMTransformerContext(input_dim, args.hidden, args.layers, t_pred, args.k, args.dropout).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[MM-{args.model}] input_dim={input_dim} hidden={args.hidden} layers={args.layers} "
        f"K={args.k} params={n_params/1e3:.1f}k train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
    )

    feat_tag = safe_tag(args.features.replace(",", "_"))
    tag = f"_{safe_tag(args.run_tag)}" if args.run_tag else ""
    run_dir = Path("runs") / f"mm_{args.model}_context_finalpt_5hz_5s_{feat_tag}_mapk{args.map_k}_K{args.k}_seed{args.seed}{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = float("inf")
    bad = 0
    log = []

    for ep in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, mean, std, device, t_pred, args.wta_eps)
        metrics = evaluate(model, val_loader, mean, std, device, t_pred, args.fps)
        sched.step()

        score = metrics[f"minADE_{args.k}"]
        mark = "*" if score < best else " "
        print(f"[ep{ep:03d}]{mark} loss={loss:.4f}  val {fmt_metrics(metrics)}", flush=True)

        log.append({"epoch": ep, "loss": loss, **metrics})

        if score < best:
            best = score
            bad = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "x_mean": mean,
                    "x_std": std,
                    "val_metrics": metrics,
                },
                run_dir / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop @ ep{ep} best val minADE_{args.k}={best:.3f}")
                break

    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    mean = ckpt["x_mean"]
    std = ckpt["x_std"]

    test_metrics = evaluate(model, test_loader, mean, std, device, t_pred, args.fps)
    (run_dir / "metrics_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    print(f"[TEST] {fmt_metrics(test_metrics)}")
    print(f"saved: {run_dir}")


if __name__ == "__main__":
    main()
