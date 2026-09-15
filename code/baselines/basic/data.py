"""Shared data utilities: dataset loader + collate + CV baseline helper."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from normalize import normalize_agent, normalize_ego, normalize_wz, normalize_xy


class TrajDataset(Dataset):
    """Loads .pt samples from processed/{fps}hz/{split}/."""

    def __init__(self, root: str | Path, cache: bool = True):
        self.paths = sorted(Path(root).glob("*.pt"))
        if not self.paths:
            raise FileNotFoundError(f"no .pt files in {root}")
        self._mem = None
        if cache:
            self._mem = [torch.load(p, map_location="cpu", weights_only=False)
                         for p in self.paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        return self._mem[i] if self._mem is not None \
            else torch.load(self.paths[i], map_location="cpu", weights_only=False)


def collate(batch: list[dict]) -> dict:
    keys = ("ego_hist", "agent_hist", "agent_mask", "wz_feat", "future_xy")
    out = {k: torch.stack([b[k] for b in batch]) for k in keys}
    # Keep raw (un-normalized, metres) copies for evaluation / CV baseline.
    out["future_xy_m"] = out["future_xy"]
    out["ego_hist_m"]  = out["ego_hist"]
    # Normalized versions for the network.
    out["future_xy"]   = normalize_xy(out["future_xy"])
    out["ego_hist"]    = normalize_ego(out["ego_hist"])
    out["agent_hist"]  = normalize_agent(out["agent_hist"])
    out["wz_feat"]     = normalize_wz(out["wz_feat"])
    out["meta"]        = [b.get("meta", {}) for b in batch]
    return out


def cv_baseline_m(ego_hist_m: torch.Tensor, t_pred: int, fps: int) -> torch.Tensor:
    """Constant-velocity rollout in metres.

    ego_hist_m : [B, T_obs, 6]   raw (un-normalized) ego history in metres
    returns    : [B, t_pred, 2]  CV future positions in metres
    """
    last_xy  = ego_hist_m[:, -1, :2]                              # [B, 2]
    # Use last 5 frames average velocity (more stable than 1-frame diff)
    n_avg = min(5, ego_hist_m.size(1) - 1)
    v_per_step = (ego_hist_m[:, -1, :2] - ego_hist_m[:, -1 - n_avg, :2]) / n_avg
    steps = torch.arange(1, t_pred + 1, device=ego_hist_m.device,
                         dtype=last_xy.dtype).view(1, -1, 1)
    return last_xy.unsqueeze(1) + v_per_step.unsqueeze(1) * steps  # [B, t_pred, 2]


def metrics_per_horizon(pred_m: torch.Tensor, gt_m: torch.Tensor, fps: int) -> dict:
    """Single-mode metrics in metres.

    Reports mean ADE/FDE plus tail statistics (P90, P95, max) over the per-sample
    ADE distribution -- needed because a model that is great on average can still
    fail catastrophically on a small fraction of samples.
    """
    err = torch.linalg.norm(pred_m - gt_m, dim=-1)                # [N, T]
    sample_ade = err.mean(dim=-1)                                 # [N]
    sample_fde = err[:, -1]                                       # [N]
    out = {
        "ADE":      sample_ade.mean().item(),
        "FDE":      sample_fde.mean().item(),
        "ADE_P90":  sample_ade.quantile(0.90).item(),
        "ADE_P95":  sample_ade.quantile(0.95).item(),
        "ADE_max":  sample_ade.max().item(),
        "FDE_P90":  sample_fde.quantile(0.90).item(),
        "FDE_P95":  sample_fde.quantile(0.95).item(),
        "FDE_max":  sample_fde.max().item(),
    }
    T = pred_m.size(1)
    for sec in (1, 2, 3, 4, 5):
        i = min(sec * fps, T)
        if i <= 0:
            continue
        out[f"ADE@{sec}s"] = err[:, :i].mean().item()
        out[f"FDE@{sec}s"] = err[:, i - 1].mean().item()
    return out


def metrics_topk(pred_m: torch.Tensor, gt_m: torch.Tensor, fps: int) -> dict:
    """Top-K min metrics in metres + tail stats over per-sample minADE/minFDE.

    pred_m: [N, K, T, 2]   gt_m: [N, T, 2]
    """
    K = pred_m.size(1)
    err = torch.linalg.norm(pred_m - gt_m.unsqueeze(1), dim=-1)   # [N, K, T]
    sample_minade = err.mean(-1).min(-1).values                   # [N]
    sample_minfde = err[..., -1].min(-1).values                   # [N]
    out = {
        f"minADE_{K}":     sample_minade.mean().item(),
        f"minFDE_{K}":     sample_minfde.mean().item(),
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
        if i <= 0:
            continue
        out[f"minADE@{sec}s_{K}"] = err[..., :i].mean(-1).min(-1).values.mean().item()
        out[f"minFDE@{sec}s_{K}"] = err[..., i - 1].min(-1).values.mean().item()
    return out


def fmt_metrics(m: dict) -> str:
    """One-line summary including tail stats."""
    if "ADE" in m:
        return (f"ADE={m['ADE']:.3f}  FDE={m['FDE']:.3f}  "
                f"P90={m['ADE_P90']:.3f}  P95={m['ADE_P95']:.3f}  max={m['ADE_max']:.2f}  "
                f"@1s={m.get('ADE@1s', 0):.3f}  @3s={m.get('ADE@3s', 0):.3f}  @5s={m.get('ADE@5s', 0):.3f}")
    k_key = next(k for k in m if k.startswith("minADE_") and k.split("_")[-1].isdigit())
    K = k_key.split("_")[-1]
    return (f"minADE_{K}={m[f'minADE_{K}']:.3f}  minFDE_{K}={m[f'minFDE_{K}']:.3f}  "
            f"P90={m[f'minADE_P90_{K}']:.3f}  P95={m[f'minADE_P95_{K}']:.3f}  max={m[f'minADE_max_{K}']:.2f}  "
            f"@1s={m.get(f'minADE@1s_{K}', 0):.3f}  @3s={m.get(f'minADE@3s_{K}', 0):.3f}  @5s={m.get(f'minADE@5s_{K}', 0):.3f}")
