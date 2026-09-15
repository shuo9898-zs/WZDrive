"""K=6 multimodal output adapter for the original RouteFormer."""

from __future__ import annotations

import torch
from torch import nn


class RouteformerK6(nn.Module):
    """Wrap RouteFormer and return six trajectories plus mode logits."""

    def __init__(self, routeformer: nn.Module, num_modes: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.routeformer = routeformer
        self.num_modes = num_modes
        self.point_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU())
        self.residual_head = nn.Linear(hidden_dim, num_modes * 2)
        self.mode_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_modes)
        )
        # Small mode-specific residuals break WTA ties without overwhelming
        # the original RouteFormer trajectory at initialization.
        nn.init.normal_(self.residual_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, batch, target_batch=None) -> tuple[torch.Tensor, torch.Tensor]:
        base = self.routeformer(batch, target_batch)
        if isinstance(base, tuple):
            base = base[0]
        if base.ndim != 3 or base.shape[-1] != 2:
            raise ValueError("RouteFormer output must have shape [B,T,2]")

        features = self.point_encoder(base)
        residuals = self.residual_head(features).view(
            base.shape[0], base.shape[1], self.num_modes, 2
        ).permute(0, 2, 1, 3)
        pred_trajs = base[:, None] + residuals
        mode_logits = self.mode_head(features.mean(dim=1))
        return pred_trajs, mode_logits


__all__ = ["RouteformerK6"]
