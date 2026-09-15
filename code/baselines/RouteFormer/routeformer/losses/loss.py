"""Training loss and testing metrics for single-mode and K=6 RouteFormer."""

from __future__ import annotations

from typing import Dict, Union

import lightning as L
import torch
import torch.nn.functional as F

Discount = Union[float, Dict[int, float]]


def _discount_at(discount: Discount, epoch: int) -> float:
    if isinstance(discount, (float, int)):
        return float(discount)
    eligible = [key for key in discount if key <= epoch]
    if not eligible:
        raise ValueError("discount_factor schedule must contain an entry at or before epoch 0")
    return float(discount[max(eligible)])


def _point_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_function: str,
    epsilon: float | None,
) -> torch.Tensor:
    error = prediction - target
    if epsilon is not None:
        error = torch.where(error.abs() < epsilon, torch.zeros_like(error), error)
        prediction = target + error
    if loss_function == "mae":
        return error.abs()
    if loss_function == "mse":
        return error.square()
    if loss_function == "smooth_l1":
        return F.smooth_l1_loss(prediction, target, reduction="none")
    raise ValueError(f"Unknown loss function: {loss_function}")


def _discounted_regression(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    discount: float,
    loss_function: str,
    epsilon: float | None,
) -> torch.Tensor:
    """Original RouteFormer temporal loss, extended with a future validity mask."""
    if prediction.shape != target.shape or prediction.ndim < 3:
        raise ValueError(
            f"prediction and target must have identical [B,T,...] shapes, got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if valid_mask.shape != prediction.shape[:2]:
        raise ValueError("valid_mask must have shape [B,T]")

    point_loss = _point_loss(prediction, target, loss_function, epsilon)
    weights = torch.pow(
        prediction.new_tensor(discount),
        torch.arange(prediction.shape[1], device=prediction.device),
    )
    extra_dims = prediction.ndim - 2
    weights = weights.view(1, -1, *([1] * extra_dims))
    mask = valid_mask.to(prediction.dtype).view(
        *valid_mask.shape, *([1] * extra_dims)
    )
    values_per_step = prediction[0, 0].numel()
    denominator = valid_mask.sum().clamp_min(1).to(prediction.dtype) * values_per_step
    return (point_loss * weights * mask).sum() / denominator


class _EpochAwareLoss(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.loss_epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch when the caller uses a scheduled discount factor."""
        self.loss_epoch = int(epoch)

    def _resolve_epoch(self, epoch: int | None) -> int:
        if epoch is not None:
            return int(epoch)
        trainer = getattr(self, "_trainer", None)
        return int(trainer.current_epoch) if trainer is not None else self.loss_epoch


class FutureDiscountedLoss(_EpochAwareLoss):
    """Backward-compatible original RouteFormer single-trajectory loss."""

    def __init__(
        self,
        discount_factor: Discount = 0.9,
        epsilon: float | None = None,
        loss_function: str = "mse",
    ) -> None:
        super().__init__()
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.loss_function = loss_function
        if loss_function not in {"mae", "mse", "smooth_l1"}:
            raise ValueError(f"Unknown loss function: {loss_function}")

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        epoch: int | None = None,
    ) -> torch.Tensor:
        if valid_mask is None:
            valid_mask = torch.ones(
                prediction.shape[:2], dtype=torch.bool, device=prediction.device
            )
        epoch = self._resolve_epoch(epoch)
        return _discounted_regression(
            prediction,
            target,
            valid_mask,
            _discount_at(self.discount_factor, epoch),
            self.loss_function,
            self.epsilon,
        )


class RouteFormerK6TrainingLoss(_EpochAwareLoss):
    """WTA trajectory regression plus mode classification for RouteFormer-K6."""

    def __init__(
        self,
        num_modes: int = 6,
        discount_factor: Discount = 0.99,
        classification_weight: float = 1.0,
        epsilon: float | None = None,
        loss_function: str = "smooth_l1",
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.classification_weight = classification_weight
        if loss_function not in {"mae", "mse", "smooth_l1"}:
            raise ValueError(f"Unknown loss function: {loss_function}")
        self.regression_loss = FutureDiscountedLoss(
            discount_factor=discount_factor,
            epsilon=epsilon,
            loss_function=loss_function,
        )

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self.regression_loss.set_epoch(epoch)

    def forward(
        self,
        pred_trajs: torch.Tensor,
        mode_logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        epoch: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if pred_trajs.ndim != 4 or pred_trajs.shape[-1] != 2:
            raise ValueError("pred_trajs must have shape [B,K,T,2]")
        batch_size, num_modes, future_steps, _ = pred_trajs.shape
        if num_modes != self.num_modes:
            raise ValueError(f"Expected K={self.num_modes}, got K={num_modes}")
        if mode_logits.shape != (batch_size, num_modes):
            raise ValueError("mode_logits must have shape [B,K]")
        if target.shape != (batch_size, future_steps, 2):
            raise ValueError("target must have shape [B,T,2]")
        if valid_mask is None:
            valid_mask = torch.ones(
                batch_size, future_steps, dtype=torch.bool, device=target.device
            )
        if valid_mask.shape != (batch_size, future_steps):
            raise ValueError("valid_mask must have shape [B,T]")

        distance = torch.linalg.vector_norm(pred_trajs - target[:, None], dim=-1)
        denominator = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        ade_per_mode = (
            distance * valid_mask[:, None].to(distance.dtype)
        ).sum(dim=-1) / denominator
        best_mode = ade_per_mode.argmin(dim=-1)
        batch_index = torch.arange(batch_size, device=pred_trajs.device)
        winner = pred_trajs[batch_index, best_mode]

        regression_loss = self.regression_loss(
            winner,
            target,
            valid_mask=valid_mask,
            epoch=self._resolve_epoch(epoch),
        )
        valid_sample = valid_mask.any(dim=-1)
        classification_loss = F.cross_entropy(
            mode_logits[valid_sample], best_mode[valid_sample].detach()
        ) if valid_sample.any() else mode_logits.sum() * 0.0
        total = regression_loss + self.classification_weight * classification_loss

        return {
            "loss": total,
            "reg_loss": regression_loss,
            "cls_loss": classification_loss,
            "best_mode": best_mode,
            "ade_per_mode": ade_per_mode.detach(),
        }


@torch.no_grad()
def routeformer_k6_testing_loss(
    pred_trajs: torch.Tensor,
    mode_logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    criterion: RouteFormerK6TrainingLoss | None = None,
    miss_threshold: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Report test loss and K=6 metrics; this function never backpropagates."""
    if criterion is None:
        criterion = RouteFormerK6TrainingLoss(num_modes=pred_trajs.shape[1])
    if valid_mask is None:
        valid_mask = torch.ones(
            target.shape[:2], dtype=torch.bool, device=target.device
        )
    losses = criterion(pred_trajs, mode_logits, target, valid_mask=valid_mask)

    distance = torch.linalg.vector_norm(pred_trajs - target[:, None], dim=-1)
    mask = valid_mask[:, None].to(distance.dtype)
    count = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    ade = (distance * mask).sum(dim=-1) / count
    final_index = valid_mask.long().sum(dim=-1).sub(1).clamp_min(0)
    fde = distance.gather(
        2, final_index[:, None, None].expand(-1, pred_trajs.shape[1], 1)
    ).squeeze(-1)

    min_ade, min_ade_index = ade.min(dim=-1)
    min_fde, min_fde_index = fde.min(dim=-1)
    probabilities = mode_logits.softmax(dim=-1)
    top1_index = probabilities.argmax(dim=-1)
    batch_index = torch.arange(target.shape[0], device=target.device)

    return {
        "test_loss": losses["loss"],
        "test_reg_loss": losses["reg_loss"],
        "test_cls_loss": losses["cls_loss"],
        "minADE6": min_ade.mean(),
        "minFDE6": min_fde.mean(),
        "FDE_at_minADE6": fde[batch_index, min_ade_index].mean(),
        "ADE_at_minFDE6": ade[batch_index, min_fde_index].mean(),
        "top1ADE": ade[batch_index, top1_index].mean(),
        "top1FDE": fde[batch_index, top1_index].mean(),
        "MR6": (min_fde > miss_threshold).to(distance.dtype).mean(),
        "brier_minFDE6": (
            min_fde + (1.0 - probabilities[batch_index, min_fde_index]).square()
        ).mean(),
    }


__all__ = [
    "FutureDiscountedLoss",
    "RouteFormerK6TrainingLoss",
    "routeformer_k6_testing_loss",
]
