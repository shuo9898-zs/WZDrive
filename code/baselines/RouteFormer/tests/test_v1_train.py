import torch

from V1_train import V1Loss
from routeformer.io.workzone_dataset import _sample_indices


def test_vanilla_media_sampling_indices():
    assert _sample_indices(10, 5, 1) == [4, 9]
    assert _sample_indices(25, 5, 1) == [4, 9, 14, 19, 24]


def test_v1_three_term_loss_backward():
    prediction = torch.randn(2, 6, 25, 2, requires_grad=True)
    logits = torch.randn(2, 6, requires_grad=True)
    target = torch.randn(2, 25, 2)
    pred_visual = torch.randn(2, 25, 64, requires_grad=True)
    target_visual = torch.randn(2, 25, 64)
    criterion = V1Loss(0.97, 1.0)

    criterion.set_epoch(0)
    warmup = criterion(
        prediction, logits, target,
        pred_visual=pred_visual, target_visual=target_visual,
    )
    assert warmup["visual_weight"].item() == 0.0

    criterion.set_epoch(10)
    losses = criterion(
        prediction, logits, target,
        pred_visual=pred_visual, target_visual=target_visual,
    )
    assert losses["visual_weight"].item() > 0.0
    losses["loss"].backward()
    assert prediction.grad is not None
    assert logits.grad is not None
    assert pred_visual.grad is not None
