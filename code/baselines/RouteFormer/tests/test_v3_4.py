import torch

from routeformer.models.v3_4 import StructuredMotionEncoder


def _batch(batch_size=2, time_steps=10, agents=20, lanes=8, points=12):
    batch = {
        "control_hist": torch.randn(batch_size, time_steps, 3),
        "control_mask": torch.ones(batch_size, time_steps, dtype=torch.bool),
        "agent_hist": torch.randn(batch_size, time_steps, agents, 11),
        "agent_mask": torch.zeros(batch_size, time_steps, agents, dtype=torch.bool),
        "lane_feat": torch.randn(batch_size, lanes, points, 8),
        "lane_point_mask": torch.zeros(batch_size, lanes, points, dtype=torch.bool),
        "lane_mask": torch.zeros(batch_size, lanes, dtype=torch.bool),
    }
    batch["agent_hist"][..., 7:10] = 0
    batch["agent_mask"][:, :, 0] = True
    batch["agent_hist"][:, :, 0, 7] = 1
    batch["agent_hist"][:, :, 0, 2] = 0.4
    batch["lane_mask"][:, 0] = True
    batch["lane_point_mask"][:, 0, :4] = True
    return batch


def test_v3_has_fixed_zero_wz_stream_and_finite_backward():
    batch = _batch()
    model = StructuredMotionEncoder("v3")
    motion = torch.randn(2, 10, 5, requires_grad=True)
    output = model(batch, motion)

    assert output.shape == (2, 10, 20)
    assert torch.isfinite(output).all()
    assert torch.equal(output[..., 15:20], torch.zeros_like(output[..., 15:20]))
    output.square().mean().backward()
    assert motion.grad is None


def test_v4_uses_valid_wz_and_survives_fully_masked_rows():
    batch = _batch()
    batch.update(
        wz_feat=torch.randn(2, 5, 3),
        wz_mask=torch.zeros(2, 5, dtype=torch.bool),
        wz_worker_feat=torch.randn(2, 2, 3),
        wz_worker_mask=torch.zeros(2, 2, dtype=torch.bool),
    )
    batch["wz_mask"][0, 0] = True
    model = StructuredMotionEncoder("v4")
    motion = torch.randn(2, 10, 5, requires_grad=True)
    output = model(batch, motion)

    assert output.shape == (2, 10, 20)
    assert torch.isfinite(output).all()
    assert output[0, :, 15:20].abs().sum() > 0
    assert torch.equal(output[1, :, 15:20], torch.zeros_like(output[1, :, 15:20]))
    output.square().mean().backward()
    assert motion.grad is None


if __name__ == "__main__":
    test_v3_has_fixed_zero_wz_stream_and_finite_backward()
    test_v4_uses_valid_wz_and_survives_fully_masked_rows()
    print("V3/V4 structured-motion tests passed")
