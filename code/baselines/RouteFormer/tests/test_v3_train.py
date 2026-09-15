import torch

from V3_train import WZEncoder, WZRouteformer


def test_wz_token_format_and_encoder():
    batch = {
        "wz_feat": torch.tensor([[[1., 2., 1.], [3., 4., 1.], [5., 6., 1.],
                                   [7., 8., 1.], [9., 10., 1.]]]),
        "wz_worker_feat": torch.tensor([[[11., 12., 1.], [13., 14., 0.]]]),
        "wz_mask": torch.ones(1, 5, dtype=torch.bool),
        "wz_worker_mask": torch.tensor([[True, False]]),
    }
    tokens, mask = WZRouteformer._tokens(batch)
    assert tokens.shape == (1, 7, 5)
    assert mask.shape == (1, 7)
    assert tokens[0, 0, 2:].tolist() == [1.0, 0.0, 0.0]
    assert tokens[0, 4, 2:].tolist() == [0.0, 1.0, 0.0]
    assert tokens[0, 5, 2:].tolist() == [0.0, 0.0, 1.0]

    output = WZEncoder()(tokens, mask)
    assert output.shape == (1, 5)
    output.sum().backward()


def test_wz_encoder_handles_empty_set():
    encoder = WZEncoder()
    output = encoder(torch.zeros(2, 7, 5), torch.zeros(2, 7, dtype=torch.bool))
    assert output.shape == (2, 5)
    assert torch.isfinite(output).all()
