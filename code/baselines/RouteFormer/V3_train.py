"""V3: V1 RouteFormer plus a small, independent 5D work-zone branch.

WZ input tokens (up to seven): four boundary corners, one warning sign,
and two worker anchors.  Each valid token is formatted as
[relative_x, relative_y, is_boundary, is_sign, is_worker].

The WZ encoder maps [B,7,5] -> [B,5], repeats the static context over the
ten history steps, and preserves the original fusion rule:
[motion5 | visual64 | wz5] -> Informer input [B,10,74].
Only trajectory2 + future_visual64 are predicted, so c_out remains 66.
"""

from __future__ import annotations

import torch
from torch import nn

import V1_train as v1
from routeformer.io.workzone_dataset import WorkZoneDataConfig, make_dataloader
from routeformer.models import RouteformerConfig
from routeformer.models.gps_backbone import GPSBackboneConfig
from routeformer.models.video_backbone import SwinV2, TimmBackboneConfig


class WZEncoder(nn.Module):
    """Encode a masked set of WZ objects into one lightweight 5D context."""

    def __init__(self, hidden_dim: int = 16, output_dim: int = 5):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output = nn.Linear(hidden_dim * 2, output_dim, bias=False)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.bool() & torch.isfinite(tokens).all(dim=-1)
        encoded = self.point_mlp(torch.nan_to_num(tokens.float()))
        weights = valid.to(encoded.dtype).unsqueeze(-1)
        mean = (encoded * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        maximum = encoded.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        maximum = torch.where(valid.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
        return self.output(torch.cat((mean, maximum), dim=-1))


class WZRouteformer(v1.DenseRouteformer):
    """Keep motion/visual unchanged and insert WZ as a parallel third stream."""

    def __init__(self, config: RouteformerConfig, video_backbone):
        config = config.copy()
        config.gps_backbone_config._enc_in = 5 + 64 + 5
        config.gps_backbone_config._c_out = 2 + 64
        super().__init__(config, video_backbone=video_backbone)
        self.wz_encoder = WZEncoder()

    @staticmethod
    def _tokens(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        wz = batch["wz_feat"][:, :5]
        workers = batch["wz_worker_feat"][:, :2]
        wz_mask = batch["wz_mask"][:, :5]
        worker_mask = batch["wz_worker_mask"][:, :2]

        xy = torch.cat((wz[..., :2], workers[..., :2]), dim=1).float()
        types = xy.new_zeros((*xy.shape[:2], 3))
        boundary_count = min(4, wz.shape[1])
        types[:, :boundary_count, 0] = 1.0
        if wz.shape[1] > 4:
            types[:, 4, 1] = 1.0
        types[:, wz.shape[1] :, 2] = 1.0
        tokens = torch.cat((xy, types), dim=-1)
        mask = torch.cat((wz_mask, worker_mask), dim=1)
        return tokens, mask

    def encode_structured_features(self, batch, motion_features):
        tokens, mask = self._tokens(batch)             # [B,7,5], [B,7]
        context = self.wz_encoder(tokens, mask)         # [B,5]
        return context[:, None].expand(-1, motion_features.shape[1], -1).to(
            motion_features.dtype
        )                                               # [B,10,5]


def build_model(args) -> v1.DenseK6:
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
        with_video=True, with_scene=True, with_gaze=True,
        output_fps=5, video_fps=1, gaze_fps=1,
        rotate_motion=False, decoder_mode="smart",
        dense_prediction=True, dense_loss_ratio=0.5,
        image_embedding_size=64, encoder_hidden_size=64,
        loss_function="smooth_l1", discount_factor={0: args.discount},
    )
    return v1.DenseK6(WZRouteformer(config, video_backbone=SwinV2), num_modes=6)


def loader(args, roots: str, split: str, training: bool):
    config = WorkZoneDataConfig(
        data_roots=v1._roots(roots),
        multimodal_root=args.multimodal_root,
        split=split,
        variant="wz",                 # load WZ only; no control/agents/lanes
        visual_variant="v1",
        media_fps=1,
        load_media=True,
        load_future_media=training,
    )
    return make_dataloader(
        config, args.batch_size, shuffle=training,
        num_workers=args.workers, prefetch_factor=args.prefetch_factor,
    )


def main():
    args = v1.parse_args()
    v1.run_training(
        args,
        build_model_fn=build_model,
        loader_fn=loader,
        run_label=(
            "V3: motion5 + visual64 + WZ5 = 74D, dense_visual=on, K=6, "
            "no control/agents/lanes"
        ),
        default_log_root="Aug3_logging/V3_wz",
    )


if __name__ == "__main__":
    main()
