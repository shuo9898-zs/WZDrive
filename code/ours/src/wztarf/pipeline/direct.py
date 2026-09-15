"""HeadOnly, Direct-K6 and AnchorCal training stages."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from wztarf.losses.supervised import LossWeights, supervised_loss
from wztarf.models import WZTARF, WZTARFConfig

from .common import (
    exact_metric_parts,
    evaluate_model,
    extract_model_state,
    move_to_device,
    save_stage_checkpoint,
    seed_stage,
    torch_load,
    write_json,
)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=bool(enabled and device.type == "cuda"),
    )


@torch.no_grad()
def _evaluate_model_stage(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
) -> dict[str, float]:
    """Historical Trainer.validate metric path for stage selection.

    Target/Anchor used BF16 autocast when use_amp=True; HEADONLY was FP32.
    """
    model.eval()
    totals = {key: 0.0 for key in ("ADE", "FDE", "XADE", "XFDE", "YADE", "YFDE")}
    count = 0
    for batch_cpu in loader:
        batch = move_to_device(batch_cpu, device)
        with _autocast(device, use_amp):
            output = model(batch)
        parts = exact_metric_parts(output["pred_xy"].float(), batch["future_xy"].float())
        n = int(batch["future_xy"].shape[0])
        count += n
        for key in totals:
            totals[key] += float(parts[key].sum())
    return {key: value / max(count, 1) for key, value in totals.items()}


def _zero_training_dropout(model: nn.Module) -> None:
    """Match the recovered late-stage recipe without switching trainable RNNs to eval mode."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
        elif isinstance(module, nn.MultiheadAttention):
            module.dropout = 0.0


def _headonly_weights() -> LossWeights:
    """Exact REPRO_HEADONLY_FRESH supervised budget."""
    return LossWeights(
        trajectory=1.0,
        endpoint=1.0,
        route_progress_supervision=1.0,
        classification=0.0,
        behavior=0.0,
        ranking_quality=0.0,
        ranking_pairwise=0.0,
        lane=0.0,
        topology=0.0,
        topo_diversity=0.0,
        route_coverage=0.0,
        route=0.0,
        angle=0.0,
        dynamics=0.0,
        diversity=0.0,
        road=0.0,
        wz_geometry=0.0,
        worker=0.0,
        refinement=0.0,
    )


def _make_epoch_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_cfg: Any,
    epochs: int,
):
    """Mirror the historical scripts/train.py epoch-level scheduler."""
    if not scheduler_cfg:
        return None
    if isinstance(scheduler_cfg, str):
        scheduler_type = scheduler_cfg.lower()
        scheduler_cfg = {"type": scheduler_type}
    else:
        scheduler_type = str(scheduler_cfg.get("type", "none")).lower()
    if scheduler_type == "none":
        return None
    if scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(epochs), 1),
            eta_min=float(scheduler_cfg.get("eta_min", 0.0)),
        )
    raise ValueError(f"Unsupported scheduler type: {scheduler_type}")


def train_dense_progress_headonly(
    *,
    progressfix_checkpoint: str | Path,
    config: Mapping[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: str | Path,
) -> Path:
    """Exact historical ProgressFix -> REPRO_HEADONLY_FRESH transition.

    Historical WZ lineage:
      ProgressFix: 247 tensors / 2,243,801 parameters
      HEADONLY:    +10 fresh dense-progress tensors / +54,681 parameters

    The inherited 247 tensors are loaded bit-for-bit and frozen.  Only the
    three newly introduced dense-progress modules are trainable.

    For configurations without the explicit historical ProgressFix stage
    (currently the compatibility path used by No-WZ), the pre-existing
    257->257 behavior remains available and is gated by the config.
    """
    cfg = config["canonical_pipeline"]["dense_progress_headonly"]
    progressfix_cfg = config["canonical_pipeline"].get("progressfix", {})
    require_historical_transition = bool(progressfix_cfg.get("enabled", False))

    seed = int(cfg.get("seed", config["experiment"].get("seed", 2023)))
    seed_stage(seed)
    torch.set_float32_matmul_precision("high")

    model_cfg = dict(config["model"])
    model_cfg.update(
        use_dense_progress_repair=True,
        use_direct_decoder=False,
        use_direct_anchor_calibration=False,
        use_direct_longitudinal_repair=False,
        aux_dropout_controls=float(cfg.get("aux_dropout_controls", 0.1)),
        aux_dropout_gaze=float(cfg.get("aux_dropout_gaze", 0.1)),
        aux_dropout_workers=float(cfg.get("aux_dropout_workers", 0.1)),
    )

    # Construct AFTER seed_stage exactly at the historical HEADONLY boundary.
    # This is where the 10 dense-progress tensors are born.
    model = WZTARF(WZTARFConfig(**model_cfg))
    constructed_state = model.state_dict()
    out_tensors, out_params = _state_fingerprint(constructed_state)
    if (out_tensors, out_params) != (257, 2298482):
        raise RuntimeError(
            "HEADONLY constructed model fingerprint mismatch: "
            f"got {out_tensors}/{out_params}; expected 257/2298482"
        )

    source_state = extract_model_state(torch_load(progressfix_checkpoint))
    in_tensors, in_params = _state_fingerprint(source_state)

    dense_prefixes = (
        "route_progress.hard_route_geometry_encoder.",
        "route_progress.dense_progress_fusion.",
        "route_progress.dense_progress_residual_head.",
    )

    if require_historical_transition:
        if (in_tensors, in_params) != (247, 2243801):
            raise RuntimeError(
                "Historical HEADONLY must consume fresh ProgressFix "
                "247/2243801; got "
                f"{in_tensors}/{in_params} from {progressfix_checkpoint}. "
                "Refusing to collapse/skip ProgressFix."
            )

        result = model.load_state_dict(source_state, strict=False)
        missing = sorted(result.missing_keys)
        unexpected = sorted(result.unexpected_keys)
        if unexpected:
            raise RuntimeError(
                "ProgressFix -> HEADONLY unexpected tensors: " + repr(unexpected)
            )
        if len(missing) != 10:
            raise RuntimeError(
                "ProgressFix -> HEADONLY must introduce exactly 10 tensors; "
                f"got {len(missing)}: {missing}"
            )
        bad_missing = [
            key for key in missing
            if not any(key.startswith(prefix) for prefix in dense_prefixes)
        ]
        if bad_missing:
            raise RuntimeError(
                "ProgressFix -> HEADONLY missing unexpected keys: "
                + repr(bad_missing)
            )
        missing_params = sum(int(constructed_state[key].numel()) for key in missing)
        if missing_params != 54681:
            raise RuntimeError(
                "ProgressFix -> HEADONLY fresh parameter count mismatch: "
                f"got {missing_params}; expected 54681"
            )

        # Strong inheritance proof: every source tensor must survive loading
        # bit-for-bit. This catches accidental reconstruction/reinitialization.
        loaded_state = model.state_dict()
        inherited_bad = [
            key for key, value in source_state.items()
            if key not in loaded_state or not torch.equal(value.cpu(), loaded_state[key].detach().cpu())
        ]
        if inherited_bad:
            raise RuntimeError(
                "ProgressFix inheritance is not bit-identical for: "
                + repr(inherited_bad[:20])
            )
        print(
            "[HEADONLY] historical boundary verified: "
            "247 inherited tensors bit-identical; "
            "10 fresh tensors / 54,681 params added.",
            flush=True,
        )
    else:
        # Compatibility path: preserve V2's old 257 -> 257 transition for
        # configurations that have no historical ProgressFix stage.
        if (in_tensors, in_params) != (257, 2298482):
            raise RuntimeError(
                "HEADONLY compatibility input fingerprint mismatch: "
                f"got {in_tensors}/{in_params}; expected 257/2298482"
            )
        model.load_state_dict(source_state, strict=True)
        missing = []

    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    dense_modules = (
        model.route_progress.hard_route_geometry_encoder,
        model.route_progress.dense_progress_fusion,
        model.route_progress.dense_progress_residual_head,
    )
    if any(module is None for module in dense_modules):
        raise RuntimeError("HEADONLY dense-progress modules were not constructed")
    for module in dense_modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(int(p.numel()) for p in trainable)
    frozen_params = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    if trainable_params != 54681:
        raise RuntimeError(
            f"HEADONLY trainable parameter mismatch: {trainable_params}; expected 54681"
        )
    if frozen_params != 2243801:
        raise RuntimeError(
            f"HEADONLY frozen parameter mismatch: {frozen_params}; expected 2243801"
        )

    # Historical standalone train.py passed model.parameters() to AdamW.
    # Frozen tensors have no gradients, so only the 54,681 trainable params move.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 2.0e-4)),
        weight_decay=float(cfg.get("weight_decay", 1.0e-4)),
    )
    epochs = int(cfg.get("epochs", 3))
    scheduler = _make_epoch_scheduler(optimizer, cfg.get("scheduler"), epochs)
    fde_w = float(cfg.get("composite_fde_weight", 0.25))
    grad_clip = float(cfg.get("grad_clip_norm", 5.0))
    use_amp = bool(cfg.get("use_amp", False))
    beta_assign = float(cfg.get("beta_assign", 1.0))
    weights = _headonly_weights()

    history: list[dict[str, Any]] = []
    best_state = None
    best_score = float("inf")
    best_epoch = 0
    best_val = None

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        nonfinite_grad = 0
        nonfinite_loss = 0
        for batch_cpu in train_loader:
            batch = move_to_device(batch_cpu, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                output = model(batch)
                loss = supervised_loss(
                    output,
                    batch,
                    weights=weights,
                    beta_assign=beta_assign,
                    classification_temperature=float(config["training"].get("classification_temperature", 1.0)),
                    fps=int(config["data"].get("fps", 5)),
                    goal_association_tolerance_m=float(config["training"].get("goal_association_tolerance_m", 0.25)),
                    road_gt_tolerance_m=float(config["training"].get("road_gt_tolerance_m", 0.25)),
                ).total
            if not bool(torch.isfinite(loss)):
                nonfinite_loss += 1
                optimizer.zero_grad(set_to_none=True)
                if nonfinite_loss >= 8:
                    raise FloatingPointError(
                        f"HEADONLY had {nonfinite_loss} non-finite losses in epoch {epoch}"
                    )
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, grad_clip, error_if_nonfinite=False
            )
            if not bool(torch.isfinite(grad_norm)):
                nonfinite_grad += 1
                optimizer.zero_grad(set_to_none=True)
                if nonfinite_grad >= 8:
                    raise FloatingPointError(
                        f"HEADONLY had {nonfinite_grad} non-finite gradients in epoch {epoch}"
                    )
                continue
            optimizer.step()
            n = int(batch["future_xy"].shape[0])
            running += float(loss.detach()) * n
            seen += n

        val = _evaluate_model_stage(model, val_loader, device, use_amp=use_amp)
        score = float(val["ADE"] + fde_w * val["FDE"])
        history.append({
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val": val,
            "J_val": score,
            "nonfinite_grad": nonfinite_grad,
            "nonfinite_loss": nonfinite_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
        })
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_val = dict(val)
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        print(
            f"[HEADONLY E{epoch:02d}] VAL={val['ADE']:.4f}/{val['FDE']:.4f} "
            f"J={score:.4f} lr={optimizer.param_groups[0]['lr']:.7g}",
            flush=True,
        )
        if scheduler is not None:
            scheduler.step()

    if best_state is None:
        raise RuntimeError("No HEADONLY checkpoint selected")

    model.load_state_dict(best_state, strict=True)
    final_tensors, final_params = _state_fingerprint(model.state_dict())
    if (final_tensors, final_params) != (257, 2298482):
        raise RuntimeError(
            f"HEADONLY output fingerprint mismatch: {final_tensors}/{final_params}"
        )

    out_dir = Path(out_dir)
    checkpoint = save_stage_checkpoint(
        out_dir / "dense_progress_headonly.pt",
        model=model,
        config=config,
        stage="dense_progress_headonly",
        extra={
            "selected_epoch": best_epoch,
            "selected_validation": best_val,
            "selected_J_val": best_score,
            "history": history,
            "progressfix_input_fingerprint": {
                "tensors": in_tensors,
                "params": in_params,
            },
            "fresh_headonly_tensors": missing,
            "trainable_parameters": trainable_params,
            "frozen_parameters": frozen_params,
            "structural_fingerprint": {
                "tensors": final_tensors,
                "params": final_params,
            },
            "historical_reference": {
                "selected_epoch": 3,
                "ADE": 2.5623061656951904,
                "FDE": 5.340317726135254,
                "J_val": 3.897385597229004,
            },
        },
    )
    write_json(
        out_dir / "dense_progress_headonly_history.json",
        {
            "history": history,
            "selected_epoch": best_epoch,
            "selected_validation": best_val,
        },
    )
    return checkpoint


def _direct_target_weights() -> LossWeights:
    """Recovered TARGET08_16 supervised budget.

    The non-zero coefficients are identifiable from the archived TARGET08_16
    validation summaries.  This is the Direct-K6 stage that actually fed the
    successful fresh AnchorCal reproduction; it is not the later
    generator/repair diagnostic branch.
    """
    return LossWeights(
        trajectory=1.0,
        endpoint=1.5,
        classification=0.25,
        behavior=0.0,
        ranking_quality=0.0,
        ranking_pairwise=0.0,
        lane=0.0,
        topology=0.0,
        topo_diversity=0.0,
        route_coverage=0.0,
        route=0.0,
        angle=0.0,
        dynamics=0.05,
        diversity=0.05,
        road=0.0,
        wz_geometry=0.0,
        worker=0.0,
        refinement=0.0,
        route_progress_supervision=0.0,
    )


def _anchor_calibration_weights() -> LossWeights:
    return LossWeights(
        trajectory=1.0,
        endpoint=1.5,
        classification=0.0,
        behavior=0.0,
        ranking_quality=0.0,
        ranking_pairwise=0.0,
        lane=0.0,
        topology=0.0,
        topo_diversity=0.0,
        route_coverage=0.0,
        route=0.0,
        angle=0.0,
        dynamics=0.0,
        diversity=0.0,
        road=0.0,
        wz_geometry=0.0,
        worker=0.0,
        refinement=0.0,
        route_progress_supervision=0.0,
    )


def _state_fingerprint(state: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    return len(state), sum(int(value.numel()) for value in state.values())


def build_direct_target(
    headonly_checkpoint: str | Path,
    config: Mapping[str, Any],
) -> WZTARF:
    """Build the historical TARGET08_16 Direct-K6 model from a non-direct parent.

    The recovered successful AnchorCal input had exactly 314 tensors and
    2,822,517 parameters: Direct-K6 present, anchor and longitudinal repair
    absent.  TARGET08_16 created the 57 Direct decoder tensors fresh.
    """
    model_cfg = dict(config["model"])
    model_cfg.update(
        use_direct_decoder=True,
        use_dense_progress_repair=True,
        use_direct_anchor_calibration=False,
        use_direct_longitudinal_repair=False,
    )
    model = WZTARF(WZTARFConfig(**model_cfg))
    state = extract_model_state(torch_load(headonly_checkpoint))
    if any(key.startswith("direct_trajectory_decoder.") for key in state):
        raise RuntimeError(
            "TARGET08_16 requires a non-direct parent checkpoint; Direct decoder tensors were already present."
        )
    result = model.load_state_dict(state, strict=False)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"HEADONLY -> TARGET08_16 had unexpected tensors: {unexpected}")
    missing = list(result.missing_keys)
    bad_missing = [key for key in missing if not key.startswith("direct_trajectory_decoder.")]
    if bad_missing:
        raise RuntimeError(f"HEADONLY -> TARGET08_16 unexpected missing tensors: {bad_missing}")
    if len(missing) != 57:
        raise RuntimeError(f"TARGET08_16 expected exactly 57 fresh Direct tensors; got {len(missing)}")
    tensors, params = _state_fingerprint(model.state_dict())
    if (tensors, params) != (314, 2822517):
        raise RuntimeError(
            f"TARGET08_16 structural fingerprint mismatch: got {tensors} tensors/{params} params; "
            "expected 314/2822517"
        )
    return model


def train_direct_target(
    *,
    headonly_checkpoint: str | Path,
    config: Mapping[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: str | Path,
) -> Path:
    """Fresh historical TARGET08_16 Direct-K6 stage.

    This is full-model supervised optimization (not decoder-only training),
    with a fresh 57-tensor Direct-K6 decoder and the archived epoch scheduler/J_val
    selection ADE + 0.25*FDE.
    """
    cfg = config["canonical_pipeline"]["direct_target"]
    seed = int(cfg.get("seed", 2023))
    seed_stage(seed)
    torch.set_float32_matmul_precision("high")
    model = build_direct_target(headonly_checkpoint, config).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 2.0e-4)),
        weight_decay=float(cfg.get("weight_decay", 1.0e-4)),
    )
    epochs = int(cfg.get("epochs", 18))
    scheduler = _make_epoch_scheduler(optimizer, cfg.get("scheduler"), epochs)
    patience = int(cfg.get("patience", 5))
    fde_w = float(cfg.get("composite_fde_weight", 0.25))
    grad_clip = float(cfg.get("grad_clip_norm", 5.0))
    use_amp = bool(cfg.get("use_amp", True))
    beta_assign = float(cfg.get("beta_assign", 1.0))
    weights = _direct_target_weights()

    history: list[dict[str, Any]] = []
    best_state = None
    best_score = float("inf")
    best_epoch = 0
    best_val = None
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        nonfinite_grad = 0
        nonfinite_loss = 0
        for batch_cpu in train_loader:
            batch = move_to_device(batch_cpu, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                output = model(batch)
                loss = supervised_loss(
                    output,
                    batch,
                    weights=weights,
                    beta_assign=beta_assign,
                    classification_temperature=float(config["training"].get("classification_temperature", 1.0)),
                    fps=int(config["data"].get("fps", 5)),
                    goal_association_tolerance_m=float(config["training"].get("goal_association_tolerance_m", 0.25)),
                    road_gt_tolerance_m=float(config["training"].get("road_gt_tolerance_m", 0.25)),
                ).total
            if not bool(torch.isfinite(loss)):
                nonfinite_loss += 1
                optimizer.zero_grad(set_to_none=True)
                if nonfinite_loss >= 8:
                    raise FloatingPointError(f"TARGET08_16 had {nonfinite_loss} non-finite losses in epoch {epoch}")
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip, error_if_nonfinite=False
            )
            if not bool(torch.isfinite(grad_norm)):
                nonfinite_grad += 1
                optimizer.zero_grad(set_to_none=True)
                if nonfinite_grad >= 8:
                    raise FloatingPointError(f"TARGET08_16 had {nonfinite_grad} non-finite gradients in epoch {epoch}")
                continue
            optimizer.step()
            n = int(batch["future_xy"].shape[0])
            running += float(loss.detach()) * n
            seen += n

        val = _evaluate_model_stage(model, val_loader, device, use_amp=use_amp)
        score = float(val["ADE"] + fde_w * val["FDE"])
        record = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val": val,
            "J_val": score,
            "nonfinite_grad": nonfinite_grad,
            "nonfinite_loss": nonfinite_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_val = dict(val)
            bad_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        print(
            f"[TARGET08_16 E{epoch:02d}] VAL={val['ADE']:.4f}/{val['FDE']:.4f} "
            f"J={score:.4f} bestJ={best_score:.4f} lr={optimizer.param_groups[0]['lr']:.7g}",
            flush=True,
        )
        if scheduler is not None:
            scheduler.step()
        if patience > 0 and bad_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError("No TARGET08_16 checkpoint selected")
    model.load_state_dict(best_state, strict=True)
    out_dir = Path(out_dir)
    checkpoint = save_stage_checkpoint(
        out_dir / "direct_target08_16.pt",
        model=model,
        config=config,
        stage="direct_k6_target08_16",
        extra={
            "selected_epoch": best_epoch,
            "selected_validation": best_val,
            "selected_J_val": best_score,
            "history": history,
            "structural_fingerprint": {"tensors": 314, "params": 2822517},
            "historical_fingerprint_reference": {
                "selected_epoch": 6,
                "ADE": 1.893672,
                "FDE": 3.278257,
                "J_val": 2.713235914707184,
            },
        },
    )
    write_json(
        out_dir / "direct_target08_16_history.json",
        {"history": history, "selected_epoch": best_epoch, "selected_validation": best_val},
    )
    return checkpoint


def train_anchor_calibration(
    *,
    direct_target_checkpoint: str | Path,
    config: Mapping[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: str | Path,
) -> Path:
    """Exact recovered AnchorCal transition: 314 tensors -> fresh four-tensor head.

    The input has no anchor head.  AnchorCal constructs it fresh, freezes the
    complete existing predictor, and trains only the 16,770 anchor parameters.
    nn.Dropout/MHA probabilities are zeroed, while the model stays in train
    mode so the historical config-driven whole-modality dropout remains active.
    """
    cfg = config["canonical_pipeline"]["anchor_calibration"]
    seed_stage(int(cfg.get("seed", 2023)))
    source_state = extract_model_state(torch_load(direct_target_checkpoint))
    tensors, params = _state_fingerprint(source_state)
    if (tensors, params) != (314, 2822517):
        raise RuntimeError(
            f"AnchorCal input must be historical Direct-K6 fingerprint 314/2822517; got {tensors}/{params}"
        )
    if any("anchor_correction_head" in key for key in source_state):
        raise RuntimeError("AnchorCal input already contains anchor-correction tensors")

    model_cfg = dict(config["model"])
    model_cfg.update(
        use_direct_decoder=True,
        use_dense_progress_repair=True,
        use_direct_anchor_calibration=True,
        use_direct_longitudinal_repair=False,
    )
    model = WZTARF(WZTARFConfig(**model_cfg))
    result = model.load_state_dict(source_state, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"Direct-K6 -> AnchorCal unexpected tensors: {unexpected}")
    if len(missing) != 4 or any("anchor_correction_head" not in key for key in missing):
        raise RuntimeError(f"AnchorCal expected exactly four fresh anchor tensors; got {missing}")
    tensors, params = _state_fingerprint(model.state_dict())
    if (tensors, params) != (318, 2839287):
        raise RuntimeError(f"AnchorCal model fingerprint mismatch: got {tensors}/{params}; expected 318/2839287")
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    decoder = model.direct_trajectory_decoder
    if decoder is None or decoder.anchor_correction_head is None:
        raise RuntimeError("Anchor calibration head unavailable")
    for parameter in decoder.anchor_correction_head.parameters():
        parameter.requires_grad_(True)
    _zero_training_dropout(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in trainable) != 16770:
        raise RuntimeError("Anchor-only parameter count mismatch")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg.get("learning_rate", 5.0e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    epochs = int(cfg.get("epochs", 10))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(cfg.get("eta_min", 5.0e-5))
    )
    patience = int(cfg.get("patience", 3))
    fde_w = float(cfg.get("composite_fde_weight", 0.5))
    grad_clip = float(cfg.get("grad_clip_norm", 5.0))
    use_amp = bool(cfg.get("use_amp", True))
    beta_assign = float(cfg.get("beta_assign", 1.0))
    weights = _anchor_calibration_weights()
    history: list[dict[str, Any]] = []
    best_state = None
    best_score = float("inf")
    best_epoch = 0
    best_val = None
    bad = 0

    for epoch in range(1, epochs + 1):
        # Historical train.py calls model.train() here.  Do not change this to
        # eval(): cuDNN GRUs must remain train-mode and aux stream dropout is
        # part of the archived recipe.
        model.train()
        running = 0.0
        seen = 0
        for batch_cpu in train_loader:
            batch = move_to_device(batch_cpu, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                output = model(batch)
                loss = supervised_loss(
                    output,
                    batch,
                    weights=weights,
                    beta_assign=beta_assign,
                    classification_temperature=float(config["training"].get("classification_temperature", 1.0)),
                    fps=int(config["data"].get("fps", 5)),
                    goal_association_tolerance_m=float(config["training"].get("goal_association_tolerance_m", 0.25)),
                    road_gt_tolerance_m=float(config["training"].get("road_gt_tolerance_m", 0.25)),
                ).total
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite anchor loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            n = int(batch["future_xy"].shape[0])
            running += float(loss.detach()) * n
            seen += n
        val = _evaluate_model_stage(model, val_loader, device, use_amp=use_amp)
        score = float(val["ADE"] + fde_w * val["FDE"])
        history.append({"epoch": epoch, "train_loss": running / max(seen, 1), "val": val, "J_val": score})
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_val = dict(val)
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"[ANCHOR E{epoch:02d}] VAL={val['ADE']:.4f}/{val['FDE']:.4f} J={score:.4f}", flush=True)
        scheduler.step()
        if patience > 0 and bad >= patience:
            break

    if best_state is None:
        raise RuntimeError("No anchor checkpoint selected")
    model.load_state_dict(best_state, strict=True)
    out_dir = Path(out_dir)
    checkpoint = save_stage_checkpoint(
        out_dir / "anchor_calibrated.pt",
        model=model,
        config=config,
        stage="anchor_calibration_dual_winner",
        extra={
            "selected_epoch": best_epoch,
            "selected_validation": best_val,
            "history": history,
            "trainable_parameters": 16770,
            "fresh_anchor_tensors": 4,
            "input_structural_fingerprint": {"tensors": 314, "params": 2822517},
        },
    )
    write_json(
        out_dir / "anchor_calibration_history.json",
        {"history": history, "selected_epoch": best_epoch, "selected_validation": best_val},
    )
    return checkpoint


