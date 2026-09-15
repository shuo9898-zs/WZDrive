"""Work-zone `.pt` + timestamped-media loader for RouteFormer V1--V4."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

Variant = Literal["v1", "v2", "v3", "v4", "wz"]


@dataclass(frozen=True)
class WorkZoneDataConfig:
    data_roots: tuple[str | Path, ...]
    multimodal_root: str | Path
    split: Literal["train", "val", "test"] = "train"
    variant: Variant = "v1"
    # V3/V4 keep the original V1 visual setup.
    visual_variant: Literal["v1", "v2"] = "v1"
    fps: int = 5
    history_steps: int = 10
    future_steps: int = 25
    image_size: tuple[int, int] = (224, 224)  # H, W
    max_frame_delta_us: int = 150_000
    load_media: bool = True
    media_fps: int | None = None
    load_future_media: bool = False
    # Raw Driving-UI gaze is recorded at 1920x1080, while exported UI frames are smaller.
    gaze_source_size: tuple[int, int] = (1920, 1080)  # W, H
    front_gaze_size: tuple[int, int] = (640, 360)  # homography output W, H
    gaze_homography: str | Path | torch.Tensor | np.ndarray | None = None


@dataclass(frozen=True)
class _Sample:
    pt_path: Path
    lap: str


def _lap_name(root: Path) -> str:
    # The caller may pass either the dataset root
    # (processed_final_lap1) or a resolved split (.../5hz/train).
    match = re.search(r"lap([12])", str(root), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot infer lap from data root: {root}")
    return f"lap{match.group(1)}"


def _split_dir(root: Path, fps: int, split: str) -> Path:
    if root.is_dir() and root.name.lower() == split.lower():
        return root
    for path in (root / f"{fps}hz" / split, root / split):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No '{split}' split under {root}")


def _timestamp_us(path: Path) -> int:
    """Read the final Unix timestamp in a media filename (seconds/ms/us supported)."""
    matches = re.findall(r"(?<!\d)(\d{10,16})(?:\.(\d{1,6}))?(?!\d)", path.stem)
    if not matches:
        raise ValueError(f"No Unix timestamp in filename: {path.name}")
    whole, fraction = matches[-1]
    value = int(whole)
    if len(whole) <= 10:
        return value * 1_000_000 + int((fraction or "").ljust(6, "0"))
    if len(whole) <= 13:
        return value * 1_000
    return value


@lru_cache(maxsize=512)
def _media_index(directory: str) -> tuple[tuple[int, ...], tuple[Path, ...]]:
    pairs = []
    for path in Path(directory).iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        try:
            pairs.append((_timestamp_us(path), path))
        except ValueError:
            continue
    pairs.sort(key=lambda x: x[0])
    if not pairs:
        raise FileNotFoundError(f"No timestamped images in {directory}")
    times, paths = zip(*pairs)
    return times, paths


def _nearest_paths(directory: Path, query_us: Sequence[int], tolerance_us: int):
    times, paths = _media_index(str(directory))
    result = []
    for query in query_us:
        pos = bisect.bisect_left(times, query)
        candidates = [i for i in (pos - 1, pos) if 0 <= i < len(times)]
        best = min(candidates, key=lambda i: abs(times[i] - query))
        result.append(paths[best] if abs(times[best] - query) <= tolerance_us else None)
    return result


@lru_cache(maxsize=512)
def _gaze_index(path: str) -> tuple[tuple[int, ...], torch.Tensor]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append((int(row["timestamp_us"]), float(row["gaze_x"]), float(row["gaze_y"])))
            except (KeyError, TypeError, ValueError):
                continue
    if not rows:
        raise ValueError(f"No valid gaze rows in {path}")
    rows.sort(key=lambda row: row[0])
    return tuple(row[0] for row in rows), torch.tensor([row[1:] for row in rows])


def _nearest_gaze(path: Path, query_us: Sequence[int], tolerance_us: int):
    times, points = _gaze_index(str(path))
    output, valid = [], []
    for query in query_us:
        pos = bisect.bisect_left(times, query)
        candidates = [i for i in (pos - 1, pos) if 0 <= i < len(times)]
        best = min(candidates, key=lambda i: abs(times[i] - query))
        ok = abs(times[best] - query) <= tolerance_us and torch.isfinite(points[best]).all()
        output.append(points[best] if ok else torch.zeros(2))
        valid.append(bool(ok))
    return torch.stack(output).float(), torch.tensor(valid, dtype=torch.bool)


def _sample_indices(length: int, output_fps: int, media_fps: int) -> list[int]:
    if output_fps % media_fps:
        raise ValueError("media_fps must divide fps")
    stride = output_fps // media_fps
    return list(range(stride - 1, length, stride))


def _read_sequence(
    paths: Sequence[Path | None],
    size: tuple[int, int],
    half: Literal["left", "right"] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    frames, valid, source_size = [], [], None
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path is not None else None
        if image is None:
            frames.append(torch.zeros(3, *size, dtype=torch.float32))
            valid.append(False)
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        source_size = source_size or (image.shape[1], image.shape[0])
        if half is not None:
            middle = image.shape[1] // 2
            image = image[:, :middle] if half == "left" else image[:, middle:]
        image = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        frames.append(torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0))
        valid.append(True)
    return torch.stack(frames), torch.tensor(valid, dtype=torch.bool), source_size


def _load_homography(value) -> torch.Tensor | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        matrix = value.float()
    elif isinstance(value, np.ndarray):
        matrix = torch.from_numpy(value).float()
    else:
        path = Path(value)
        if path.suffix.lower() == ".npy":
            matrix = torch.from_numpy(np.load(path)).float()
        elif path.suffix.lower() == ".json":
            matrix = torch.tensor(json.loads(path.read_text(encoding="utf-8")), dtype=torch.float32)
        else:
            loaded = torch.load(path, map_location="cpu", weights_only=False)
            matrix = torch.as_tensor(loaded).float()
    if matrix.shape != (3, 3):
        raise ValueError(f"gaze_homography must be [3,3], got {tuple(matrix.shape)}")
    return matrix


def _map_gaze(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    homogeneous = torch.cat((points.float(), torch.ones_like(points[:, :1])), dim=-1)
    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2:3]
    safe = denominator.abs() > 1e-8
    divisor = torch.where(safe, denominator, torch.ones_like(denominator))
    xy = mapped[:, :2] / divisor
    return torch.where(safe, xy, torch.full_like(xy, -1.0))


def _to_pixels(points: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Convert the stored centered-normalized gaze coordinates to pixels."""
    return (points.float() + 1.0) * 0.5 * torch.tensor(size, dtype=torch.float32)


def _to_centered_normalized(points: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return points.float() * 2.0 / torch.tensor(size, dtype=torch.float32) - 1.0


class WorkZoneRouteFormerDataset(Dataset):
    """Load one trajectory window and its observation-only multimodal context."""

    V3_KEYS = (
        "control_hist", "control_mask", "agent_hist", "agent_mask", "lane_feat",
        "lane_point_mask", "lane_mask", "lane_boundary_source", "lane_width_mask",
        "lane_cont_attr", "lane_type_id", "lane_mark_type", "lane_quality_flags",
        "lane_attr", "lane_edge_index", "lane_edge_type", "lane_edge_mask",
    )
    V4_KEYS = ("wz_feat", "wz_worker_feat")

    def __init__(self, config: WorkZoneDataConfig):
        self.config = config
        if config.variant not in {"v1", "v2", "v3", "v4", "wz"}:
            raise ValueError(f"Unknown variant: {config.variant}")
        self.multimodal_root = Path(config.multimodal_root)
        self.visual_variant = (
            config.variant if config.variant in {"v1", "v2"} else config.visual_variant
        )
        self.homography = _load_homography(config.gaze_homography)
        if self.visual_variant == "v2" and self.homography is None:
            raise ValueError("V2 visuals require an explicit Driving-UI -> camera_front homography")
        if config.media_fps is not None and config.fps % config.media_fps:
            raise ValueError("media_fps must divide fps")

        self.samples = []
        for raw_root in config.data_roots:
            root = Path(raw_root)
            lap = _lap_name(root)
            self.samples.extend(
                _Sample(path, lap)
                for path in sorted(_split_dir(root, config.fps, config.split).glob("*.pt"))
            )
        if not self.samples:
            raise RuntimeError(f"No .pt samples found for split={config.split}")

    def __len__(self) -> int:
        return len(self.samples)

    @lru_cache(maxsize=512)
    def _leaf_index(self, participant: str, scenario: str, lap: str) -> dict:
        path = self.multimodal_root / participant / scenario / lap / "pt_windows.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def _window(self, sample: _Sample, data: dict) -> tuple[dict, Path, dict]:
        meta = data.get("meta", {})
        participant, scenario = meta.get("participant"), meta.get("scenario")
        if not participant or not scenario:
            raise KeyError(f"Missing participant/scenario in {sample.pt_path}")
        leaf = self._leaf_index(str(participant), str(scenario), sample.lap)
        pt_file = sample.pt_path.name
        if pt_file not in leaf["windows"]:
            raise KeyError(f"pt_file={pt_file!r} absent from {participant}/{scenario}/{sample.lap}")
        folder = self.multimodal_root / participant / scenario / sample.lap
        return leaf["windows"][pt_file], folder, leaf

    def _visuals(self, folder: Path, times: Sequence[int]):
        cfg = self.config
        if self.visual_variant == "v1":
            scene_paths = _nearest_paths(folder / "camera_front", times, cfg.max_frame_delta_us)
            left, left_mask, _ = _read_sequence(scene_paths, cfg.image_size, "left")
            right, right_mask, _ = _read_sequence(scene_paths, cfg.image_size, "right")
            fov_paths = _nearest_paths(folder / "driving_ui", times, cfg.max_frame_delta_us)
            front, front_mask, _ = _read_sequence(fov_paths, cfg.image_size)
            gaze_size = cfg.gaze_source_size
        else:
            left_paths = _nearest_paths(folder / "camera_left", times, cfg.max_frame_delta_us)
            right_paths = _nearest_paths(folder / "camera_right", times, cfg.max_frame_delta_us)
            front_paths = _nearest_paths(folder / "camera_front", times, cfg.max_frame_delta_us)
            left, left_mask, _ = _read_sequence(left_paths, cfg.image_size)
            right, right_mask, _ = _read_sequence(right_paths, cfg.image_size)
            front, front_mask, source_size = _read_sequence(front_paths, cfg.image_size)
            gaze_size = source_size
        return left, right, front, left_mask, right_mask, front_mask, gaze_size

    def _sampled_visuals(self, folder: Path, times: Sequence[int]):
        media_fps = self.config.media_fps or self.config.fps
        indices = _sample_indices(len(times), self.config.fps, media_fps)
        sampled = self._visuals(folder, [times[index] for index in indices])
        output = []
        for value in sampled[:6]:
            shape = (len(times), *value.shape[1:])
            full = value.new_zeros(shape)
            full[indices] = value
            output.append(full)
        return (*output, sampled[6])

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        data = torch.load(sample.pt_path, map_location="cpu", weights_only=False)
        ego = data["ego_hist"].float()[-self.config.history_steps :]
        future = data["future_xy"].float()[: self.config.future_steps]
        if len(ego) != self.config.history_steps or len(future) != self.config.future_steps:
            raise ValueError(f"Unexpected horizon in {sample.pt_path}")

        window, folder, leaf = self._window(sample, data)
        times = np.linspace(
            window["observation"]["start_us"],
            window["observation"]["end_us"],
            self.config.history_steps,
        ).round().astype(np.int64).tolist()
        stored_gaze = data["gaze_feat"].float()[-self.config.history_steps :, :2]
        gaze_mask = data.get("gaze_mask", torch.ones(len(stored_gaze), dtype=torch.bool)).bool()
        gaze_pixels = _to_pixels(stored_gaze, self.config.gaze_source_size)

        out = {
            "pt_file": sample.pt_path.name,
            "pt_path": str(sample.pt_path),
            "lap": sample.lap,
            "session_id": leaf["session_id"],
            "timestamps_us": torch.tensor(times, dtype=torch.int64),
            "gps": ego[:, :2],                 # original RouteFormer-compatible alias
            "ego_hist": ego,
            "future_xy": future,
            "gaze_pixels": gaze_pixels,
            "gaze_mask": gaze_mask,
            "meta": {**data.get("meta", {}), "window": window},
        }

        gaze_size = None
        if self.config.load_media:
            visuals = self._sampled_visuals(folder, times)
            left, right, front, left_mask, right_mask, front_mask, gaze_size = visuals
            out.update(
                left_video=left, right_video=right, front_video=front,
                left_video_mask=left_mask, right_video_mask=right_mask,
                front_video_mask=front_mask,
            )

        if self.visual_variant == "v2":
            gaze_pixels = _map_gaze(gaze_pixels, self.homography)
            out["gaze_pixels"] = gaze_pixels
        default_gaze_size = (
            self.config.front_gaze_size
            if self.visual_variant == "v2"
            else self.config.gaze_source_size
        )
        gaze_size = gaze_size or default_gaze_size
        out["gaze"] = (
            _to_centered_normalized(gaze_pixels, gaze_size)
            if self.visual_variant == "v2"
            else stored_gaze
        )
        out["gaze_mask"] &= torch.isfinite(out["gaze"]).all(-1)

        if self.config.load_future_media:
            future_times = np.linspace(
                window["future"]["start_us"],
                window["future"]["end_us"],
                self.config.future_steps,
            ).round().astype(np.int64).tolist()
            visuals = self._sampled_visuals(folder, future_times)
            left, right, front, left_mask, right_mask, front_mask, future_gaze_size = visuals
            future_gaze_pixels, future_gaze_mask = _nearest_gaze(
                folder / "gaze_raw" / "gaze_data.csv",
                future_times,
                self.config.max_frame_delta_us,
            )
            if self.visual_variant == "v2":
                future_gaze_pixels = _map_gaze(future_gaze_pixels, self.homography)
            future_gaze_size = future_gaze_size or default_gaze_size
            future_gaze = _to_centered_normalized(future_gaze_pixels, future_gaze_size)
            future_gaze_mask &= torch.isfinite(future_gaze).all(-1)
            out.update(
                future_timestamps_us=torch.tensor(future_times, dtype=torch.int64),
                future_left_video=left,
                future_right_video=right,
                future_front_video=front,
                future_left_video_mask=left_mask,
                future_right_video_mask=right_mask,
                future_front_video_mask=front_mask,
                future_gaze=future_gaze,
                future_gaze_mask=future_gaze_mask,
            )

        if self.config.variant in {"v3", "v4"}:
            out.update({key: data[key] for key in self.V3_KEYS if key in data})
        if self.config.variant in {"v4", "wz"}:
            out.update({key: data[key] for key in self.V4_KEYS if key in data})
            if "wz_feat" in out:
                wz = out["wz_feat"]
                out["wz_mask"] = torch.isfinite(wz[..., :2]).all(-1)
                if wz.shape[-1] >= 3:
                    out["wz_mask"] &= wz[..., 2] > 0.5
            if "wz_worker_feat" in out:
                workers = out["wz_worker_feat"]
                out["wz_worker_mask"] = torch.isfinite(workers[..., :2]).all(-1)
                if workers.shape[-1] >= 3:
                    out["wz_worker_mask"] &= workers[..., 2] > 0.5
        return out


def _pad_stack(values: list[torch.Tensor]) -> torch.Tensor:
    """Right-pad arbitrary tensor fields; validity masks remain False in padded cells."""
    if all(value.shape == values[0].shape for value in values):
        return torch.stack(values)
    ndim = values[0].ndim
    if any(value.ndim != ndim for value in values):
        raise ValueError("Cannot collate tensors with different ranks")
    shape = tuple(max(value.shape[d] for value in values) for d in range(ndim))
    output = values[0].new_zeros((len(values), *shape))
    for row, value in enumerate(values):
        output[(row, *(slice(0, n) for n in value.shape))] = value
    return output


def workzone_collate(batch: list[dict]) -> dict:
    """Batch fixed and variable-length streams, including agents, lanes, and WZ tokens."""
    result = {}
    for key in batch[0]:
        values = [item[key] for item in batch]
        result[key] = _pad_stack(values) if torch.is_tensor(values[0]) else values
    return result


def _worker_init(_: int) -> None:
    # Avoid multiplying OpenCV/PyTorch thread pools inside every loader worker.
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def make_dataloader(
    config: WorkZoneDataConfig,
    batch_size: int,
    shuffle: bool | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
) -> DataLoader:
    dataset = WorkZoneRouteFormerDataset(config)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=config.split == "train" if shuffle is None else shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=_worker_init if num_workers > 0 else None,
        collate_fn=workzone_collate,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the work-zone RouteFormer loader")
    parser.add_argument("--data-roots", required=True, help="Comma-separated lap1/lap2 roots")
    parser.add_argument("--multimodal-root", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--variant", choices=("v1", "v2", "v3", "v4"), default="v1")
    parser.add_argument("--visual-variant", choices=("v1", "v2"), default="v2")
    parser.add_argument("--homography")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--k6-loss-smoke", action="store_true")
    parser.add_argument("--no-media", action="store_true")
    args = parser.parse_args()
    config = WorkZoneDataConfig(
        data_roots=tuple(part.strip().strip('"') for part in args.data_roots.split(",")),
        multimodal_root=args.multimodal_root,
        split=args.split,
        variant=args.variant,
        visual_variant=args.visual_variant,
        gaze_homography=args.homography,
        load_media=not args.no_media,
    )
    dataset = WorkZoneRouteFormerDataset(config)
    if args.batch_size > 0:
        batch = next(iter(DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=workzone_collate,
        )))
        summary = {
            key: list(value.shape) if torch.is_tensor(value) else f"list[{len(value)}]"
            for key, value in batch.items()
            if key != "meta"
        }
        output = {"length": len(dataset), "batch": summary}
        if args.k6_loss_smoke:
            from routeformer.losses import RouteFormerK6TrainingLoss

            target = batch["future_xy"]
            pred_trajs = target[:, None].repeat(1, 6, 1, 1).requires_grad_()
            mode_logits = torch.zeros(len(target), 6, requires_grad=True)
            losses = RouteFormerK6TrainingLoss()(pred_trajs, mode_logits, target)
            losses["loss"].backward()
            output["k6"] = {
                "pred_trajs": list(pred_trajs.shape),
                "mode_logits": list(mode_logits.shape),
                "loss": float(losses["loss"].detach()),
                "backward": pred_trajs.grad is not None and mode_logits.grad is not None,
            }
        print(json.dumps(output, indent=2))
        return

    item = dataset[args.index]
    summary = {
        key: list(value.shape) if torch.is_tensor(value) else value
        for key, value in item.items()
        if key != "meta"
    }
    print(json.dumps({"length": len(dataset), "sample": summary}, indent=2))


if __name__ == "__main__":
    _main()
