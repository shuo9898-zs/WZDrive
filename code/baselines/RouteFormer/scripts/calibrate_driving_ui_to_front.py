"""Estimate a fixed Driving-UI -> camera_front homography from synchronized frames."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np


def timestamp_ms(path: Path) -> int:
    values = re.findall(r"(?<!\d)(\d{13})(?!\d)", path.stem)
    if not values:
        raise ValueError(path)
    return int(values[-1])


def nearest_pairs(ui_dir: Path, front_dir: Path, stride: int, max_delta_ms: int):
    ui = sorted((timestamp_ms(p), p) for p in ui_dir.glob("*.jpg"))
    front = sorted((timestamp_ms(p), p) for p in front_dir.glob("*.jpg"))
    ft = [item[0] for item in front]
    result = []
    for t, path in ui[::stride]:
        pos = bisect.bisect_left(ft, t)
        options = [i for i in (pos - 1, pos) if 0 <= i < len(front)]
        if not options:
            continue
        idx = min(options, key=lambda i: abs(ft[i] - t))
        if abs(ft[idx] - t) <= max_delta_ms:
            result.append((path, front[idx][1], abs(ft[idx] - t)))
    return result


def features(path: Path, detector, is_ui: bool):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    mask = np.full(image.shape, 255, dtype=np.uint8)
    if is_ui:
        # Ignore the rear-view mirror and speed/text overlays unique to Driving-UI.
        mask[:45, :] = 0
        mask[-45:, :105] = 0
    return detector.detectAndCompute(image, mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path, help="Folder containing driving_ui and camera_front")
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--max-pairs", type=int, default=80)
    parser.add_argument("--max-delta-ms", type=int, default=40)
    args = parser.parse_args()

    pairs = nearest_pairs(
        args.session / "driving_ui", args.session / "camera_front", args.stride, args.max_delta_ms
    )[: args.max_pairs]
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.025)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    src_all, dst_all, pair_ids = [], [], []
    pair_rows = []
    for pair_id, (ui, front, dt) in enumerate(pairs):
        kp1, d1 = features(ui, sift, True)
        kp2, d2 = features(front, sift, False)
        if d1 is None or d2 is None:
            continue
        good = [a for a, b in matcher.knnMatch(d1, d2, k=2) if a.distance < 0.70 * b.distance]
        if len(good) < 8:
            continue
        src = np.float32([kp1[m.queryIdx].pt for m in good])
        dst = np.float32([kp2[m.trainIdx].pt for m in good])
        # Reject obviously inconsistent pairs before the global robust fit.
        h_pair, inlier = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0)
        count = int(inlier.sum()) if inlier is not None else 0
        if h_pair is None or count < 8:
            continue
        src_all.append(src)
        dst_all.append(dst)
        pair_ids.extend([pair_id] * len(src))
        pair_rows.append([pair_id, ui.name, front.name, dt, len(good), count])

    if not src_all:
        raise RuntimeError("No usable synchronized feature matches")
    src = np.concatenate(src_all)
    dst = np.concatenate(dst_all)
    h, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=20000)
    if h is None:
        raise RuntimeError("Global homography fit failed")
    h /= h[2, 2]
    projected = cv2.perspectiveTransform(src[:, None, :], h)[:, 0, :]
    errors = np.linalg.norm(projected - dst, axis=1)
    keep = inliers.ravel().astype(bool)

    args.output.mkdir(parents=True, exist_ok=True)
    # Feature coordinates use the exported 384x216 UI image. RouteFormer gaze
    # coordinates are restored to their original 1920x1080 display pixels, so
    # compose the display->export scaling before saving the loader matrix.
    display_to_export = np.array(
        [[384.0 / 1920.0, 0.0, 0.0], [0.0, 216.0 / 1080.0, 0.0], [0.0, 0.0, 1.0]]
    )
    h_raw_gaze = h @ display_to_export
    h_raw_gaze /= h_raw_gaze[2, 2]
    np.save(args.output / "raw_gaze_1920x1080_to_camera_front.npy", h_raw_gaze)
    np.save(args.output / "exported_ui_384x216_to_camera_front.npy", h)
    report = {
        "matrix_for_routeformer": h_raw_gaze.tolist(),
        "matrix_exported_ui_to_front": h.tolist(),
        "convention": "[x_front,y_front,1]^T ~ H @ [x_raw_gaze,y_raw_gaze,1]^T",
        "driving_ui_size": [384, 216],
        "raw_gaze_source_size": [1920, 1080],
        "camera_front_size": [640, 360],
        "synchronized_pairs_used": len(pair_rows),
        "candidate_matches": int(len(src)),
        "ransac_inliers": int(keep.sum()),
        "inlier_ratio": float(keep.mean()),
        "inlier_error_px": {
            "median": float(np.median(errors[keep])),
            "p90": float(np.percentile(errors[keep], 90)),
            "mean": float(np.mean(errors[keep])),
        },
        "note": "Fixed empirical approximation; camera parallax can cause depth-dependent residual error.",
    }
    (args.output / "raw_gaze_1920x1080_to_camera_front.json").write_text(
        json.dumps(h_raw_gaze.tolist(), indent=2), encoding="utf-8"
    )
    (args.output / "calibration_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (args.output / "pair_validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "driving_ui", "camera_front", "delta_ms", "matches", "pair_inliers"])
        writer.writerows(pair_rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
