from __future__ import annotations

import argparse, csv, json, math, random, sys, time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch_geometric.data import Batch, HeteroData
from torch_geometric.loader import DataLoader
from torch.utils.data import Dataset

from predictors import QCNet
from transforms import TargetBuilder

VEHICLE = 0
UNSCORED = 1
FOCAL = 3
PT_UNKNOWN = 14
PT_CENTER = 16
SIDE_LEFT, SIDE_RIGHT, SIDE_CENTER = 0, 1, 2
# QCNet provides four map-polygon categorical embeddings.
# This vehicle-only WorkZone adapter assigns each semantic object
# a distinct ID without changing the official QCNet architecture.
POLY_LANE = 0
POLY_WZ_BOUNDARY = 1
POLY_WARNING_SIGN = 2
POLY_WORKER = 3
NOT_INTERSECTION = 1

QC_PRED = 1
QC_SUCC = 2
QC_LEFT = 3
QC_RIGHT = 4

# Verified in build_richmap_datasets.py:
# lane_edge_index stores current_lane -> related_lane.
# Raw IDs: 0=successor, 1=predecessor, 2=left, 3=right.
SOURCE_RELATION_TO_QCNET = {
    0: QC_SUCC,
    1: QC_PRED,
    2: QC_LEFT,
    3: QC_RIGHT,
}

LANE_SEGMENT_MAX_POINTS = 24
LANE_SEGMENT_MAX_METERS = 20.0


def load_pt(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def roots_from(text: str) -> list[Path]:
    roots = [Path(x.strip().strip('"')) for x in text.split(",") if x.strip()]
    if not roots:
        raise ValueError("No --data-roots")
    return roots


def split_dir(root: Path, split: str, fps: int) -> Path:
    for p in (root / f"{fps}hz" / split, root / split):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"{split} not found under {root}")


def collect(roots: list[Path], split: str, fps: int) -> list[Path]:
    out = []
    for root in roots:
        out += sorted(split_dir(root, split, fps).glob("*.pt"))
    if not out:
        raise RuntimeError(f"No {split} .pt files")
    return out


def kinematics(xy: torch.Tensor, valid: torch.Tensor, fps: int):
    v = torch.zeros_like(xy)
    for t in range(1, len(xy)):
        if bool(valid[t]) and bool(valid[t - 1]):
            v[t] = (xy[t] - xy[t - 1]) * fps
        elif t > 1:
            v[t] = v[t - 1]
    if len(xy) > 1:
        v[0] = v[1]
    h = torch.atan2(v[:, 1], v[:, 0])
    moving = torch.linalg.vector_norm(v, dim=-1) > 1e-4
    last = torch.tensor(0.0)
    for t in range(len(h)):
        if bool(moving[t]):
            last = h[t]
        else:
            h[t] = last
    return v, h


def append_poly(
    store: dict[str, list],
    xy: torch.Tensor,
    ptype: int,
    side: int,
    poly_type: int,
):
    xy = xy.float()
    xy = xy[torch.isfinite(xy).all(-1)]
    if len(xy) < 2:
        return None
    keep = torch.cat([torch.ones(1, dtype=torch.bool),
                      torch.linalg.vector_norm(xy[1:] - xy[:-1], dim=-1) > 1e-4])
    xy = xy[keep]
    if len(xy) < 2:
        return None
    vec = xy[1:] - xy[:-1]
    ori = torch.atan2(vec[:, 1], vec[:, 0])
    idx = len(store["poly_pos"])
    store["poly_pos"].append(xy[0])
    store["poly_ori"].append(ori[0])
    store["poly_type"].append(int(poly_type))
    store["poly_int"].append(NOT_INTERSECTION)
    store["pt_pos"].append(xy[:-1])
    store["pt_ori"].append(ori)
    store["pt_mag"].append(torch.linalg.vector_norm(vec, dim=-1))
    store["pt_type"].append(torch.full((len(vec),), ptype, dtype=torch.uint8))
    store["pt_side"].append(torch.full((len(vec),), side, dtype=torch.uint8))
    return idx


def append_lane(store: dict[str, list], feat: torch.Tensor):
    center = feat[:, :2].float()
    finite = torch.isfinite(center).all(-1)
    center, feat = center[finite], feat[finite]
    if len(center) < 2:
        return None
    keep = torch.cat([torch.ones(1, dtype=torch.bool),
                      torch.linalg.vector_norm(center[1:] - center[:-1], dim=-1) > 1e-4])
    center, feat = center[keep], feat[keep]
    if len(center) < 2:
        return None

    pieces = []
    if feat.shape[-1] >= 8:
        pieces += [(center + feat[:, 4:6], PT_UNKNOWN, SIDE_LEFT),
                   (center + feat[:, 6:8], PT_UNKNOWN, SIDE_RIGHT)]
    pieces += [(center, PT_CENTER, SIDE_CENTER)]

    idx = len(store["poly_pos"])
    cvec = center[1:] - center[:-1]
    cori = torch.atan2(cvec[:, 1], cvec[:, 0])
    store["poly_pos"].append(center[0])
    store["poly_ori"].append(cori[0])
    store["poly_type"].append(POLY_LANE)
    store["poly_int"].append(NOT_INTERSECTION)

    pos, ori, mag, typ, side = [], [], [], [], []
    for xy, pt, sd in pieces:
        vec = xy[1:] - xy[:-1]
        pos.append(xy[:-1])
        ori.append(torch.atan2(vec[:, 1], vec[:, 0]))
        mag.append(torch.linalg.vector_norm(vec, dim=-1))
        typ.append(torch.full((len(vec),), pt, dtype=torch.uint8))
        side.append(torch.full((len(vec),), sd, dtype=torch.uint8))
    store["pt_pos"].append(torch.cat(pos))
    store["pt_ori"].append(torch.cat(ori))
    store["pt_mag"].append(torch.cat(mag))
    store["pt_type"].append(torch.cat(typ))
    store["pt_side"].append(torch.cat(side))
    return idx



def lane_chunks(
    center: torch.Tensor,
) -> list[tuple[int, int]]:
    """Create overlapping lane segments limited by points and length."""
    chunks = []
    start = 0
    n = int(center.shape[0])

    while start < n - 1:
        end = start + 1
        length = 0.0

        while (
            end < n
            and end - start < LANE_SEGMENT_MAX_POINTS
        ):
            step = float(
                torch.linalg.vector_norm(
                    center[end] - center[end - 1]
                )
            )

            if (
                end > start + 1
                and length + step > LANE_SEGMENT_MAX_METERS
            ):
                break

            length += step
            end += 1

        end = min(n, max(end, start + 2))
        chunks.append((start, end))

        if end >= n:
            break

        # Adjacent segments share their boundary point.
        start = end - 1

    return chunks


def append_lane_segments(
    store: dict[str, list],
    feat: torch.Tensor,
) -> list[int]:
    """Split one long WorkZone lane into local QCNet polygons."""
    center = feat[:, :2].float()

    finite = torch.isfinite(center).all(-1)
    feat = feat[finite]
    center = feat[:, :2]

    if len(center) < 2:
        return []

    keep = torch.cat([
        torch.ones(1, dtype=torch.bool),
        torch.linalg.vector_norm(
            center[1:] - center[:-1],
            dim=-1,
        ) > 1e-4,
    ])

    feat = feat[keep]
    center = feat[:, :2]

    if len(center) < 2:
        return []

    segment_ids = []

    for start, end in lane_chunks(center):
        segment_id = append_lane(
            store,
            feat[start:end],
        )

        if segment_id is not None:
            segment_ids.append(segment_id)

    return segment_ids


def add_lane_edge(
    edges: set[tuple[int, int, int]],
    src: int,
    dst: int,
    relation: int,
) -> None:
    if src != dst:
        edges.add((
            int(src),
            int(dst),
            int(relation),
        ))


def connect_nearest_segments(
    edges: set[tuple[int, int, int]],
    neighbor_segments: list[int],
    current_segments: list[int],
    polygon_positions: list[torch.Tensor],
    relation: int,
) -> None:
    """Connect spatially corresponding left/right lane segments."""
    if not neighbor_segments or not current_segments:
        return

    def nearest(
        query: int,
        candidates: list[int],
    ) -> int:
        query_position = polygon_positions[query]

        return min(
            candidates,
            key=lambda candidate: float(
                torch.linalg.vector_norm(
                    polygon_positions[candidate]
                    - query_position
                )
            ),
        )

    # Ensure every current segment receives a neighboring edge.
    for current in current_segments:
        neighbor = nearest(
            current,
            neighbor_segments,
        )
        add_lane_edge(
            edges,
            neighbor,
            current,
            relation,
        )

    # Ensure long neighboring lanes are not represented by only one edge.
    for neighbor in neighbor_segments:
        current = nearest(
            neighbor,
            current_segments,
        )
        add_lane_edge(
            edges,
            neighbor,
            current,
            relation,
        )


def build_map(sample: dict, include_wz: bool, include_workers: bool) -> dict:
    s = {k: [] for k in ("poly_pos", "poly_ori", "poly_type", "poly_int",
                         "pt_pos", "pt_ori", "pt_mag", "pt_type", "pt_side")}
    remap: dict[int, list[int]] = {}
    edge_set: set[tuple[int, int, int]] = set()

    feat = sample["lane_feat"].float()
    pmask = sample["lane_point_mask"].bool()
    lmask = sample["lane_mask"].bool()

    for old in range(len(feat)):
        if (
            bool(lmask[old])
            and int(pmask[old].sum()) >= 2
        ):
            segment_ids = append_lane_segments(
                s,
                feat[old, pmask[old]],
            )

            if segment_ids:
                remap[old] = segment_ids

                # Internal topology between consecutive subdivisions.
                #
                # previous -> current is PRED
                # current -> previous is SUCC
                for previous, current in zip(
                    segment_ids[:-1],
                    segment_ids[1:],
                ):
                    add_lane_edge(
                        edge_set,
                        previous,
                        current,
                        QC_PRED,
                    )
                    add_lane_edge(
                        edge_set,
                        current,
                        previous,
                        QC_SUCC,
                    )

    ei, et, em = sample.get("lane_edge_index"), sample.get("lane_edge_type"), sample.get("lane_edge_mask")
    if torch.is_tensor(ei) and torch.is_tensor(et):
        valid = em.bool() if torch.is_tensor(em) else torch.ones(ei.shape[1], dtype=torch.bool)
        for j in range(ei.shape[1]):
            if not bool(valid[j]):
                continue
            current_lane = int(ei[0, j])
            related_lane = int(ei[1, j])
            raw_relation = int(et[j])

            if raw_relation not in SOURCE_RELATION_TO_QCNET:
                raise ValueError(
                    "Unmapped WorkZone "
                    f"lane_edge_type={raw_relation}"
                )

            if (
                current_lane not in remap
                or related_lane not in remap
            ):
                continue

            current_segments = remap[current_lane]
            neighbor_segments = remap[related_lane]

            relation = SOURCE_RELATION_TO_QCNET[
                raw_relation
            ]

            # WorkZone stores:
            #     current lane -> related lane
            #
            # Official QCNet stores:
            #     related lane -> current lane

            if relation == QC_PRED:
                # Predecessor end -> current beginning.
                add_lane_edge(
                    edge_set,
                    neighbor_segments[-1],
                    current_segments[0],
                    QC_PRED,
                )

            elif relation == QC_SUCC:
                # Successor beginning -> current end.
                add_lane_edge(
                    edge_set,
                    neighbor_segments[0],
                    current_segments[-1],
                    QC_SUCC,
                )

            else:
                # LEFT and RIGHT segments are matched spatially.
                connect_nearest_segments(
                    edge_set,
                    neighbor_segments,
                    current_segments,
                    s["poly_pos"],
                    relation,
                )

    if include_wz and torch.is_tensor(sample.get("wz_feat")):
        wz = sample["wz_feat"].float()
        valid = wz[:, 2] > .5
        corners = wz[:4, :2][valid[:4]]
        if len(corners) >= 3:
            ctr = corners.mean(0)
            order = torch.argsort(torch.atan2(corners[:, 1]-ctr[1], corners[:, 0]-ctr[0]))
            corners = corners[order]
            append_poly(
                s,
                torch.cat([corners, corners[:1]]),
                PT_UNKNOWN,
                SIDE_CENTER,
                POLY_WZ_BOUNDARY,
            )
        if bool(valid[4]):
            p = wz[4, :2]
            append_poly(
                s,
                torch.stack([
                    p,
                    p + p.new_tensor([.2, 0.]),
                ]),
                PT_UNKNOWN,
                SIDE_CENTER,
                POLY_WARNING_SIGN,
            )

    if include_workers and torch.is_tensor(sample.get("wz_worker_feat")):
        for w in sample["wz_worker_feat"].float():
            if len(w) >= 3 and float(w[2]) > .5:
                p = w[:2]
                append_poly(
                    s,
                    torch.stack([
                        p,
                        p + p.new_tensor([.2, 0.]),
                    ]),
                    PT_UNKNOWN,
                    SIDE_CENTER,
                    POLY_WORKER,
                )

    if not s["poly_pos"]:
        append_poly(
            s,
            torch.tensor([[0., 0.], [.2, 0.]]),
            PT_UNKNOWN,
            SIDE_CENTER,
            POLY_LANE,
        )

    npts = torch.tensor([len(x) for x in s["pt_pos"]], dtype=torch.long)
    pt2pl = torch.stack([torch.arange(int(npts.sum())),
                         torch.arange(len(npts)).repeat_interleave(npts)])
    ordered_edges = sorted(edge_set)

    if ordered_edges:
        pl2pl = torch.tensor(
            [
                [edge[0] for edge in ordered_edges],
                [edge[1] for edge in ordered_edges],
            ],
            dtype=torch.long,
        )

        plrel = torch.tensor(
            [edge[2] for edge in ordered_edges],
            dtype=torch.uint8,
        )
    else:
        pl2pl = torch.empty(
            (2, 0),
            dtype=torch.long,
        )
        plrel = torch.empty(
            (0,),
            dtype=torch.uint8,
        )

    return {
        "map_polygon": {
            "num_nodes": len(s["poly_pos"]),
            "position": torch.stack(s["poly_pos"]).float(),
            "orientation": torch.stack(s["poly_ori"]).float(),
            "type": torch.tensor(s["poly_type"], dtype=torch.uint8),
            "is_intersection": torch.tensor(s["poly_int"], dtype=torch.uint8),
        },
        "map_point": {
            "num_nodes": int(npts.sum()),
            "position": torch.cat(s["pt_pos"]).float(),
            "orientation": torch.cat(s["pt_ori"]).float(),
            "magnitude": torch.cat(s["pt_mag"]).float(),
            "type": torch.cat(s["pt_type"]).to(torch.uint8),
            "side": torch.cat(s["pt_side"]).to(torch.uint8),
        },
        ("map_point", "to", "map_polygon"): {"edge_index": pt2pl.long()},
        ("map_polygon", "to", "map_polygon"): {"edge_index": pl2pl, "type": plrel},
    }



def use_recorded_motion(
    velocity: torch.Tensor,
    heading: torch.Tensor,
    recorded_velocity: torch.Tensor,
    recorded_heading: torch.Tensor,
    valid: torch.Tensor,
    trust_heading: bool = True,
    heading_tolerance_rad: float = 0.75,
):
    """
    Use recorded velocity whenever finite.

    Ego heading is trusted because the dataset-wide diagnostic confirmed
    that ego yaw is expressed in the same local frame as ego positions.

    Surrounding-agent heading is accepted only when it is consistent with
    the recorded velocity direction. Otherwise, the finite-difference
    heading already stored in `heading` remains as the fallback.
    """
    velocity = velocity.clone()
    heading = heading.clone()

    velocity_ok = (
        valid
        & torch.isfinite(recorded_velocity).all(dim=-1)
    )

    velocity[velocity_ok] = recorded_velocity[velocity_ok]

    heading_finite = (
        valid
        & torch.isfinite(recorded_heading)
    )

    if trust_heading:
        heading_ok = heading_finite
    else:
        recorded_speed = torch.linalg.vector_norm(
            recorded_velocity,
            dim=-1,
        )

        recorded_velocity_direction = torch.atan2(
            recorded_velocity[:, 1],
            recorded_velocity[:, 0],
        )

        heading_difference = (
            recorded_heading
            - recorded_velocity_direction
        )

        heading_error = torch.atan2(
            torch.sin(heading_difference),
            torch.cos(heading_difference),
        ).abs()

        # Normal forward motion.
        forward_consistent = (
            heading_error <= heading_tolerance_rad
        )

        # Preserve plausible reversing vehicles whose body heading is
        # approximately opposite their direction of travel.
        reverse_consistent = (
            (math.pi - heading_error).abs() <= 0.35
        )

        heading_ok = (
            heading_finite
            & velocity_ok
            & (recorded_speed > 0.5)
            & (
                forward_consistent
                | reverse_consistent
            )
        )

    heading[heading_ok] = recorded_heading[heading_ok]

    return velocity, heading


def build_agents(sample: dict, fps: int) -> dict:
    h = sample["ego_hist"].shape[0]
    f = sample["future_xy"].shape[0]
    total = h + f
    ego = sample["ego_hist"].float()
    agents = sample["agent_hist"].float()
    ah = agents[:, :, :2]
    am = sample["agent_mask"].bool()
    keep = torch.where(am.sum(0) >= 2)[0]
    n = 1 + len(keep)

    pos = torch.zeros(n, total, 2)
    vel = torch.zeros_like(pos)
    head = torch.zeros(n, total)
    valid = torch.zeros(n, total, dtype=torch.bool)
    pred = torch.zeros(n, total, dtype=torch.bool)

    pos[0, :h] = ego[:, :2]
    pos[0, h:] = sample["future_xy"].float()
    valid[0] = True
    pred[0, h:] = True

    vel[0], head[0] = kinematics(
        pos[0],
        valid[0],
        fps,
    )

    # Final dataset columns:
    # 0=x, 1=y, 2=vx, 3=vy, 4=yaw, 5=speed
    if ego.shape[-1] >= 5:
        vel[0, :h], head[0, :h] = (
            use_recorded_motion(
                vel[0, :h],
                head[0, :h],
                ego[:, 2:4],
                ego[:, 4],
                valid[0, :h],
            )
        )

    for i, old_t in enumerate(keep, 1):
        old = int(old_t)
        agent = agents[:, old]

        pos[i, :h] = ah[:, old]
        valid[i, :h] = am[:, old]

        vel[i, :h], head[i, :h] = kinematics(
            pos[i, :h],
            valid[i, :h],
            fps,
        )

        if agent.shape[-1] >= 5:
            vel[i, :h], head[i, :h] = (
                use_recorded_motion(
                    vel[i, :h],
                    head[i, :h],
                    agent[:, 2:4],
                    agent[:, 4],
                    valid[i, :h],
                    trust_heading=False,
                    heading_tolerance_rad=0.75,
                )
            )

    vv = valid.clone()
    vv[:, 1:h] = valid[:, :h-1] & valid[:, 1:h]
    vv[:, 0] = False
    vv[:, h:] = valid[:, h:]
    cat = torch.full((n,), UNSCORED, dtype=torch.uint8); cat[0] = FOCAL
    return {
        "num_nodes": n,
        "av_index": torch.tensor([0], dtype=torch.long),
        "valid_mask": vv,
        "predict_mask": pred,
        "id": ["ego"] + [f"agent_{int(x)}" for x in keep],
        "type": torch.full((n,), VEHICLE, dtype=torch.uint8),
        "category": cat,
        "position": pos,
        "heading": head,
        "velocity": vel,
    }


class WZDataset(Dataset):
    def __init__(self, paths, fps, history, future, wz, workers):
        self.paths = paths
        self.fps, self.history, self.future = fps, history, future
        self.wz, self.workers = wz, workers
        self.target = TargetBuilder(history, future)

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        s = load_pt(p)
        if s["ego_hist"].shape[0] != self.history or tuple(s["future_xy"].shape) != (self.future, 2):
            raise ValueError(f"Unexpected shape in {p}")
        root_name = p.parents[2].name
        split_name = p.parent.name
        scenario_id = (
            f"{root_name}__{split_name}__{p.stem}"
        )

        d = {"scenario_id": scenario_id, "city": "WorkZone", "agent": build_agents(s, self.fps)}
        d.update(build_map(s, self.wz, self.workers))
        return self.target(HeteroData(d))


def calc_metrics(pred, gt, prob):
    dist = torch.linalg.vector_norm(pred - gt[:, None], dim=-1)
    ade, fde = dist.mean(-1), dist[:, :, -1]
    minade, ia = ade.min(1)
    minfde, ifde = fde.min(1)
    top = prob.argmax(-1)

    fde_at_minade = fde.gather(
        1,
        ia[:, None],
    ).squeeze(1)

    ade_at_minfde = ade.gather(
        1,
        ifde[:, None],
    ).squeeze(1)

    return {
        "minADE6": minade,
        "minFDE6": minfde,
        "ADE_at_minFDE6": ade_at_minfde,
        "FDE_at_minADE6": fde_at_minade,
        "pairedFDE_at_minADE": fde_at_minade,
        "top1ADE": ade.gather(1, top[:, None]).squeeze(1),
        "top1FDE": fde.gather(1, top[:, None]).squeeze(1),
        "brier_minFDE6": minfde + (1 - prob.gather(1, ifde[:, None]).squeeze(1)).square(),
        "MR6": (minfde > 2).float(),
    }


@torch.no_grad()
def evaluate(model, loader, device, outdir, split):
    model.eval().to(device)
    accum = {}
    dump, rows = [], []
    for bi, data in enumerate(loader):
        data = data.to(device)
        if isinstance(data, Batch):
            data["agent"]["av_index"] += data["agent"]["ptr"][:-1]
        out = model(data)
        mask = data["agent"]["category"] == FOCAL
        pred = out["loc_refine_pos"][mask, :, :, :2]
        prob = F.softmax(out["pi"][mask], -1)
        gt = data["agent"]["target"][mask, :, :2]
        vals = calc_metrics(pred, gt, prob)
        for k, v in vals.items():
            accum.setdefault(k, []).append(v.cpu())
        for i, sid in enumerate(list(data["scenario_id"])):
            row = {"sample_id": str(sid)}
            row.update({k: float(v[i]) for k, v in vals.items()})
            rows.append(row)
            dump.append({"sample_id": str(sid), "predictions": pred[i].cpu(),
                         "probabilities": prob[i].cpu(), "target": gt[i].cpu()})
        if bi == 0 or (bi + 1) % 25 == 0:
            print(f"[eval {split}] {bi+1}/{len(loader)}", flush=True)

    allv = {k: torch.cat(v) for k, v in accum.items()}
    metrics = {k: float(v.mean()) for k, v in allv.items()}
    metrics["P90_minADE6"] = float(torch.quantile(allv["minADE6"], .90))
    metrics["P95_minADE6"] = float(torch.quantile(allv["minADE6"], .95))
    metrics["num_samples"] = len(allv["minADE6"])
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2))
    with (outdir / f"per_sample_{split}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    torch.save(dump, outdir / f"predictions_{split}.pt")
    return metrics


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data-roots", required=True)
    p.add_argument("--run-tag", required=True)
    p.add_argument("--output-root", type=Path, default=ROOT / "output" / "workzone_qcnet")
    p.add_argument("--fps", type=int, default=5)
    p.add_argument("--history-steps", type=int, default=10)
    p.add_argument("--future-steps", type=int, default=25)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-modes", type=int, default=6)
    p.add_argument("--num-recurrent-steps", type=int, default=5)
    p.add_argument("--num-freq-bands", type=int, default=64)
    p.add_argument("--num-map-layers", type=int, default=1)
    p.add_argument("--num-agent-layers", type=int, default=2)
    p.add_argument("--num-dec-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=16)
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--pl2pl-radius", type=float, default=150)
    p.add_argument("--time-span", type=int, default=10)
    p.add_argument("--pl2a-radius", type=float, default=50)
    p.add_argument("--a2a-radius", type=float, default=50)
    p.add_argument("--num-t2m-steps", type=int, default=10)
    p.add_argument("--pl2m-radius", type=float, default=150)
    p.add_argument("--a2m-radius", type=float, default=150)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-epochs", type=int, default=64)
    p.add_argument("--train-batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", default="32-true")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--no-wz-map", action="store_true")
    p.add_argument("--no-worker-map", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume-ckpt", type=Path, default=None)
    return p


def main():
    a = parser().parse_args()
    pl.seed_everything(a.seed, workers=True)
    if a.future_steps % a.num_recurrent_steps:
        raise ValueError("future_steps must be divisible by num_recurrent_steps")
    if a.num_t2m_steps > a.history_steps:
        raise ValueError("num_t2m_steps cannot exceed history_steps")

    roots = roots_from(a.data_roots)
    tr, va, te = [collect(roots, s, a.fps) for s in ("train", "val", "test")]

    all_sample_paths = tr + va + te
    all_sample_ids = [
        (
            f"{p.parents[2].name}__"
            f"{p.parent.name}__"
            f"{p.stem}"
        )
        for p in all_sample_paths
    ]

    if len(all_sample_ids) != len(set(all_sample_ids)):
        raise RuntimeError(
            "Duplicate scenario IDs found"
        )

    print(
        f"[scenario ids] unique={len(all_sample_ids)}"
    )
    if a.smoke:
        tr, va, te = tr[:64], va[:32], te[:32]
        a.max_epochs = 1
    print(f"[data] train={len(tr)} val={len(va)} test={len(te)}")
    print(f"[effective batch] {a.train_batch_size} x {a.grad_accum} x {a.devices} = "
          f"{a.train_batch_size*a.grad_accum*a.devices}")
    print(f"[context] wz={not a.no_wz_map} workers={not a.no_worker_map}")

    out = a.output_root / a.run_tag
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(fps=a.fps, history=a.history_steps, future=a.future_steps,
                  wz=not a.no_wz_map, workers=not a.no_worker_map)
    dtr, dva, dte = WZDataset(tr, **kwargs), WZDataset(va, **kwargs), WZDataset(te, **kwargs)
    persist = a.num_workers > 0
    common = dict(num_workers=a.num_workers, pin_memory=True, persistent_workers=persist)
    ltr = DataLoader(dtr, batch_size=a.train_batch_size, shuffle=True, **common)
    lva = DataLoader(dva, batch_size=a.eval_batch_size, shuffle=False, **common)
    lte = DataLoader(dte, batch_size=a.eval_batch_size, shuffle=False, **common)

    first = dtr[0]
    print(f"[first] agents={first['agent']['num_nodes']} "
          f"polygons={first['map_polygon']['num_nodes']} points={first['map_point']['num_nodes']}")
    print(
        "[first] polygon_type_counts="
        f"{torch.bincount(first['map_polygon']['type'].long(), minlength=4).tolist()}"
    )

    model = QCNet(
        dataset="argoverse_v2", input_dim=2, hidden_dim=a.hidden_dim, output_dim=2,
        output_head=False, num_historical_steps=a.history_steps,
        num_future_steps=a.future_steps, num_modes=a.num_modes,
        num_recurrent_steps=a.num_recurrent_steps, num_freq_bands=a.num_freq_bands,
        num_map_layers=a.num_map_layers, num_agent_layers=a.num_agent_layers,
        num_dec_layers=a.num_dec_layers, num_heads=a.num_heads, head_dim=a.head_dim,
        dropout=a.dropout, pl2pl_radius=a.pl2pl_radius, time_span=a.time_span,
        pl2a_radius=a.pl2a_radius, a2a_radius=a.a2a_radius,
        num_t2m_steps=a.num_t2m_steps, pl2m_radius=a.pl2m_radius,
        a2m_radius=a.a2m_radius, lr=a.lr, weight_decay=a.weight_decay,
        T_max=a.max_epochs, submission_dir=str(out),
        submission_file_name=f"{a.run_tag}_submission"
    )

    ckpt = ModelCheckpoint(dirpath=out/"checkpoints",
                           filename="epoch={epoch:02d}-val_minFDE={val_minFDE:.4f}",
                           monitor="val_minFDE", mode="min", save_top_k=5,
                           save_last=True, auto_insert_metric_name=False)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=a.devices, strategy="auto", max_epochs=a.max_epochs,
        callbacks=[ckpt, LearningRateMonitor(logging_interval="epoch")],
        accumulate_grad_batches=a.grad_accum, precision=a.precision,
        deterministic="warn", default_root_dir=str(out), log_every_n_steps=20
    )
    cfg = vars(a).copy()
    cfg["data_roots"] = [str(x) for x in roots]
    cfg["effective_batch_size"] = (
        a.train_batch_size
        * a.grad_accum
        * a.devices
    )

    cfg["adapter_fixes"] = {
        "lane_segment_max_points": (
            LANE_SEGMENT_MAX_POINTS
        ),
        "lane_segment_max_meters": (
            LANE_SEGMENT_MAX_METERS
        ),
        "polygon_semantic_ids": {
            "0": "lane",
            "1": "workzone_boundary",
            "2": "warning_sign",
            "3": "worker",
        },
        "source_edge_direction": (
            "current_to_neighbor"
        ),
        "source_relation_ids": {
            "0": "successor",
            "1": "predecessor",
            "2": "left_neighbor",
            "3": "right_neighbor",
        },
        "recorded_motion": (
            "ego uses validated recorded vx/vy/yaw; "
            "agents use validated recorded vx/vy, while recorded yaw "
            "is accepted only when aligned within 0.75 rad of velocity "
            "direction or consistent with reversing; finite-difference "
            "heading is used otherwise"
        ),
        "metrics": (
            "independent minADE/minFDE "
            "plus cross-mode pairings"
        ),
    }

    cfg["fairness_note"] = (
        "Official QCNet modules/loss/optimizer unchanged. "
        "WorkZone HeteroData adapter only. Long lanes are "
        "split into local polygons; WorkZone boundary, warning sign, "
        "and workers use separate polygon-type IDs; verified WorkZone "
        "relation IDs and edge direction are converted to "
        "official QCNet semantics; recorded vx/vy/yaw are "
        "used with finite-difference fallback. Official AV2 "
        "recurrent_steps=3 is incompatible with 25 future "
        "steps, so 5 is used."
    )
    (out/"config.json").write_text(json.dumps(cfg, indent=2, default=str))

    resume_path = None
    if a.resume_ckpt is not None:
        resume_ckpt = a.resume_ckpt.expanduser().resolve()
        if not resume_ckpt.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {resume_ckpt}"
            )
        resume_path = str(resume_ckpt)
        print(f"[resume] {resume_path}")

    t0 = time.time()

    trainer.fit(
        model,
        train_dataloaders=ltr,
        val_dataloaders=lva,
        ckpt_path=resume_path,
    )

    print(f"[training hours] {(time.time()-t0)/3600:.3f}")
    print("[best]", ckpt.best_model_path, ckpt.best_model_score)

    best = QCNet.load_from_checkpoint(ckpt.best_model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vm = evaluate(best, lva, device, out, "val")
    tm = evaluate(best, lte, device, out, "test")
    print("[VAL]", json.dumps(vm, indent=2))
    print("[TEST]", json.dumps(tm, indent=2))
    print("[saved]", out)


if __name__ == "__main__":
    main()
