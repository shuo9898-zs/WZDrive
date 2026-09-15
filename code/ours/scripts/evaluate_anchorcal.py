"""Evaluate an AnchorCal checkpoint without any later-stage postprocessing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import Subset
from wztarf.data.dataset import WorkZoneDataset
from wztarf.models import WZTARF, WZTARFConfig
from wztarf.pipeline.common import (
    extract_model_state, evaluate_model, make_loader, parse_roots,
    resolve_device, torch_load, write_json,
)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-roots', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    p.add_argument('--device', default=None)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--limit', type=int, default=None, help='Smoke-test subset, not a benchmark result.')
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    payload = torch_load(a.checkpoint)
    cfg = dict(payload['config']['model'])
    cfg.update(use_direct_decoder=True, use_dense_progress_repair=True,
               use_direct_anchor_calibration=True, use_direct_longitudinal_repair=False)
    if cfg.get('num_modes', 6) != 6:
        raise ValueError('This release requires six candidates.')
    model = WZTARF(WZTARFConfig(**cfg))
    model.load_state_dict(extract_model_state(payload), strict=True)
    device = resolve_device(a.device)
    model.to(device).eval()
    ds = WorkZoneDataset(roots=parse_roots(a.data_roots), split=a.split, validate=False)
    if a.limit is not None:
        if a.limit < 1:
            raise ValueError('--limit must be positive')
        ds = Subset(ds, range(min(a.limit, len(ds))))
    loader = make_loader(ds, batch_size=a.batch_size, shuffle=False, seed=2023,
                         num_workers=a.num_workers, pin_memory=device.type == 'cuda', fixed_collate=True)
    result = {'stage': 'AnchorCal', 'split': a.split, 'samples': len(ds),
              'subset_only': a.limit is not None, 'metrics': evaluate_model(model, loader, device)}
    print(json.dumps(result, indent=2))
    if a.output:
        write_json(a.output, result)

if __name__ == '__main__':
    main()
