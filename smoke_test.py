"""Check the small data subset and one untrained WZDrive forward pass."""
from pathlib import Path
import sys
import json
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code/ours/src'))
from wztarf.data import WorkZoneDataset, collate_workzone_fixed
from wztarf.models import WZTARF, WZTARFConfig

def main():
    torch.set_num_threads(2)
    config = yaml.safe_load((ROOT / 'code/ours/configs/wz.yaml').read_text(encoding='utf-8-sig'))
    cfg = dict(config['model'])
    cfg.update(use_direct_decoder=True, use_dense_progress_repair=True,
               use_direct_anchor_calibration=True, use_direct_longitudinal_repair=False)
    model = WZTARF(WZTARFConfig(**cfg)).eval()
    roots = [ROOT / 'data/multimodal' / x for x in ['processed_final_lap1','processed_final_lap2']]
    counts = {split:len(WorkZoneDataset(roots=roots,split=split,validate=False))
              for split in ['train']}
    manifest = json.loads((ROOT / 'data/sample_manifest.json').read_text())
    assert {s['participant'] for s in manifest['samples']} == {'P10'}
    assert len(list((ROOT / 'data').rglob('*.pt'))) == 18
    ds = WorkZoneDataset(roots=roots,split='train',validate=False)
    with torch.no_grad():
        pred = model(collate_workzone_fixed([ds[0]]))['pred_xy']
    assert tuple(pred.shape) == (1,6,25,2)
    assert torch.isfinite(pred).all()
    print(json.dumps({'subset_counts':counts,'prediction_shape':list(pred.shape),
                      'weights':'random; no accuracy claim'},indent=2))

if __name__ == '__main__':
    main()
