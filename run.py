"""Portable launcher. Default data paths resolve relative to this folder."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OURS = ROOT / 'code' / 'ours'
LAP_FOLDERS = ('processed_final_lap1', 'processed_final_lap2')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'evaluate', 'verify-data'])
    p.add_argument('--data-root', type=Path, default=ROOT / 'data',
                   help='Directory containing both lap folders directly or under multimodal/.')
    p.add_argument('--dry-run', action='store_true')
    args, extra = p.parse_known_args()
    data_root = args.data_root.expanduser().resolve()
    lap_parent = data_root / 'multimodal'
    if not all((lap_parent / lap).is_dir() for lap in LAP_FOLDERS) and all(
        (data_root / lap).is_dir() for lap in LAP_FOLDERS
    ):
        lap_parent = data_root
    roots = ','.join(str(lap_parent / lap) for lap in LAP_FOLDERS)
    script = {'train': 'train_pipeline.py', 'evaluate': 'evaluate_anchorcal.py',
              'verify-data': 'verify_dataset.py'}[args.command]
    command = [sys.executable, str(OURS / 'scripts' / script), '--data-roots', roots, *extra]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(OURS / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return
    subprocess.run(command, cwd=OURS, env=env, check=True)

if __name__ == '__main__':
    main()
