"""Portable launcher. Default data paths resolve relative to this folder."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OURS = ROOT / 'code' / 'ours'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'evaluate', 'verify-data'])
    p.add_argument('--data-root', type=Path, default=ROOT / 'data')
    p.add_argument('--dry-run', action='store_true')
    args, extra = p.parse_known_args()
    roots = ','.join(str(args.data_root.resolve() / 'multimodal' / n) for n in
                     ['processed_final_lap1', 'processed_final_lap2'])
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
