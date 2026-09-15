"""Local configurable paths for copied preprocessing and basic baselines."""
import os
from pathlib import Path
def release_root():
    if os.environ.get('WZDRIVE_ROOT'):
        return Path(os.environ['WZDRIVE_ROOT']).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / '.wzdrive-root').exists():
            return parent
    raise RuntimeError('Set WZDRIVE_ROOT to the WZDrive folder')
def data_path(*parts):
    return Path(os.environ.get('WZDRIVE_DATA_ROOT', release_root() / 'data')).joinpath(*parts)
def external_path(name, *parts):
    key = 'WZDRIVE_' + name.upper()
    return Path(os.environ.get(key, data_path('external', name))).joinpath(*parts)
