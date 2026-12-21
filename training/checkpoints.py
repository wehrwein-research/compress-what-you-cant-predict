import os
import re
import shutil
from pathlib import Path

import torch


def _checkpoint_root() -> Path:
    loc = os.environ.get('CHECKPOINT_LOCATION')
    assert loc, 'CHECKPOINT_LOCATION env var not set'
    return Path(loc)


def _run_dir(run_name: str) -> Path:
    return _checkpoint_root() / run_name


def _next_version(run_dir: Path) -> int:
    if not run_dir.exists():
        return 0
    versions = [int(d.name[1:]) for d in run_dir.iterdir() if d.is_dir() and re.match(r'^v\d+$', d.name)]
    return max(versions) + 1 if versions else 0


def _latest_version(run_dir: Path) -> int:
    versions = [int(d.name[1:]) for d in run_dir.iterdir() if d.is_dir() and re.match(r'^v\d+$', d.name)]
    assert versions, f'no checkpoints found in {run_dir}'
    return max(versions)


def save_checkpoint(run_name, config_file, *, model, epoch=0, optimizers=None, schedulers=None):
    run_dir = _run_dir(run_name)
    version = _next_version(run_dir)
    version_dir = run_dir / f'v{version}'
    version_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {'epoch': epoch}
    if isinstance(model, torch.nn.Module):
        ckpt['model'] = model.state_dict()
    elif isinstance(model, dict):
        for k, v in model.items():
            ckpt[k] = v.state_dict()
    if optimizers:
        ckpt['optimizers'] = {k: v.state_dict() for k, v in optimizers.items()}
    if schedulers:
        ckpt['schedulers'] = {k: v.state_dict() for k, v in schedulers.items()}

    torch.save(ckpt, version_dir / 'model_state_dict.pth')
    shutil.copy2(config_file, version_dir / 'model_config.toml')
    print(f'checkpoint saved: {version_dir}')


def try_resume(run_name):
    """Return loaded checkpoint dict if run_name has existing checkpoints, else None."""
    if not os.environ.get('CHECKPOINT_LOCATION'):
        return None
    run_dir = _run_dir(run_name)
    if not run_dir.exists():
        return None
    versions = [int(d.name[1:]) for d in run_dir.iterdir() if d.is_dir() and re.match(r'^v\d+$', d.name)]
    if not versions:
        return None
    version_dir = run_dir / f'v{max(versions)}'
    print(f'resuming from {version_dir}')
    return torch.load(version_dir / 'model_state_dict.pth', map_location='cpu')


def resolve_checkpoint(spec: str) -> tuple[str, str]:
    """Resolve 'run_name:latest' or 'run_name:vN' to (state_dict_path, config_path)."""
    name, _, version = spec.partition(':')
    run_dir = _run_dir(name)
    assert run_dir.exists(), f'run not found: {run_dir}'

    if version == 'latest' or version == '':
        v = _latest_version(run_dir)
    else:
        assert version.startswith('v'), f'version must be "latest" or "vN", got "{version}"'
        v = int(version[1:])

    version_dir = run_dir / f'v{v}'
    assert version_dir.exists(), f'version not found: {version_dir}'

    ckpt = str(version_dir / 'model_state_dict.pth')
    config = str(version_dir / 'model_config.toml')
    return ckpt, config
