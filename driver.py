# External imports
import argparse
import tomllib
import importlib
import os
from pathlib import Path

EXPERIMENT_MOD = 'training.experiments'
TIMESCALE_DATA = Path(os.environ.get('TIMESCALE_DATA', 'data/timescale'))


def get_program_args():
    parser = argparse.ArgumentParser(description='Train and run experiments.')

    parser.add_argument(
        'experiment',
        type=str,
        help=f'Run <experiment> (from {EXPERIMENT_MOD}/<experiment>.py)',
    )

    parser.add_argument('--config_file', type=str, default=None, help='Specify a config file to use)')

    parser.add_argument('--name', type=str, default=None, help='Name of the run')

    parser.add_argument(
        '--offline',
        action='store_true',
        help='Use offline logging (useful for testing without cluttering wandb)',
    )
    parser.add_argument('--test', action='store_true', help='Run model on test set')
    parser.add_argument('--gpus', type=int, default=1, help='number of gpus (>1 enables ddp)')
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help=f'Dataset name under {TIMESCALE_DATA} (overrides [data]/[val_data] dir)',
    )
    parser.add_argument(
        '--bsz',
        type=int,
        default=None,
        help='Override [data]/[val_data] batch_size',
    )

    return parser.parse_args()


def apply_data_override(config, name):
    train_dir = TIMESCALE_DATA / name / 'train_wds'
    val_dir = TIMESCALE_DATA / name / 'test_dispersed'
    if not train_dir.is_dir():
        available = sorted(p.name for p in TIMESCALE_DATA.iterdir() if p.is_dir()) if TIMESCALE_DATA.is_dir() else []
        assert False, f'dataset {name!r} not found at {train_dir}\navailable datasets: {available}'
    config.setdefault('data', {})['dir'] = f'{train_dir}/'
    config.setdefault('val_data', {})['dir'] = f'{val_dir}/'


def apply_bsz_override(config, bsz):
    config.setdefault('data', {})['batch_size'] = bsz
    config.setdefault('val_data', {})['batch_size'] = bsz


def apply_gpus(config, gpus):
    config['distributed'] = {'gpus': gpus, 'enable': gpus > 1}


def load_config(path):
    with open(path, 'rb') as f:
        return tomllib.load(f)


def main():
    program_args = get_program_args()
    experiment = importlib.import_module(f'{EXPERIMENT_MOD}.{program_args.experiment}')
    config_args = load_config(program_args.config_file)
    apply_gpus(config_args, program_args.gpus)
    if program_args.dataset:
        apply_data_override(config_args, program_args.dataset)
    if program_args.bsz:
        apply_bsz_override(config_args, program_args.bsz)
    experiment.run(program_args, config_args)


if __name__ == '__main__':
    main()
