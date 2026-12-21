#!/usr/bin/env python3
"""
Hyperparameter sweep generator.

Takes a TOML config file with $-prefixed keys containing lists,
and generates all combinations as separate config files.

Example:
    [muon]
    $lr = [2e-2, 3e-3, 4e-4]
    momentum = 0.9

    [model]
    $hidden_dim = [64, 128]

This generates 6 configs (3 lr values × 2 hidden_dim values).

Usage:
    uv run sweep.py config.toml my_experiment
    uv run sweep.py config.toml my_experiment --dry_run  # Just print combinations
    uv run sweep.py config.toml my_experiment --dispatch -g 1 -c 4 -m 32  # Use dispatch.sh
"""

import argparse
import ast
import itertools
import re
import stat
import sys
from pathlib import Path


def parse_sweep_toml(
    filepath: Path,
) -> tuple[list[str], dict[str, list], dict[str, int]]:
    """
    Parse TOML file and extract sweep parameters.

    Returns:
        lines: Original file lines
        sweep_params: Dict mapping (section, key) tuples to list of values
        sweep_line_indices: Dict mapping (section, key) to line index
    """
    lines = filepath.read_text().splitlines()
    sweep_params = {}
    sweep_line_indices = {}
    current_section = ''

    section_pattern = re.compile(r'^\[([^\]]+)\]')
    sweep_pattern = re.compile(r'^\s*\$(\w+)\s*=\s*\[(.+)\]')

    for i, line in enumerate(lines):
        # Check for section header
        section_match = section_pattern.match(line)
        if section_match:
            current_section = section_match.group(1)
            continue

        # Check for sweep parameter
        sweep_match = sweep_pattern.match(line)
        if sweep_match:
            key = sweep_match.group(1)
            values_str = sweep_match.group(2)

            # Parse using ast.literal_eval to handle nested lists properly
            try:
                values = ast.literal_eval(f'[{values_str}]')
            except (ValueError, SyntaxError):
                # Fallback: simple comma split for basic values
                values = []
                for v in values_str.split(','):
                    v = v.strip()
                    if v.startswith('"') or v.startswith("'"):
                        values.append(v.strip('"\''))
                    elif v.lower() == 'true':
                        values.append(True)
                    elif v.lower() == 'false':
                        values.append(False)
                    else:
                        try:
                            if '.' in v or 'e' in v.lower():
                                values.append(float(v))
                            else:
                                values.append(int(v))
                        except ValueError:
                            values.append(v)

            param_key = (current_section, key)
            sweep_params[param_key] = values
            sweep_line_indices[param_key] = i

    return lines, sweep_params, sweep_line_indices


def format_toml_value(value) -> str:
    """Format a value for TOML output."""
    if isinstance(value, str):
        return f'"{value}"'
    elif isinstance(value, bool):
        return 'true' if value else 'false'
    elif isinstance(value, float):
        if abs(value) < 0.001 or abs(value) >= 10000:
            return f'{value:.2e}'
        return str(value)
    elif isinstance(value, list):
        inner = ', '.join(format_toml_value(v) for v in value)
        return f'[{inner}]'
    else:
        return str(value)


def generate_config(
    lines: list[str],
    sweep_line_indices: dict[str, int],
    combination: dict[tuple[str, str], any],
) -> str:
    """Generate a config file with specific parameter values."""
    new_lines = lines.copy()

    for (section, key), value in combination.items():
        line_idx = sweep_line_indices[(section, key)]
        formatted = format_toml_value(value)
        new_lines[line_idx] = f'{key} = {formatted}'

    return '\n'.join(new_lines)


def generate_sweep_name(combination: dict[tuple[str, str], any]) -> str:
    """Generate a descriptive name for the sweep config."""
    parts = []
    for (section, key), value in combination.items():
        if isinstance(value, float):
            if abs(value) < 0.001 or abs(value) >= 10000:
                v_str = f'{value:.0e}'.replace('+', '')
            else:
                v_str = str(value)
        elif isinstance(value, list):
            # Flatten list to dash-separated string
            v_str = '-'.join(str(v) for v in value)
        else:
            v_str = str(value)
        parts.append(f'{key}={v_str}')
    return '_'.join(parts)


def main():
    parser = argparse.ArgumentParser(description='Generate hyperparameter sweep configs')
    parser.add_argument('config', type=Path, help='Input TOML config with $-prefixed sweep params')
    parser.add_argument(
        'experiment',
        type=str,
        help='Experiment name to run (e.g., vqvae, dit_pretrain)',
    )
    parser.add_argument(
        '--out_dir',
        '-o',
        type=Path,
        default=Path('./sweeps'),
        help='Output directory for generated configs (default: ./sweeps)',
    )
    parser.add_argument(
        '--dry_run',
        '-n',
        action='store_true',
        help='Just print combinations without writing files',
    )
    parser.add_argument(
        '--prefix',
        '-p',
        type=str,
        default=None,
        help='Prefix for generated config filenames (default: config filename stem)',
    )
    parser.add_argument(
        '--dispatch',
        '-d',
        action='store_true',
        help='Use dispatch.sh instead of uv run driver.py',
    )
    parser.add_argument(
        '-g',
        type=int,
        default=1,
        help='Number of GPUs (for dispatch.sh)',
    )
    parser.add_argument(
        '-c',
        type=int,
        default=4,
        help='Number of CPUs (for dispatch.sh)',
    )
    parser.add_argument(
        '-m',
        type=int,
        default=None,
        help='Memory in GB (for dispatch.sh)',
    )
    parser.add_argument(
        '--h100',
        action='store_true',
        help='Request H100 GPU (for dispatch.sh)',
    )
    args = parser.parse_args()

    # Auto-generate prefix from config filename
    if args.prefix is None:
        args.prefix = args.config.stem

    if not args.config.exists():
        print(f'Error: Config file not found: {args.config}', file=sys.stderr)
        sys.exit(1)

    lines, sweep_params, sweep_line_indices = parse_sweep_toml(args.config)

    if not sweep_params:
        print('No sweep parameters found (no $-prefixed keys with lists)', file=sys.stderr)
        sys.exit(1)

    # Print summary
    print(f'Found {len(sweep_params)} sweep parameter(s):')
    total_combos = 1
    for (section, key), values in sweep_params.items():
        section_str = f'[{section}]' if section else '[root]'
        print(f'  {section_str} ${key}: {values} ({len(values)} values)')
        total_combos *= len(values)
    print(f'\nTotal combinations: {total_combos}')

    # Generate all combinations
    keys = list(sweep_params.keys())
    value_lists = [sweep_params[k] for k in keys]
    combinations = list(itertools.product(*value_lists))

    if args.dry_run:
        print('\nCombinations:')
        for i, combo in enumerate(combinations):
            combo_dict = dict(zip(keys, combo))
            name = generate_sweep_name(combo_dict)
            print(f'  {i + 1}. {name}')
        return

    # Create output directory
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Generate config files
    config_paths = []
    config_names = []
    print(f'\nWriting configs to {args.out_dir}/')
    for i, combo in enumerate(combinations):
        combo_dict = dict(zip(keys, combo))
        config_content = generate_config(lines, sweep_line_indices, combo_dict)
        name = generate_sweep_name(combo_dict)
        out_path = args.out_dir / f'{args.prefix}_{i:03d}_{name}.toml'
        out_path.write_text(config_content + '\n')
        config_paths.append(out_path)
        config_names.append((combo_dict, name))
        print(f'  {out_path.name}')

    # Generate run script
    script_path = args.out_dir / 'run_sweep.sh'
    script_lines = ['#!/bin/bash', '', f'# Sweep generated from {args.config}', '']

    for cfg_path, (combo, name) in zip(config_paths, config_names):
        if args.dispatch:
            mem_flag = f' -m {args.m}' if args.m else ''
            h100_flag = ' --h100' if args.h100 else ''
            cmd = f'./dispatch.sh -g {args.g} -c {args.c}{mem_flag}{h100_flag} {args.experiment} --config_file {cfg_path} --name {name}'
        else:
            cmd = f'uv run driver.py {args.experiment} --config_file {cfg_path}'
        script_lines.append(cmd)

    script_path.write_text('\n'.join(script_lines) + '\n')
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f'\nGenerated {len(combinations)} config files')
    print(f'Run script: {script_path}')


if __name__ == '__main__':
    main()
