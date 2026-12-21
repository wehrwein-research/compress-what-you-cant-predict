"""DCVC-UF R-D evaluation, pretrained or fine-tuned.

Same workspace layout, metrics and result JSON as evaluation/dcvc.py (DCVC-FM),
whose helpers are reused here, so results drop straight into plot_rd /
make_tables. PSNR is YUV-weighted (6Y+U+V)/8 via dcvc_uf/uf_yuv_psnr.patch.

Usage (see eval.sh):
  uv run python dcvc_uf/eval_uf.py --dataset rane_52wks --split test_after \
      --uf-dir $UF_DIR --uf-python $UF_PY --structure hts \
      --model-p $UF_DIR/runs/uf_hts_rane_52wks/ckpt.pth.tar --tag ft_rane_52wks \
      --q-indexes 10 25 40 55 --intra_period 32
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'evaluation'))
from common import common_args, discover_clips, resolve_output, write_results  # noqa: E402
from dcvc import _ckpt_param_bytes, compute_results, prepare_workspace  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='DCVC-UF R-D evaluation')
    common_args(parser)
    parser.add_argument('--uf-dir', required=True, help='DCVC-UF experiment dir (contains DCVC/, checkpoints/)')
    parser.add_argument('--uf-python', required=True, help='python of the per-arch UF venv')
    parser.add_argument('--structure', default='hts', choices=['htl', 'hts', 'ld'])
    parser.add_argument('--model-p', default=None, help='video checkpoint (default: released one)')
    parser.add_argument('--tag', default=None, help='method name suffix, e.g. ft_rane_52wks')
    parser.add_argument('--q-indexes', type=int, nargs='+', default=[10, 25, 40, 55])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    uf_dir = Path(args.uf_dir)
    dcvc_dir = uf_dir / 'DCVC'
    model_i = uf_dir / 'checkpoints' / 'cvpr2026_image.pth.tar'
    model_p = Path(args.model_p or uf_dir / 'checkpoints' / f'cvpr2026_video_{args.structure}.pth.tar')
    assert model_i.exists() and model_p.exists(), f'missing {model_i} or {model_p}'
    assert args.intra_period % 8 == 0 or args.structure == 'ld', 'HT models need intra_period % 8 == 0'

    clips = []
    for clip_name, clip_path in discover_clips(args):
        frame_paths = sorted(Path(clip_path).glob('*.jpeg'), key=lambda p: int(p.stem))
        if args.limit_frames:
            frame_paths = frame_paths[: args.limit_frames]
        clips.append((clip_name, frame_paths))
    width = height = 256

    dataset_name = Path(args.dataset).name
    method = f'dcvc_uf_{args.structure}' + (f'_{args.tag}' if args.tag else '') + f'_ip{args.intra_period}'
    print(f'{method}: {dataset_name} / {args.split}, {len(clips)} clips, P model {model_p}')

    # persistent work dir: UF's per-clip JSONs survive a crash and --check_existing
    # skips clips already encoded when the job is resubmitted
    limit = f'_f{args.limit_frames}' if args.limit_frames else ''
    work_dir = uf_dir / 'eval_work' / f'{dataset_name}_{args.split}_{method}{limit}'
    config_path = work_dir / 'dataset_config.json'
    if not config_path.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        prepare_workspace(clips, work_dir, dataset_name, width, height, args.intra_period)
    output_json = work_dir / 'uf_output.json'
    # UF's workers race on creating this folder (makedirs without exist_ok)
    (work_dir / 'bitstreams' / dataset_name).mkdir(parents=True, exist_ok=True)
    qs = [str(q) for q in args.q_indexes]
    cmd = [
        args.uf_python, 'test_video.py',
        '--model_structure', args.structure,
        '--model_path_i', str(model_i),
        '--model_path_p', str(model_p),
        '--rate_num', str(len(qs)),
        '--qp_i', *qs,
        '--qp_p', *qs,
        '--test_config', str(config_path),
        '--force_intra_period', str(args.intra_period),
        '--reset_interval', str(args.intra_period),
        '--worker', str(args.workers),
        '--calc_ssim', '1',
        '--check_existing', '1',
        '--stream_path', str(work_dir / 'bitstreams'),
        '--output_path', str(output_json),
    ]
    print(' '.join(cmd))
    subprocess.run(cmd, cwd=dcvc_dir, check=True)

    # UF's dump_json writes non-finite floats as bare nan / inf, which json rejects
    text = output_json.read_text()
    text = re.sub(r'(?<![\w"])(-?)inf\b', r'\1Infinity', re.sub(r'(?<![\w"])-?nan\b', 'NaN', text))
    output_json.write_text(text)
    points = compute_results(output_json, dataset_name, [c for c, _ in clips], args.q_indexes, width, height)

    for point in points:
        bpp = np.mean([c['bpp'] for c in point['clips'].values()])
        psnr = np.mean([c['psnr'] for c in point['clips'].values()])
        print(f'  q={point["config"]["qp"]}: bpp={bpp:.4f}  PSNR-YUV={psnr:.2f}')

    model_bytes = _ckpt_param_bytes(model_i) + _ckpt_param_bytes(model_p)
    print(f'Model bytes (fp16, I+P nets): {model_bytes / 1e6:.1f} MB')
    write_results(resolve_output(args, method), method, dataset_name, args.split, points, model_bytes=model_bytes)


if __name__ == '__main__':
    main()
