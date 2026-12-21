"""Fine-tune a released DCVC-UF video model on one fixed-camera dataset.

Thin wrapper around DCVC-UF's own train_video.py: it swaps in a short
fine-tuning schedule (all at 256x256, the resolution of our eval clips) and can
force activation checkpointing so long cascaded sequences fit in 11 GB.
The intra model stays frozen, as in UF's own video training.

Run with the UF venv from the DCVC checkout dir (see finetune.sh):
    python finetune.py --dcvc_dir $UF_DIR/DCVC --model_structure hts \
        --model_path_i ckpt/cvpr2026_image.pth.tar \
        --pretrain_path ckpt/cvpr2026_video_hts.pth.tar \
        --train_dataset data/rane_52wks --save_dir runs/uf_hts_rane_52wks
"""

import argparse
import sys
import time

# epo, lr, frame_num, cascade, patch_w, patch_h  (same layout as train_video.py).
# Starts from the end of UF's stage3 learning rate and stays cascaded throughout,
# growing the sequence length the same way stage1-3 do.
SCHEDULE = (
    [[0, 1e-5, 33, True, 256, 256]] * 3
    + [[3, 1e-5, 65, True, 256, 256]] * 3
    + [[6, 5e-6, 129, True, 256, 256]] * 4
    + [[10, 2e-6, 129, True, 256, 256]] * 2
)

# one epoch at the longest sequence: measures memory / speed on a new GPU type
SMOKE = [[0, 1e-5, 129, True, 256, 256]]


def write_random_ckpts(dcvc_dir, structure, out_dir):
    import os

    import torch
    from src.models.image_model import DMCI

    if structure == 'ld':
        from src.models.video_model_ld import DMC
        p_net = DMC()
    else:
        from src.models.video_model_ht import DMC
        from src.utils.common import ModelStructure
        p_net = DMC(model_structure=ModelStructure(structure))
    os.makedirs(out_dir, exist_ok=True)
    torch.save({'state_dict': DMCI().state_dict()}, f'{out_dir}/image.pth.tar')
    torch.save({'state_dict': p_net.state_dict()}, f'{out_dir}/video.pth.tar')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dcvc_dir', type=str, required=True)
    parser.add_argument('--grad_ckpt', action='store_true',
                        help='force activation checkpointing (UF only enables it above 256px)')
    parser.add_argument('--smoke', type=str, default=None,
                        help='dir for random-init checkpoints; runs one 129-frame epoch')
    args, rest = parser.parse_known_args()

    sys.path.insert(0, args.dcvc_dir)
    import torch
    import train_video
    from src.models import video_model_ht, video_model_ld

    schedule = SCHEDULE
    if args.smoke:
        structure = rest[rest.index('--model_structure') + 1]
        write_random_ckpts(args.dcvc_dir, structure, args.smoke)
        rest += ['--model_path_i', f'{args.smoke}/image.pth.tar',
                 '--pretrain_path', f'{args.smoke}/video.pth.tar']
        schedule = SMOKE
        orig_train_one_epoch = train_video.train_one_epoch

        def timed_train_one_epoch(*a, **kw):
            t0 = time.time()
            orig_train_one_epoch(*a, **kw)
            n = len(a[3])  # dataloader batches
            dt = time.time() - t0
            print(f'smoke: {n} iters in {dt:.1f}s ({dt / n:.2f} s/iter), '
                  f'peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')

        train_video.train_one_epoch = timed_train_one_epoch

    train_video.get_training_strategy = lambda *_: schedule
    if args.grad_ckpt:
        for dmc in (video_model_ht.DMC, video_model_ld.DMC):
            set_use_ckpt = dmc.set_use_ckpt
            dmc.set_use_ckpt = lambda self, _, f=set_use_ckpt: f(self, True)

    if '-e' not in rest and '--epochs' not in rest:
        rest += ['-e', str(len(schedule))]
    train_video.main(rest)


if __name__ == '__main__':
    main()
