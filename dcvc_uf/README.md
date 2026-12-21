# DCVC-UF fine-tuning experiment

Does a strong learned video codec, specialised to one fixed camera, close the gap to
the timestamp prior? We fine-tune Microsoft's DCVC-UF ("Ultra-Fast Neural Video
Compression", CVPR 2026, [microsoft/DCVC](https://github.com/microsoft/DCVC)) from its
released checkpoints on a single dataset and compare against the pretrained model and
the DCVC-FM baseline.

Self-contained: nothing outside this folder is modified. `eval_uf.py` imports helpers
from `evaluation/dcvc.py` so results share the DCVC-FM JSON format.

| Run | Model | Fine-tune data |
|---|---|---|
| (a) | UF HT-S, released checkpoint | none |
| (b) | UF HT-S | `rane_52wks` train window |
| (c) | UF HT-S | `madriver_52wks` train window |

Each is evaluated on `test_within`, `test_after`, `test_dispersed` with
`intra_period 32` and q-indexes `10 25 40 55`, matching the FM / VVC runs.

## Layout on the cluster

```
$UF_DIR = ${UF_DIR:-path/to/DCVC-UF}
    DCVC/            microsoft/DCVC @ cbdae87 + uf_yuv_psnr.patch, CUTLASS v4.4.1
    .venv-sm75/      2080 Ti env (training)
    .venv-sm90/      H100 env (evaluation)
    checkpoints/     released cvpr2026_*.pth.tar (+ SHA256SUMS)
    data/<dataset>/  fine-tuning clips + description.json
    runs/<run>/      fine-tuning output (ckpt.pth.tar when finished)
```

## Steps

All jobs go through `submit.sh` from the repo root on the cluster (never run
python on the head node). GPU jobs default to one RTX 2080 Ti; `--h100` asks for an H100.

```bash
./dcvc_uf/submit.sh setup                    # 2080 Ti env
./dcvc_uf/submit.sh --h100 setup             # H100 env
./dcvc_uf/submit.sh -g 0 -c 16 extract rane_52wks --clips 2000
./dcvc_uf/submit.sh smoke _test_rane hts 4   # memory / speed check, random weights
./dcvc_uf/submit.sh finetune rane_52wks      # resumes automatically if preempted
./dcvc_uf/submit.sh --h100 eval rane_52wks test_after                     # (a)
./dcvc_uf/submit.sh --h100 eval rane_52wks test_after uf_hts_rane_52wks   # (b)
```

## Notes

- **Training data.** `train_wds/` holds random single frames and the `test_*` pools are
  for evaluation, so `extract_clips.py` cuts fresh 129-frame consecutive clips from the
  `[train]` videos of the split TOML, spread evenly over the year (~1 clip per 4-hour
  video, random start, so seasons and time of day are covered). The windows used by
  `test_within` are excluded. Frames are 256x256 JPEG q100, like the eval clips.
- **Schedule.** `finetune.py` wraps UF's `train_video.py`, replacing its multi-stage
  from-scratch schedule with a short cascaded fine-tune at 256x256 (33 -> 65 -> 129
  frames, lr 1e-5 -> 2e-6). The intra model stays frozen, as in UF's video training.
- **Patch to UF's `test_video.py` (`uf_yuv_psnr.patch`).**
  - *PSNR:* UF reports RGB PSNR for PNG input; switched to the YUV-weighted
    (6Y+U+V)/8 BT.709 PSNR used by the FM and VVC baselines.
  - *GOP bug:* upstream puts I-frames where `frame_idx % intra_period == 1`. With the
    8-frame chunks of the HT models this only fires once (frame 33); later chunks
    start at 2 mod 8, so no further I-frames or feature-memory resets happen and a
    1000-frame clip becomes one ~966-frame P chain that drifts to ~15 dB for any
    weights. Patched to I-frames at 0, 32, 64, ... with the last chunk of each GOP
    capped (8+8+8+7, padded), i.e. the same GOP as the FM / VVC runs.
  - *MS-SSIM:* terms clamped at 0 (non-negative MS-SSIM); otherwise anti-correlated
    low-rate reconstructions of flat night / chroma planes give NaN.
- **Model bytes.** A fine-tuned model is scene-specific, so its I+P weights count toward
  storage like the prior's.
