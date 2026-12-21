# Compress What You Can't Predict

**Compressing Long Fixed-Camera Videos with a Learned Scene Prior** — WACV 2027 (Oral)

Finn Eitreim<sup>1*</sup>, [Konnor Kooi](https://konnorkooi.com/)<sup>2</sup>, Sean Allesina-McGrory<sup>3*</sup>, [Scott Wehrwein](https://fw.cs.wwu.edu/~wehrwes/)<sup>2</sup><br>
<sup>1</sup>Eagle AI · <sup>2</sup>Western Washington University · <sup>3</sup>Boston University<br>
<sub>* Work done while at Western Washington University.</sub>

[Paper (arXiv)](https://arxiv.org/abs/2612.27955)
<!-- TODO: add the project page link once it is up on the lab website. -->

Long fixed-camera streams (webcams, security cameras) repeat the same scene for months or years.
We train a generative **scene prior**, shared by the encoder and decoder, that predicts what the
camera should see at a given timestamp from diurnal and seasonal trends. The codec then only has
to transmit what the prior could not predict. Plugged into H.266/VVC by coding the residual at
I-frames (Residual I-frames, `genresid_h266`), it gives an average **55.7% BD-rate improvement over H.266/VVC** on
video from within the training timespan.

## Overview

The model is trained in two stages:

1. **Sphere autoencoder** (`sphere_ae`): a ViT autoencoder whose bottleneck projects each frame's
   latent onto an N-sphere.
2. **Scene prior** (`sphere_prior`): a timestamp-conditioned prior over that frozen sphere. Given
   only a timestamp, it produces a latent that the decoder turns into a predicted frame.

At encode time, the prior's prediction for each I-frame's timestamp is subtracted from the real
frame. The residual is coded with a patched VVenC (`vvenc/`, `vvdec/`) that accepts externally
supplied I-frames.

| Path | Contents |
| --- | --- |
| `models/` | Sphere AE and prior (`sphere.py`, `prior.py`, `vitae.py`), plus the HiNeRV and C3 baselines |
| `training/` | Experiments (`training/experiments/*.py`) and configs (`training/configs/*.toml`) |
| `preprocessing/` | Train/test split tool, frame and clip extraction, WebDataset packing, camera alignment |
| `evaluation/` | Codec evaluations (H.264, H.266, DCVC-FM, HiNeRV), BD-rate tables and RD figures |
| `dcvc_uf/` | DCVC-UF fine-tuning and evaluation baseline (supplemental) |
| `vvenc/`, `vvdec/` | Submodules: VVenC/VVdeC forks with external I-frame injection |

## Setup

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and a CUDA GPU.

```bash
git clone --recursive https://github.com/wehrwein-research/compress-what-you-cant-predict.git
cd compress-what-you-cant-predict
uv sync
cp .env_template .env   # then edit the paths
```

`.env` sets where datasets, checkpoints and results live (`TIMESCALE_DATA`,
`CHECKPOINT_LOCATION`, `TIMESCALE_RESULTS`), plus the external tools used by the baselines.
W&B logging is optional: pass `--offline` to `driver.py` to turn it off.

The H.266 evaluations build `vvenc/libvvenc.so` and `vvdec/libvvdec.so` on first run
(`make shared` in each submodule). VMAF and the FFmpeg-based baselines need an FFmpeg built with
`--enable-libvvenc --enable-libvmaf`; set `FFMPEG` in `.env`.

## Data

The paper uses four fixed-camera webcam datasets: **Bridge**, **MadRiver** and **Rane** (52-week
training windows) and **Reef** (8 weeks). Each is split into a training window and three disjoint
evaluation pools of 50 clips × 1000 frames:

- `test_within`: clips from the training videos (in-distribution)
- `test_after`: clips immediately after the training window
- `test_dispersed`: clips spread across all remaining time

<!-- TODO: say how to obtain the raw videos and/or preprocessed data, or that they are available on request. -->

The splits used in the paper are in `preprocessing/configs/` (`bridge_52wks.toml`,
`madriver_52wks.toml`, `rane_52wks.toml`, `reef_8wks.toml`). Each one lists the exact video files
per split. Raw videos are expected under `data/webcam/<dataset>/raw/`, and outputs are written to
`data/timescale/<dataset>/`. Video filenames encode their timestamps as `YYMMDD_HHMMSS<name>.mp4`.

```bash
CFG=preprocessing/configs/rane_52wks.toml
uv run preprocessing/train_prepro.py 1 0 $CFG      # training frames, packed into train_wds/ shards
uv run preprocessing/test_prepro.py 1 0 $CFG       # test_after/ and test_dispersed/ clips
uv run preprocessing/test_within_prepro.py $CFG    # test_within/ clips
```

Training frames are named by their offset in seconds from the config's `starting_date`.

`train_prepro.py` and `test_prepro.py` take `<num_shards> <shard_index>`, so extraction can be
split across machines. To define new splits for your own videos, use the interactive split tool
(`preprocessing/data_split_tool.py`). See [`preprocessing/README.md`](preprocessing/README.md).

## Training

Every experiment runs through `driver.py`. `--dataset <name>` resolves to
`$TIMESCALE_DATA/<name>/train_wds` (training) and `test_dispersed` (validation).

```bash
# Stage 1: sphere autoencoder
uv run driver.py sphere_ae --config_file training/configs/sphere.toml \
    --dataset rane_52wks --name rane_sphere --gpus 4

# Stage 2: scene prior. Set [hp].artifact in the config to the stage-1 run, e.g. 'rane_sphere:latest'
uv run driver.py sphere_prior --config_file training/configs/sphere_prior.toml \
    --dataset rane_52wks --name rane_sphere_prior --gpus 4
```

Checkpoints are saved to `$CHECKPOINT_LOCATION/<name>/vN/` and referenced as `<name>:latest` or
`<name>:vN`. Per-dataset prior configs are in `training/configs/` (`sphere_prior_reef_8wks.toml`,
`sphere_prior_bridge.toml`, …). The full 1M-frame runs take about 500 GPU hours.

On an HTCondor cluster, `dispatch.sh` submits a single `driver.py` job, and `dispatch_pipeline.sh`
chains stage 1 and stage 2 as a DAG.

## Evaluation

`evaluation/run_eval.sh <method> [args]` builds the codecs if needed, then runs
`evaluation/<method>.py`. Each run writes one JSON file of per-clip rate and distortion (PSNR,
SSIM, MS-SSIM, VMAF) for every operating point.

```bash
# RIF (ours): prior-corrected I-frames in H.266
./evaluation/run_eval.sh genresid_h266 --dataset rane_52wks --split test_within \
    --sweep_qp 22 32 42 47 52 -a rane_sphere_prior:latest -o results/json/rane_52wks_test_within_genresid_h266.json

# H.266/VVC baseline
./evaluation/run_eval.sh baseline_h266 --dataset rane_52wks --split test_within \
    --sweep_qp 22 32 42 47 52 -o results/json/rane_52wks_test_within_baseline_h266.json
```

| Method | Script |
| --- | --- |
| **Residual I-frames (RIF)**, ours: prior-corrected I-frames | `genresid_h266` |
| Residual Frames (RF): residual of every frame | `residual_h266` |
| Prior frame as the I-frame, no correction | `genframe_h266` |
| H.266/VVC | `baseline_h266` |
| DCVC-FM | `dcvc` (needs a [DCVC](https://github.com/microsoft/DCVC) checkout at `DCVC_DIR`) |
| HiNeRV | `training/experiments/hinerv.py`, then `evaluation/hinerv_eval.py` |
| DCVC-UF (supplemental) | `dcvc_uf/` (see [`dcvc_uf/README.md`](dcvc_uf/README.md)) |

`evaluation/submit_h266.sh` and `evaluation/submit_baselines.sh` list the exact methods,
datasets and QP sweeps used in the paper, as HTCondor queue rows.

### Tables and figures

```bash
uv run evaluation/make_tables.py --json_dir results/json -o results/tables          # BD-rate tables
uv run evaluation/make_rd_figures.py --json_dir results/json -o results/rd-figures  # RD curves
uv run evaluation/plot_rd.py results/json/*.json -o results/rd_plots                # quick per-run plots
```

## Citation

```bibtex
@inproceedings{eitreim2027compress,
  title     = {Compress What You Can't Predict: Compressing Long Fixed-Camera Videos with a Learned Scene Prior},
  author    = {Eitreim, Finn and Kooi, Konnor and Allesina-McGrory, Sean and Wehrwein, Scott},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}

@misc{eitreim2026compress,
  title         = {Compress What You Can't Predict: Compressing Long Fixed-Camera Videos with a Learned Scene Prior},
  author        = {Eitreim, Finn and Kooi, Konnor and Allesina-McGrory, Sean and Wehrwein, Scott},
  year          = {2026},
  eprint        = {2612.27955},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgments

This work was supported in part by the National Science Foundation under Grant No. 2105372.

## License

The code in this repository is released under the [MIT License](LICENSE). The `vvenc` and
`vvdec` submodules are forks of Fraunhofer HHI's VVenC and VVdeC and keep their BSD-3-Clause-Clear
license.
