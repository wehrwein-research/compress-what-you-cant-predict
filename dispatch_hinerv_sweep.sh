#!/bin/sh

# dispatch_hinerv_sweep.sh - Launch a HiNeRV channels sweep as parallel HTCondor jobs.
#
# Each job runs the full per-clip HiNeRV fit at ONE channel width (= one RD
# point), logging both the fp proxy rate and the post-hoc quantized rate
# (psnr_q/bpp_q) to wandb, and saving per-clip weights under
# $CHECKPOINT_LOCATION/<name>/clips/. Jobs are independent, so wall-clock is
# ~one run, not the sum.
#
# channels=280 doesn't fit frame_batch=32 on a 2080 Ti, so that point drops to
# frame_batch=16 with doubled steps (same total frames seen per clip).
#
#   ./dispatch_hinerv_sweep.sh                              # rane_52wks test_within, 4 points, 1g/4c/16gb
#   ./dispatch_hinerv_sweep.sh bridge_52wks test_dispersed  # another dataset/pool
#   ./dispatch_hinerv_sweep.sh rane_52wks test_within -g 1 -c 8 -m 32gb

set -e

BASE_CONFIG=training/configs/hinerv.toml
CHANNELS="64 128 192 280"
DATASET="${1:-rane_52wks}"
SPLIT="${2:-test_within}"
[ $# -ge 1 ] && shift
[ $# -ge 1 ] && shift
DISPATCH_ARGS="-g 1 -c 4 -m 16gb"
[ $# -gt 0 ] && DISPATCH_ARGS="$*"

DATA_DIR="data/timescale/${DATASET}/${SPLIT}/"
short=$(echo "$DATASET" | tr -d '_' | sed 's/wks$//')
tag=""
[ "$SPLIT" = "test_dispersed" ] && tag="disp_"
[ "$SPLIT" = "test_after" ] && tag="after_"

for c in $CHANNELS; do
  tmp=$(mktemp /tmp/hinerv_c${c}_XXXXXX.toml)
  sed "s/^channels = .*/channels = ${c}/; s|^dir = .*|dir = '${DATA_DIR}'|" "$BASE_CONFIG" > "$tmp"
  if [ "$c" -ge 280 ]; then
    sed -i "s/^frame_batch = .*/frame_batch = 16/; s/^steps = .*/steps = 20000/; s/^qat_steps = .*/qat_steps = 2000/" "$tmp"
  fi
  echo ""
  echo "=== submitting ${DATASET}/${SPLIT} channels=${c} ==="
  # dispatch.sh copies the config into run_cfgs/ before submit, so removing the
  # temp afterward is safe; printf answers its interactive y/n prompt.
  printf 'y\n' | ./dispatch.sh $DISPATCH_ARGS hinerv --config_file "$tmp" --name "${short}_hinerv_${tag}c${c}"
  rm -f "$tmp"
done

n=$(echo $CHANNELS | wc -w | tr -d ' ')
echo ""
echo "Submitted ${n} hinerv sweep jobs on ${DATASET}/${SPLIT}: channels ${CHANNELS}"
