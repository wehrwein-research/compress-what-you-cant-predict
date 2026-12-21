#!/bin/sh

# dispatch_c3_sweep.sh - Launch a C3 rd_weight sweep as parallel HTCondor jobs.
#
# Each job runs the full per-clip C3 fit at ONE rd_weight (= one RD point) and
# stages c3_sweep/<dataset>_<split>_c3_rd<w>.json. The jobs are independent, so
# wall-clock is ~one run, not the sum. When they all finish, collapse them:
#
#   uv run evaluation/c3_merge.py --dataset rane_52wks --split test_within
#   uv run evaluation/plot_rd.py  --dataset rane_52wks --split test_within -o rd_plots
#
# The dataset/split come from [data].dir in the base config, NOT from --dataset
# (c3 needs a test_within/ dir; --dataset resolves to train_wds/).
#
#   ./dispatch_c3_sweep.sh                  # defaults: c3.toml, 6-point grid, H100 1g/8c
#   ./dispatch_c3_sweep.sh -g 1 -c 16       # forward resource flags to dispatch.sh

set -e

BASE_CONFIG=training/configs/c3.toml
WEIGHTS="0.0001 0.0003 0.001 0.003 0.01 0.02"
DISPATCH_ARGS="--h100 -g 1 -c 8"
[ $# -gt 0 ] && DISPATCH_ARGS="$*"

for w in $WEIGHTS; do
  tmp=$(mktemp /tmp/c3_rd${w}_XXXXXX.toml)
  sed "s/^rd_weight *=.*/rd_weight = ${w}/" "$BASE_CONFIG" > "$tmp"
  echo ""
  echo "=== submitting rd_weight=${w} ==="
  # dispatch.sh copies the config into run_cfgs/ before submit, so removing the
  # temp afterward is safe; printf answers its interactive y/n prompt.
  printf 'y\n' | ./dispatch.sh $DISPATCH_ARGS c3 --config_file "$tmp" --name "c3_rd${w}"
  rm -f "$tmp"
done

n=$(echo $WEIGHTS | wc -w | tr -d ' ')
echo ""
echo "Submitted ${n} c3 sweep jobs: ${WEIGHTS}"
echo "When all finish:"
echo "  uv run evaluation/c3_merge.py --dataset rane_52wks --split test_within"
echo "  uv run evaluation/plot_rd.py  --dataset rane_52wks --split test_within -o rd_plots"
