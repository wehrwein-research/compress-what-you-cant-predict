#!/bin/sh
# Submit a dcvc_uf job to HTCondor. Run from the repo root on the cluster.
#
# Usage:
#   ./dcvc_uf/submit.sh [-g gpus] [-c cpus] [-m memory] [-y] [--h100] <job> [args...]
#
# <job> is a script in dcvc_uf/: setup, extract, finetune, eval.
# GPU jobs default to a single RTX 2080 Ti; --h100 requests an H100 instead.
# -g 0 runs on a CPU node (clip extraction).
#
# Examples:
#   ./dcvc_uf/submit.sh setup
#   ./dcvc_uf/submit.sh --h100 setup
#   ./dcvc_uf/submit.sh -g 0 -c 16 extract rane_52wks
#   ./dcvc_uf/submit.sh finetune rane_52wks
#   ./dcvc_uf/submit.sh --h100 eval rane_52wks test_after uf_rane_52wks
set -e

LOG_DIR=condor_logs
gpus=1
cpus=8
memory=32gb
yes=""
h100=""

args=""
for arg in "$@"; do
  if [ "$arg" = "--h100" ]; then h100="true"; else args="$args $arg"; fi
done
set -- $args

while getopts ":g:c:m:y" o; do
  case "${o}" in
    g) gpus="$OPTARG" ;;
    c) cpus="$OPTARG" ;;
    m) memory="$OPTARG" ;;
    y) yes="true" ;;
  esac
done
shift $(expr $OPTIND - 1)

job="$1"
shift
script="dcvc_uf/${job}.sh"
[ -f "$script" ] || { echo "no such job: $script"; exit 1; }

tag=$(echo "$*" | tr -c 'A-Za-z0-9_.\n' '_' | cut -c1-60)
name="uf_${job}${h100:+_h100}_${tag}_$(date '+%Y%m%dT%H%M%S')"
mkdir -p "${LOG_DIR}/${name}"

tempf=$(mktemp)
cat > $tempf << EOF
universe = vanilla
executable = ${script}
arguments = $*
accounting_group = research_wehrwein

request_memory = ${memory}
request_gpus = ${gpus}
request_cpus = ${cpus}
EOF

if [ -n "$h100" ]; then
  cat >> $tempf << EOF
+WantH100 = True
+WantPreempt = True
Require_GPUs = GlobalMemoryMb >= 80000
EOF
elif [ "$gpus" -gt 0 ]; then
  echo 'requirements = (GPUs_DeviceName == "NVIDIA GeForce RTX 2080 Ti")' >> $tempf
fi

cat >> $tempf << EOF

log = ${LOG_DIR}/${name}/log.txt
output = ${LOG_DIR}/${name}/out.txt
error = ${LOG_DIR}/${name}/err.txt
queue
EOF

echo ""
echo "=== HTCondor Job: ${name} ==="
cat $tempf
echo ""
if [ -z "$yes" ]; then
  read -p "Submit? (y/n) " response
  [ "$response" = "y" ] || { echo "Cancelled."; rm $tempf; exit 0; }
fi
condor_submit $tempf -batch-name $name
echo "Logs: ${LOG_DIR}/${name}/"
rm $tempf
