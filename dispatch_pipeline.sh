#!/bin/sh

# dispatch_pipeline.sh - Train a sphere AE, then the sphere prior on top of it, as one
# HTCondor DAG. The prior starts only after the AE job exits 0, i.e. after its last
# epoch. Each node retries on failure and resumes from its latest checkpoint, since the
# run names are fixed up front. The prior config's [hp].artifact is rewritten to point
# at this AE run.
#
# Usage: ./dispatch_pipeline.sh [-g gpus] [-c cpus] [-m memory] [-d disk] [--h100] \
#            -n <name> --dataset <dataset> <ae_config.toml> <prior_config.toml>

set -e

LOG_DIR=condor_logs
RUN_CFGS_DIR=run_cfgs
RETRIES=3

USAGE="${0} [-g gpus] [-c cpus] [-m memory] [-d disk] [--h100] -n <name> --dataset <dataset> <ae_config> <prior_config>"

gpus=1
cpus=8
memory=249gb
disk=""
h100=""
name=""
dataset=""

while [ $# -gt 0 ]; do
  case "$1" in
    -g) gpus="$2"; shift 2 ;;
    -c) cpus="$2"; shift 2 ;;
    -m) memory="$2"; shift 2 ;;
    -d) disk="$2"; shift 2 ;;
    -n) name="$2"; shift 2 ;;
    --h100) h100="true"; shift ;;
    --dataset) dataset="$2"; shift 2 ;;
    -*) echo "Unknown option: $1"; echo "Usage: $USAGE"; exit 1 ;;
    *) break ;;
  esac
done

ae_config=$1
prior_config=$2
if [ -z "$name" ] || [ -z "$dataset" ] || [ ! -f "$ae_config" ] || [ ! -f "$prior_config" ]; then
  echo "Usage: $USAGE"
  exit 1
fi
if ! grep -q "^artifact *=" "$prior_config"; then
  echo "Error: $prior_config has no [hp].artifact line to point at the AE run"
  exit 1
fi

timestamp=$(date '+%Y%m%dT%H%M%S')
ae_name="${name}_ae_${timestamp}"
prior_name="${name}_prior_${timestamp}"
dag_dir="${LOG_DIR}/${name}_pipeline_${timestamp}"

mkdir -p "$RUN_CFGS_DIR" "$dag_dir" "${LOG_DIR}/${ae_name}" "${LOG_DIR}/${prior_name}"
cp "$ae_config" "${RUN_CFGS_DIR}/${ae_name}.toml"
sed "s|^artifact *=.*|artifact = '${ae_name}:latest'|" "$prior_config" > "${RUN_CFGS_DIR}/${prior_name}.toml"

# write_sub <experiment> <run_name>
write_sub() {
  cat > "${dag_dir}/$1.sub" << EOF
universe = vanilla
executable = job.sh
arguments = $1 --config_file ${RUN_CFGS_DIR}/$2.toml --name $2 --gpus ${gpus} --dataset ${dataset}

request_memory = ${memory}
request_disk = ${disk}
request_gpus = ${gpus}
request_cpus = ${cpus}
EOF
  if [ -n "$h100" ]; then
    cat >> "${dag_dir}/$1.sub" << EOF
+WantH100 = True
+WantPreempt = True
Require_GPUs = GlobalMemoryMb >= 80000
EOF
  fi
  cat >> "${dag_dir}/$1.sub" << EOF

log = ${LOG_DIR}/$2/log.txt
output = ${LOG_DIR}/$2/out.txt
error = ${LOG_DIR}/$2/err.txt
queue
EOF
}

write_sub sphere_ae "$ae_name"
write_sub sphere_prior "$prior_name"

cat > "${dag_dir}/pipeline.dag" << EOF
JOB ae ${dag_dir}/sphere_ae.sub
JOB prior ${dag_dir}/sphere_prior.sub
RETRY ae ${RETRIES}
RETRY prior ${RETRIES}
PARENT ae CHILD prior
EOF

echo ""
echo "=== HTCondor Pipeline: ${ae_name} -> ${prior_name} ==="
cat "${dag_dir}/pipeline.dag"
echo ""
cat "${dag_dir}/sphere_ae.sub"
echo ""
grep "^artifact" "${RUN_CFGS_DIR}/${prior_name}.toml"
echo ""
read -p "Submit? (y/n) " response

if [ "$response" = "y" ]; then
  condor_submit_dag -batch-name "${name}_pipeline_${timestamp}" "${dag_dir}/pipeline.dag"
  echo ""
  echo "Submitted: ${ae_name} -> ${prior_name}"
  echo "DAG: ${dag_dir}/pipeline.dag (progress in pipeline.dag.dagman.out)"
else
  echo "Cancelled. Note: configs were already copied to ${RUN_CFGS_DIR}/"
fi
