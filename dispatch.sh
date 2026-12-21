#!/bin/sh

# dispatch.sh - Dispatch a job with the given arguments
# Copies config to run_cfgs/ for reproducibility

set -e

# Set defaults
LOG_DIR=condor_logs
RUN_CFGS_DIR=run_cfgs

USAGE="${0} [-g <gpu_count>] [-c <cpu_count>] [-m <memory>] [-d <disk>] [-n name] [-i] [--h100] <experiment> --config_file <path> [other driver args]..."

gpus=1
cpus=8
memory=249gb
h100=""

# Handle --h100 long option before getopts
for arg in "$@"; do
  if [ "$arg" = "--h100" ]; then
    h100="true"
    break
  fi
done
# Remove --h100 from arguments for getopts
args=""
for arg in "$@"; do
  if [ "$arg" != "--h100" ]; then
    args="$args $arg"
  fi
done
set -- $args

# Get program arguments
while getopts ":g:c:m:d:n:i" o; do
  case "${o}" in
    g)
      gpus="$OPTARG"
      ;;
    c)
      cpus="$OPTARG"
      ;;
    m)
      memory="$OPTARG"
      ;;
    d)
      disk="$OPTARG"
      ;;
    n)
      name="$OPTARG"
      ;;
    i)
      interactive="true"
      ;;
  esac
done
shift $(expr $OPTIND - 1)

# Parse driver args to extract experiment name and config file
experiment=""
config_file=""
other_args=""
while [ $# -gt 0 ]; do
  case "$1" in
    --config_file)
      config_file="$2"
      shift 2
      ;;
    --config_file=*)
      config_file="${1#*=}"
      shift
      ;;
    --name)
      name="$2"
      shift 2
      ;;
    --name=*)
      name="${1#*=}"
      shift
      ;;
    -*)
      # Other flags - preserve them
      if [ $# -gt 1 ] && [ "${2#-}" = "$2" ]; then
        other_args="$other_args $1 $2"
        shift 2
      else
        other_args="$other_args $1"
        shift
      fi
      ;;
    *)
      # First positional arg is experiment name
      if [ -z "$experiment" ]; then
        experiment="$1"
      else
        other_args="$other_args $1"
      fi
      shift
      ;;
  esac
done

# Handle interactive mode separately (no experiment/config required)
if [ -n "$interactive" ]; then
  timestamp=$(date '+%Y%m%dT%H%M%S')
  if [ -z "$name" ]; then
    name="interactive"
  fi
  unique_name="${name}_${timestamp}"
  resources="${gpus} GPU, ${cpus} CPU, ${memory} memory"

  tempf=$(mktemp)

  cat > $tempf << EOF
universe = vanilla
executable = /bin/sleep
arguments = infinity

request_memory = ${memory}
request_disk = ${disk}
request_gpus = ${gpus}
request_cpus = ${cpus}
EOF

  if [ -n "$h100" ]; then
    cat >> $tempf << EOF
+WantH100 = True
+WantPreempt = True
Require_GPUs = GlobalMemoryMb >= 80000
EOF
  fi

  cat >> $tempf << EOF

log = ${LOG_DIR}/${unique_name}/log.txt
output = ${LOG_DIR}/${unique_name}/out.txt
error = ${LOG_DIR}/${unique_name}/err.txt
queue
EOF

  echo ""
  echo "=== HTCondor Interactive Job ==="
  cat $tempf
  echo ""
  read -p "Submit? (y/n) " response

  if [ "$response" = "y" ]; then
    mkdir -p "${LOG_DIR}/${unique_name}"
    condor_submit $tempf -batch-name $unique_name -i
    echo ""
    echo "Submitted interactive job: $unique_name"
    echo "Logs: ${LOG_DIR}/${unique_name}/"
  else
    echo "Cancelled."
  fi

  rm $tempf
  exit 0
fi

# Validate required args
if [ -z "$experiment" ]; then
  echo "Error: experiment name required"
  echo "Usage: $USAGE"
  exit 1
fi

if [ -z "$config_file" ]; then
  echo "Error: --config_file required"
  echo "Usage: $USAGE"
  exit 1
fi

if [ ! -f "$config_file" ]; then
  echo "Error: config file not found: $config_file"
  exit 1
fi

experiment_file="training/experiments/${experiment}.py"
if [ ! -f "$experiment_file" ]; then
  echo "Error: experiment file not found: $experiment_file"
  exit 1
fi

# Generate unique run name
if [ -z "$name" ]; then
  name="$experiment"
fi
timestamp=$(date '+%Y%m%dT%H%M%S')
unique_name="${name}_${timestamp}"

# Create run_cfgs directory if needed
mkdir -p "$RUN_CFGS_DIR"

# Copy config to run_cfgs with unique name
run_config="${RUN_CFGS_DIR}/${unique_name}.toml"
cp "$config_file" "$run_config"
echo "Copied config to: $run_config"

# Build the final args for driver.py
driver_args="$experiment --config_file $run_config --name $unique_name --gpus $gpus $other_args"

# Make the HTCondor job file
tempf=$(mktemp)

cat > $tempf << EOF
universe = vanilla
executable = job.sh
arguments = ${driver_args}

request_memory = ${memory}
request_disk = ${disk}
request_gpus = ${gpus}
request_cpus = ${cpus}
EOF

# Add H100 requirements if --h100 flag was provided
if [ -n "$h100" ]; then
  cat >> $tempf << EOF
+WantH100 = True
+WantPreempt = True
Require_GPUs = GlobalMemoryMb >= 80000
EOF
fi

cat >> $tempf << EOF

log = ${LOG_DIR}/${unique_name}/log.txt
output = ${LOG_DIR}/${unique_name}/out.txt
error = ${LOG_DIR}/${unique_name}/err.txt
queue
EOF

echo ""
echo "=== HTCondor Job ==="
cat $tempf
echo ""
read -p "Submit? (y/n) " response

if [ "$response" = "y" ]; then
  mkdir -p "${LOG_DIR}/${unique_name}"
  condor_submit $tempf -batch-name $unique_name
  echo ""
  echo "Submitted: $unique_name"
  echo "Config: $run_config"
  echo "Logs: ${LOG_DIR}/${unique_name}/"
else
  echo "Cancelled. Note: config was already copied to $run_config"
fi

rm $tempf
