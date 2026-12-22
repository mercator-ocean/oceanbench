#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Entry script of the EDITO "generic process" job that scores ensembles. Inputs, as environment variables:
# OUTPUT_PREFIX (required, under dev/) and OCEANBENCH_START_DATES (optional, comma separated).
# The results and the log go to OUTPUT_PREFIX. After a failure only the log is there.
# Never add "set -x": the environment holds credentials.

# EDITO starts this script with sh.
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

process_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_directory="$(cd "$process_directory/../.." && pwd)"
work_directory="${WORK_DIR:-/tmp/oceanbench-ensembles}"
results_directory="$work_directory/results"
export DASK_NUM_WORKERS="${DASK_NUM_WORKERS:-8}" DASK_SCHEDULER=threads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$work_directory/numba-cache"
if [ -z "${AWS_SESSION_TOKEN:-}" ]; then
    unset AWS_SESSION_TOKEN
fi

upload() {
    echo "peak memory in bytes: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo unknown)"
    python3 -c "import boto3" || python3 -m pip install --quiet boto3
    sleep 2
    python3 "$process_directory/upload_results.py" "$OUTPUT_PREFIX" \
        --log "$work_directory/job.log" --results-directory "$results_directory"
}

mkdir -p "$results_directory"
exec > >(tee "$work_directory/job.log") 2>&1
trap upload EXIT
python3 "$repository_directory/helper_scripts/lock_constraints.py" "$repository_directory/poetry.lock" >"$work_directory/constraints.txt"
python3 -m pip install --no-cache-dir --progress-bar off --constraint "$work_directory/constraints.txt" "$repository_directory"

cd "$repository_directory"
python3 "$process_directory/upload_results.py" --check-only "$OUTPUT_PREFIX"
time python3 helper_scripts/evaluate_ensembles.py \
    ensemble_challenger_datasets/njord.py challenger_datasets/glo12.py challenger_datasets/glonet.py \
    --last-start-date 2024-12-25 --output-directory "$results_directory"
echo "scoring finished"
