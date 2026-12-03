#!/bin/bash

# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Entry script of the EDITO "generic process" job: sets the thread defaults, installs OceanBench (and
# py-eddy-tracker when asked), then hands over to job_runner.py. Inputs are environment variables,
# described in edito/process/README.md. Never add "set -x": the environment holds credentials.

if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

readonly PROCESS_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPOSITORY_DIRECTORY="$(cd "$PROCESS_DIRECTORY/../.." && pwd)"
readonly WORK_DIRECTORY="${WORK_DIR:-/tmp/oceanbench-job}"
export OCEANBENCH_JOB_START_SECONDS="$(date +%s)"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
pip_install() { python3 -m pip install --no-cache-dir --progress-bar off "$@"; }
# A shard job that fails before job_runner.py still tells the merge job (boto3 may be missing before the install).
on_early_exit() {
    local status=$?
    if [ "$status" -ne 0 ]; then
        log "FAILED before job_runner.py with exit status $status"
        python3 -c "import boto3" 2>/dev/null || pip_install boto3 >/dev/null 2>&1 || true
        python3 "$PROCESS_DIRECTORY/edito_job.py" mark-failed-shard "failed before job_runner.py (exit $status)" || true
    fi
}
trap on_early_exit EXIT

if [ -n "${AWS_SESSION_TOKEN+x}" ] && [ -z "$AWS_SESSION_TOKEN" ]; then
    unset AWS_SESSION_TOKEN
fi
cpus=$(python3 "$PROCESS_DIRECTORY/edito_job.py" cpu-limit)
export DASK_NUM_WORKERS="${DASK_NUM_WORKERS:-$((2 * cpus > 32 ? 32 : 2 * cpus))}"
export DASK_SCHEDULER="${DASK_SCHEDULER:-threads}"
# Dask threads already use every CPU: one BLAS or numba thread each avoids oversubscription.
library_threads=$([ "$DASK_SCHEDULER" = threads ] && echo 1 || echo "$cpus")
for name in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMBA_NUM_THREADS; do
    export "$name=${!name:-$library_threads}"
done
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$WORK_DIRECTORY/numba-cache}"
# Two malloc arenas: freed climatology and observation buffers return to the system (peak RSS 12.5 to 7.8 GB on the 1 degree sample).
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

log "OceanBench EDITO process job, python $(python3 -c 'import platform; print(platform.python_version())'): installing"
pip_install "$REPOSITORY_DIRECTORY[viewer]"
if [ -n "${OCEANBENCH_PY_EDDY_TRACKER_SPEC:-}" ]; then
    constraints="$(mktemp)"
    python3 -m pip freeze | grep -v " @ " >"$constraints"
    pip_install --constraint "$constraints" "$OCEANBENCH_PY_EDDY_TRACKER_SPEC"
    rm -f "$constraints"
    # opencv-python needs libGL, which a slim image may not have: the headless build has the same cv2 API.
    if ! python3 -c "import cv2" 2>/dev/null; then
        log "cv2 does not import: replacing opencv-python with opencv-python-headless"
        python3 -m pip uninstall --yes opencv-python
        pip_install --constraint <(python3 -m pip freeze | grep -v " @ ") opencv-python-headless
    fi
fi

cd "$PROCESS_DIRECTORY"
trap - EXIT
exec python3 "$PROCESS_DIRECTORY/job_runner.py"
