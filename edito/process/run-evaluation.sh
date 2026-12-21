#!/bin/bash

# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail

readonly PROCESS_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPOSITORY_DIRECTORY="$(cd "$PROCESS_DIRECTORY/../.." && pwd)"
readonly WORK_DIRECTORY="${WORK_DIR:-/tmp/oceanbench-job}"
readonly EDDY_TRACKER="git+https://github.com/Murkyy/py-eddy-tracker@3753962e9553f0fb0fd47219afadd1a019bff30a"
export OCEANBENCH_JOB_START_SECONDS="$(date +%s)"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
pip_install() { python3 -m pip install --no-cache-dir --progress-bar off "$@"; }
on_early_exit() {
    local status=$?
    if [ "$status" -ne 0 ]; then
        log "FAILED before job_runner.py with exit status $status"
        python3 -c "import boto3" 2>/dev/null || pip_install boto3 >/dev/null 2>&1 || true
        local message="failed before job_runner.py (exit $status)"
        if python3 "$PROCESS_DIRECTORY/edito_job.py" mark-failed-shard "$message"; then
            log "failure recorded in the failed marker: exit status 0, so that Kubernetes does not run the job again"
            exit 0
        fi
    fi
}
trap on_early_exit EXIT

if [ -n "${COMMIT:-}" ] && [ -z "${OCEANBENCH_COMMIT_CHECKED_OUT:-}" ]; then
    git_in_repository() { git -c "safe.directory=$REPOSITORY_DIRECTORY" -C "$REPOSITORY_DIRECTORY" "$@"; }
    entry_directory="$PROCESS_DIRECTORY"
    if [ "$(git_in_repository rev-parse HEAD)" != "$COMMIT" ]; then
        log "the branch moved since the launch: fetching $COMMIT into $WORK_DIRECTORY/code"
        code_directory="$WORK_DIRECTORY/code"
        rm -rf "$code_directory"
        mkdir -p "$code_directory"
        git -C "$code_directory" init --quiet
        git -C "$code_directory" fetch --quiet --depth 1 "$(git_in_repository remote get-url origin)" "$COMMIT"
        git -C "$code_directory" checkout --quiet --detach FETCH_HEAD
        entry_directory="$code_directory/edito/process"
    fi
    export OCEANBENCH_COMMIT_CHECKED_OUT=1
    trap - EXIT
    exec bash "$entry_directory/run-evaluation.sh" "$@"
fi

if [ -n "${AWS_SESSION_TOKEN+x}" ] && [ -z "$AWS_SESSION_TOKEN" ]; then
    unset AWS_SESSION_TOKEN
fi
cpus=$(python3 "$PROCESS_DIRECTORY/edito_job.py" cpu-limit)
export DASK_NUM_WORKERS="${DASK_NUM_WORKERS:-$((2 * cpus > 32 ? 32 : 2 * cpus))}"
export DASK_SCHEDULER="${DASK_SCHEDULER:-threads}"
library_threads=$([ "$DASK_SCHEDULER" = threads ] && echo 1 || echo "$cpus")
for name in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMBA_NUM_THREADS; do
    export "$name=${!name:-$library_threads}"
done
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$WORK_DIRECTORY/numba-cache}"

log "OceanBench EDITO process job, python $(python3 -c 'import platform; print(platform.python_version())'): installing"
mkdir -p "$WORK_DIRECTORY"
POETRY_VIRTUALENVS_CREATE=false POETRY_CACHE_DIR="$WORK_DIRECTORY/poetry-cache" \
    timeout 1h poetry install --no-interaction --directory "$REPOSITORY_DIRECTORY" ${VIEWER_PARTS:+--extras viewer}
case ",${VIEWER_PARTS:-}," in
    *,all,* | *,eddies,*)
        log "installing the eddy tracker"
        pip_install numba opencv-python-headless pint polygon3 pyyaml
        pip_install --no-deps "$EDDY_TRACKER"
        ;;
esac
python3 -m pip freeze >"$WORK_DIRECTORY/pip-freeze.txt"

cd "$PROCESS_DIRECTORY"
trap - EXIT
status=0
python3 "$PROCESS_DIRECTORY/job_runner.py" || status=$?
if [ "$status" -eq 3 ]; then
    log "failure recorded on S3: exit status 0, so that Kubernetes does not run the job again"
    exit 0
fi
exit "$status"
