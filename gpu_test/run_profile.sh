#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Measure where the time of an evaluation goes. RUN names the output folder under the test prefix.

if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -uo pipefail

tests="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository="$(cd "$tests/.." && pwd)"
work="${WORK_DIR:-$HOME/tmp/oceanbench-profile}"
run="${RUN:?}"
models="${MODELS:-glonet glo12}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

if [ -n "${AWS_SESSION_TOKEN+x}" ] && [ -z "$AWS_SESSION_TOKEN" ]; then
    unset AWS_SESSION_TOKEN
fi

cpus="${CPUS:-8}"
export DASK_NUM_WORKERS=$((2 * cpus)) DASK_SCHEDULER=threads PROFILE_CPUS="$cpus"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0 OCEANBENCH_START_DATES="${START_DATES:-2024-01-03}"

mkdir -p "$work/tmp"
export TMPDIR="$work/tmp"
log "installing"
POETRY_VIRTUALENVS_CREATE=false POETRY_CACHE_DIR="$work/poetry-cache" \
    timeout 1h poetry install --no-interaction --directory "$repository" >"$work/install.log" 2>&1 ||
    { tail -20 "$work/install.log"; exit 1; }
log "installed, $(nproc) processors seen, limit $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"
df -h "$work" | tail -1

cd "$work"
export PYTHONPATH="$repository"
glo12="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/additionnal-data/GLO12/glo12_rg_1d-m_fcst_R20240104.zarr"
python "$tests/read_speed.py" "$glo12" "$work/read_speed.json" && python "$tests/upload.py" "$run" "$work/read_speed.json"

evaluate() {
    local model="$1" mode="$2" folder="$work/$1-$2"
    mkdir -p "$folder"
    cd "$folder"
    log "$model $mode starts"
    python "$tests/profile_evaluation.py" "$repository/challenger_datasets/$model.py" "$folder/$model-$mode-profile.json"
    log "$model $mode ends with status $?"
    for file in "$folder"/*.scores.json; do
        [ -f "$file" ] && mv "$file" "$folder/$model-$mode-scores.json"
    done
    python "$tests/upload.py" "$run" "$folder/$model-$mode"-*.json
    cd "$work"
}

for model in $models; do
    evaluate "$model" default
    export OCEANBENCH_STAGE=all OCEANBENCH_STAGE_DIR="$work/stage-$model"
    evaluate "$model" staged
    unset OCEANBENCH_STAGE OCEANBENCH_STAGE_DIR
    du -sh "$work/stage-$model"
done
log "finished"
