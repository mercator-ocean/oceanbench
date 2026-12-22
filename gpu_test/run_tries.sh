#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Install once, then run the script TRY for each new commit of the branch, so that a try does not need a new job.
# The job ends after IDLE_MINUTES without a new commit, or when gpu_test/STOP exists. RUN names the output folder.

if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -uo pipefail

tests="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository="$(cd "$tests/.." && pwd)"
export WORK="${WORK_DIR:-$HOME/tmp/oceanbench-gpu}" RUN="${RUN:?}"
try="${TRY:-try_cpu.sh}"
branch=julien-test-gpu

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

if [ -n "${AWS_SESSION_TOKEN+x}" ] && [ -z "$AWS_SESSION_TOKEN" ]; then
    unset AWS_SESSION_TOKEN
fi

export CPUS="${CPUS:-8}"
export DASK_NUM_WORKERS=$((2 * CPUS)) DASK_SCHEDULER=threads
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
mkdir -p "$WORK/tmp"
export TMPDIR="$WORK/tmp"

log "installing"
POETRY_VIRTUALENVS_CREATE=false POETRY_CACHE_DIR="$WORK/poetry-cache" \
    timeout 1h poetry install --no-interaction --directory "$repository" >"$WORK/install.log" 2>&1 ||
    { tail -20 "$WORK/install.log"; exit 1; }
packages="obstore==0.12.1"
if nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,utilization.gpu --format=csv; then
    packages="$packages cupy-cuda12x[ctk]==14.3.0 nvidia-nvcomp-cu12==6.1.0.15"
fi
pip install --quiet $packages >>"$WORK/install.log" 2>&1 || { tail -20 "$WORK/install.log"; exit 1; }
log "installed, $(nproc) processors seen, limit $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"
df -h "$WORK" | tail -1

# The first clone belongs to another account, so updates go to a clone of our own, which comes first in PYTHONPATH.
git clone --quiet --depth 1 --branch "$branch" https://github.com/mercator-ocean/oceanbench.git "$WORK/code" || exit 1
repository="$WORK/code"
tests="$repository/gpu_test"
export TESTS="$tests" REPOSITORY="$repository" PYTHONPATH="$repository:$tests"
cd "$repository"
last=""
idle_since=$(date +%s)
while [ ! -f "$tests/STOP" ]; do
    git fetch --quiet --depth 1 origin "$branch" && git reset --quiet --hard FETCH_HEAD
    commit="$(git rev-parse --short=8 HEAD)"
    if [ "$commit" != "$last" ] && [ ! -f "$tests/STOP" ]; then
        last="$commit"
        log "try $commit starts"
        # The Copernicus Marine toolbox may write the account name.
        bash "$tests/$try" >"$WORK/output.txt" 2>&1
        log "try $commit ends with status $?"
        sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/try-$commit.log"
        python "$tests/upload.py" "$RUN" "$WORK/try-$commit.log"
        idle_since=$(date +%s)
    fi
    if [ $(($(date +%s) - idle_since)) -gt $((60 * ${IDLE_MINUTES:-30})) ]; then
        break
    fi
    sleep 20
done
log "finished"
