#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Entry script of the EDITO job that scores the Njord members. Inputs: START_DATES and STOP_AT.
# Never add "set -x": the environment holds credentials.
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi
set -euo pipefail

process_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_directory="$(cd "$process_directory/../.." && pwd)"
export WORK_DIRECTORY=/tmp/oceanbench-members
export OCEANBENCH_CLASS4_FAST_INTERPOLATION=true DASK_SCHEDULER=threads DASK_NUM_WORKERS=4
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=7 NUMBA_CACHE_DIR="$WORK_DIRECTORY/numba-cache"
if [ -z "${AWS_SESSION_TOKEN:-}" ]; then
    unset AWS_SESSION_TOKEN
fi
mkdir -p "$WORK_DIRECTORY"
seconds_left=$(($(date -u -d "$STOP_AT" +%s) - $(date -u +%s)))
if [ "$seconds_left" -lt 60 ]; then
    echo "the stop time is over"
    exit 0
fi
POETRY_VIRTUALENVS_CREATE=false POETRY_CACHE_DIR="$WORK_DIRECTORY/poetry-cache" \
    timeout 30m poetry install --no-interaction --directory "$repository_directory"
cd "$process_directory"
status=0
timeout --kill-after=30 "$seconds_left" python3 score_members.py || status=$?
echo "score_members.py ended with $status"
# 124 and 137: stopped at the stop time, no second try.
if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
    exit 0
fi
exit "$status"
