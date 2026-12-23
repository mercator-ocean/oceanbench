#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The memory of each group of metrics, with the number of start dates, the mixed layer depth store and the threads.

source "$TESTS/cpu_steps/run.sh"

memory() { # memory CASE fresh|kept [ENVIRONMENT]...
    local case="$1" mode="$2" code
    shift 2
    code="$(code_with load+rows+processes)" || { echo "== $case NO CODE"; return 1; }
    choose_case "$case"
    cd "$WORK" || return 1
    echo "== $case $mode $*, $(date -u +%H:%M:%S)"
    env "$@" PYTHONPATH="$code:$TESTS" \
        python "$TESTS/metric_memory.py" "$code/challenger_datasets/$MODEL.py" "$mode" >memory.txt 2>&1
    grep "^ROW" memory.txt || tail -30 memory.txt
    grep "oom_kill " /sys/fs/cgroup/memory.events
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
}

memory glonet-global-1 fresh
memory glo12-global-1 fresh
memory glo12-global-1 fresh $nostore
memory glonet-global-4 fresh
memory glonet-global-4 kept
memory glo12-global-1 fresh DASK_NUM_WORKERS=8
memory glo12-global-1 fresh DASK_NUM_WORKERS=4
memory glo12-global-1 kept
memory glo12-global-4 fresh
memory glonet-global-16 fresh
echo "== end, $(date -u +%H:%M:%S)"
