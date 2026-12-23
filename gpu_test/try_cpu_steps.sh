#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Without any GPU: the main branch with one change at a time, then with several. Each patch of cpu_steps is a change.

main_commit=0c4d0c582e1acc0c1b1777ff22fef140afa562a8
git -C "$REPOSITORY" fetch --quiet --depth 1 origin "$main_commit"
reference="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/reference-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
source "$TESTS/case.sh"
store=OCEANBENCH_MIXED_LAYER_DEPTH_STORE=s3://oceanbench-bucket/public/benchmark/mld-store
stage=OCEANBENCH_STAGE=all
fast=OCEANBENCH_CLASS4_FAST_INTERPOLATION=1
threads=DASK_NUM_WORKERS=32

code_with() { # code_with STEPS, separated by +: prints the folder of the code
    local folder="$WORK/steps-$1" step
    [ -d "$folder" ] || {
        git -C "$REPOSITORY" worktree add --quiet --detach "$folder" "$main_commit" || return 1
        for step in ${1//+/ }; do
            [ "$step" = main ] || git -C "$folder" apply "$TESTS/cpu_steps/$step.patch" || return 1
        done
    }
    echo "$folder"
}

run() { # run CASE STEPS [ENVIRONMENT]...
    local case="$1" steps="$2" code
    shift 2
    code="$(code_with "$steps")" || { echo "== $case $steps NO CODE"; return 1; }
    choose_case "$case"
    rm -rf "$WORK/split" && mkdir -p "$WORK/split/stage" && cd "$WORK/split" || return 1
    echo "== $case $steps $*, $(date -u +%H:%M:%S)"
    env "$@" OCEANBENCH_STAGE_DIR="$WORK/split/stage" PYTHONPATH="$code:$TESTS" \
        python "$TESTS/cpu_split.py" "$code/challenger_datasets/$MODEL.py" >output.txt 2>&1
    grep -E "^ROW| s  (rmsd|deviation)|STORE" output.txt || tail -30 output.txt
    python "$TESTS/compare.py" "$reference/$case.json" ./*.scores.json 2>&1 | awk 'NR == 1 || $NF + 0 > 0'
    grep "oom_kill " /sys/fs/cgroup/memory.events
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
}

glonet_steps() {
    run "$1" main
    run "$1" fields
    run "$1" load
    run "$1" processes
    run "$1" main $threads
    run "$1" undecoded
    run "$1" rows
    run "$1" main $fast
    run "$1" main $stage
    run "$1" main $store
    run "$1" load+fields+processes
    run "$1" load+fields+rows+processes
}

glonet_steps glonet-global-1
run glo12-global-1 main
run glo12-global-1 rows
run glo12-global-1 main $store
run glo12-global-1 load+fields+rows+processes $store
run glo12-global-1 load
run glo12-global-1 processes
run glo12-global-1 load+fields+rows+processes
run glo12-global-1 main $fast
run glo12-global-1 main $threads
run glonet-ibi-1 main
run glonet-ibi-1 slices
glonet_steps glonet-global-4
glonet_steps glonet-global-1
run glo12-global-4 load+fields+rows+processes $store
run glo12-global-4 load+fields+rows+processes
run glo12-global-1 load+fields+rows+processes $store
run glo12-global-1 main $store
run glo12-global-1 rows
run glo12-global-1 main
echo "== end, $(date -u +%H:%M:%S)"
