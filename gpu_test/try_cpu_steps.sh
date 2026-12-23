#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Without any GPU: the main branch with one change at a time, then with several. Each patch of cpu_steps is a change.
# The mixed layer depths of the references come from their store, as on EDITO, except with "nostore".

main_commit=e39148a986a108c2c0272085dbe712eae0ec01f3
git -C "$REPOSITORY" fetch --quiet --depth 1 origin "$main_commit"
reference="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/reference-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
source "$TESTS/case.sh"
export OCEANBENCH_MIXED_LAYER_DEPTH_STORE=s3://oceanbench-bucket/public/benchmark/mld-store
nostore=OCEANBENCH_MIXED_LAYER_DEPTH_STORE=
fast=OCEANBENCH_CLASS4_FAST_INTERPOLATION=1

code_with() { # code_with STEPS, separated by +: prints the folder of the code
    local folder="$WORK/steps-$commit-$1" step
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
    rm -rf "$WORK/split" && mkdir -p "$WORK/split" && cd "$WORK/split" || return 1
    echo "== $case $steps ${*%%=*}, $(date -u +%H:%M:%S)"
    env "$@" PYTHONPATH="$code:$TESTS" \
        python "$TESTS/cpu_split.py" "$code/challenger_datasets/$MODEL.py" >output.txt 2>&1
    grep -E "^ROW| s  (rmsd|deviation)" output.txt || tail -30 output.txt
    python "$TESTS/compare.py" "$reference/$case.json" ./*.scores.json 2>&1 |
        awk 'NR == 1 { print } NR > 1 && $NF + 0 > largest { largest = $NF + 0; line = $0 } END { print line }'
    grep "oom_kill " /sys/fs/cgroup/memory.events
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
}

run glonet-global-1 main
run glonet-global-1 load
run glonet-global-1 processes
run glonet-global-1 load+processes
run glonet-global-1 load+rows+processes
run glonet-global-1 rows
run glonet-global-1 fields
run glonet-global-1 main $fast
run glonet-global-1 main $nostore
run glo12-global-1 main
run glo12-global-1 load+rows+processes
run glo12-global-1 processes
run glo12-global-1 rows
run glo12-global-1 rows+levels
run glo12-global-1 load
run glo12-global-1 fields
run glo12-global-1 main $nostore
run glo12-global-1 load+rows+levels+processes
run glonet-global-4 main
run glonet-global-4 load
run glonet-global-4 processes
run glonet-global-4 load+rows+processes
run glonet-ibi-1 main
run glonet-ibi-1 slices
run glonet-global-1 load+rows+processes
run glonet-global-1 load+processes
run glonet-global-1 processes
run glonet-global-1 load
run glonet-global-1 main
run glo12-global-4 load+rows+processes
run glo12-global-1 rows
run glo12-global-1 processes
run glo12-global-1 load+rows+processes
run glo12-global-1 main
echo "== end, $(date -u +%H:%M:%S)"
