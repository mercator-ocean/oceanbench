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
    local case="$1" steps="$2" code name
    shift 2
    name="$case-$steps$([ $# = 0 ] || printf -- "-%s" "${@%%=*}")"
    code="$(code_with "$steps")" || { echo "== $case $steps NO CODE"; return 1; }
    choose_case "$case"
    rm -rf "$WORK/split" && mkdir -p "$WORK/split" && cd "$WORK/split" || return 1
    echo "== $case $steps ${*%%=*}, $(date -u +%H:%M:%S)"
    env "$@" PYTHONPATH="$code:$TESTS" \
        python "$TESTS/cpu_split.py" "$code/challenger_datasets/$MODEL.py" >output.txt 2>&1
    grep -E "^ROW| s  (rmsd|deviation)" output.txt || tail -30 output.txt
    python "$TESTS/compare.py" "$reference/$case.json" ./*.scores.json 2>&1 |
        awk 'NR == 1 { print } NR > 1 && $NF + 0 > largest { largest = $NF + 0; line = $0 } END { print line }'
    cp ./*.scores.json "$name.json"
    python "$TESTS/upload.py" "$RUN/$commit" "$name.json" >/dev/null
    grep "oom_kill " /sys/fs/cgroup/memory.events
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
}

groups() { # groups CASE [ENVIRONMENT]...: the whole CPU change, with the memory inside each process
    local case="$1" code
    shift
    code="$(code_with load+rows+starts+processes)" || { echo "== $case NO CODE"; return 1; }
    choose_case "$case"
    rm -rf "$WORK/split" && mkdir -p "$WORK/split" && cd "$WORK/split" || return 1
    echo "== $case $*, $(date -u +%H:%M:%S)"
    env "$@" PYTHONPATH="$code:$TESTS" \
        python "$TESTS/group_memory.py" "$code/challenger_datasets/$MODEL.py" >output.txt 2>&1
    grep "^ROW" output.txt
    grep "^ROW.*total" output.txt >/dev/null || tail -3 output.txt
    grep "oom_kill " /sys/fs/cgroup/memory.events
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
}
