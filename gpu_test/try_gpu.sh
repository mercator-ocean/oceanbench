#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Whole evaluations on the GPU, compared with the scores of the main branch where they are there.

reference="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/reference-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
export OCEANBENCH_GPU=1
source "$TESTS/case.sh"

run() { # run NAME CASE OPTIONS...
    local name="$1" case="$2" expected
    expected="$WORK/$case-without-gpu/scores.json"
    [ -f "$expected" ] || expected="$reference/$case.json"
    shift 2
    choose_case "$case"
    echo "== $name, $(date -u +%H:%M:%S)"
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
    mkdir -p "$WORK/$name" && cd "$WORK/$name" || return 1
    python "$TESTS/measured_evaluation.py" "$REPOSITORY/challenger_datasets/$MODEL.py" "$@" 2>&1 | grep -v INFO | tail -86
    grep oom_kill /sys/fs/cgroup/memory.events
    mv ./*.scores.json "$name.json" || return 1
    python "$TESTS/compare.py" "$expected" "$name.json" 2>&1 | awk 'NR == 1 || $NF + 0 > 1e-7' | tail -40
    python "$TESTS/upload.py" "$RUN/$commit" "$name.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
run_without_gpu() { # run_without_gpu CASE: today's evaluation, with the code of this branch
    choose_case "$1"
    echo "== $1 without the GPU, $(date -u +%H:%M:%S)"
    mkdir -p "$WORK/$1-without-gpu" && cd "$WORK/$1-without-gpu" || return 1
    OCEANBENCH_GPU=0 python "$TESTS/cpu_split.py" "$REPOSITORY/challenger_datasets/$MODEL.py" 2>&1 | grep -v INFO | tail -5
    grep oom_kill /sys/fs/cgroup/memory.events
    mv ./*.scores.json scores.json || return 1
    python "$TESTS/compare.py" "$reference/$1.json" scores.json 2>&1 | awk 'NR == 1 || $NF + 0 > 0' | tail -40
}

source "$TESTS/try_cases.sh"
source "$TESTS/try_cases_all.sh"
echo "== end, $(date -u +%H:%M:%S)"
