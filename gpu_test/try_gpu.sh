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
    local name="$1" case="$2"
    shift 2
    choose_case "$case"
    echo "== $name, $(date -u +%H:%M:%S)"
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
    mkdir -p "$WORK/$name" && cd "$WORK/$name" || return 1
    ${PROFILER:-} python "$TESTS/measured_evaluation.py" "$REPOSITORY/challenger_datasets/$MODEL.py" "$@" 2>&1 | grep -v INFO | tail -60
    [ -z "${PROFILER:-}" ] || python "$TESTS/profile_summary.py" lock.txt
    mv ./*.scores.json "$name.json" || return 1
    python "$TESTS/compare.py" "$reference/$case.json" "$name.json" 2>&1 | awk 'NR == 1 || $NF + 0 > 1e-7' | tail -40
    python "$TESTS/upload.py" "$RUN/$commit" "$name.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
cd "$REPOSITORY" && python -m pytest -q -p no:cacheprovider tests/test_gpu_decoding.py tests/test_gpu_evaluation.py \
    tests/test_gpu_reading.py tests/test_seawater_density.py --tb=short --show-capture=no 2>&1 | tail -60

run glonet-global-1 glonet-global-1
run glonet-global-1-usual-turns glonet-global-1 _THREAD_TURN_SECONDS=0.005
run glonet-global-4 glonet-global-4
run glo12-global-1 glo12-global-1
run glo12-global-1-blocking glo12-global-1 blocking=1
run glo12-global-1-short-turns glo12-global-1 _THREAD_TURN_SECONDS=0.00002
run glo12-global-1-wide glo12-global-1 _TOOLBOX_PROCESSES=8
pip install --quiet py-spy
PROFILER="py-spy record --native --threads --rate 25 --format raw --output lock.txt --"
run glo12-global-1-running-threads glo12-global-1
PROFILER="py-spy record --gil --rate 100 --format raw --output lock.txt --"
run glo12-global-1-profile glo12-global-1
echo "== end, $(date -u +%H:%M:%S)"
