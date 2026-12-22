#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Whole evaluations on the GPU, compared with the normal scores where they are there.

results="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
export OCEANBENCH_GPU=1

run() { # run NAME MODEL EXPECTED_SCORES OPTIONS...
    local name="$1" model="$2" expected="$3"
    shift 3
    echo "== $name, $(date -u +%H:%M:%S)"
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
    mkdir -p "$WORK/$name" && cd "$WORK/$name" || return 1
    python "$TESTS/measured_evaluation.py" "$REPOSITORY/challenger_datasets/$model.py" "$@" 2>&1 | grep -v INFO | tail -60
    mv ./*.scores.json "$name.json" || return 1
    [ "$expected" = none ] || python "$TESTS/compare.py" "$results/$expected" "$name.json" | awk 'NR == 1 || $NF + 0 > 1e-7'
    python "$TESTS/upload.py" "$RUN/$commit" "$name.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
cd "$REPOSITORY" && python -m pytest -q -p no:cacheprovider tests/test_gpu_decoding.py tests/test_gpu_evaluation.py \
    tests/test_seawater_density.py --tb=short --show-capture=no 2>&1 | tail -60

export OCEANBENCH_START_DATES=2024-01-03
run glonet-1 glonet profile-1/glonet-default-scores.json
run glo12-1 glo12 profile-1/glo12-default-scores.json _STARTS_AT_ONCE=1
run glo12-1-8-processes glo12 profile-1/glo12-default-scores.json _STARTS_AT_ONCE=1 _TOOLBOX_PROCESSES=8
export OCEANBENCH_START_DATES=2024-01-03,2024-04-03,2024-07-03,2024-10-02
run glo12-4 glo12 normal-1/glo12-4-starts.json _STARTS_AT_ONCE=1 _TOOLBOX_PROCESSES=8
export OCEANBENCH_START_DATES=2024-01-03
OCEANBENCH_MIXED_LAYER_DEPTH_REUSE=0 run glo12-1-plain-order glo12 profile-1/glo12-default-scores.json plain-order
run glo12-1-plain-reading glo12 profile-1/glo12-default-scores.json plain-reading _DASK_THREADS=8
echo "== end, $(date -u +%H:%M:%S)"
