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
    ${PROFILER:-} python "$TESTS/measured_evaluation.py" "$REPOSITORY/challenger_datasets/$model.py" "$@" 2>&1 | grep -v INFO | tail -60
    [ -z "${PROFILER:-}" ] || python "$TESTS/profile_summary.py" lock.txt
    mv ./*.scores.json "$name.json" || return 1
    [ "$expected" = none ] || python "$TESTS/compare.py" "$results/$expected" "$name.json" | awk 'NR == 1 || $NF + 0 > 1e-7'
    python "$TESTS/upload.py" "$RUN/$commit" "$name.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
cd "$REPOSITORY" && python -m pytest -q -p no:cacheprovider tests/test_gpu_decoding.py tests/test_gpu_evaluation.py \
    tests/test_seawater_density.py --tb=short --show-capture=no 2>&1 | tail -60

python "$TESTS/decode_cost.py" 2>&1 | tail -40
pip install --quiet py-spy
one_start=2024-01-03
four_starts=2024-01-03,2024-04-03,2024-07-03,2024-10-02
export OCEANBENCH_START_DATES=$one_start
run glonet-1 glonet profile-1/glonet-default-scores.json
run glo12-1 glo12 profile-1/glo12-default-scores.json
run glo12-1-wide glo12 profile-1/glo12-default-scores.json _TOOLBOX_PROCESSES=8 _DASK_THREADS=64
export OCEANBENCH_START_DATES=$four_starts
run glo12-4 glo12 normal-1/glo12-4-starts.json
run glonet-4 glonet normal-1/glonet-4-starts.json
export OCEANBENCH_START_DATES=$one_start
PROFILER="py-spy record --gil --rate 200 --format raw --output lock.txt --"
run glo12-1-profile glo12 profile-1/glo12-default-scores.json
echo "== end, $(date -u +%H:%M:%S)"
