#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Whole evaluations on the GPU, compared with the normal scores where they are there.

results="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
cd "$TESTS" || exit 1

run() { # run OUTPUT_NAME AHEAD OPTIONS MODEL=EXPECTED_SCORES...
    local name="$1" ahead="$2" options="$3" output="$WORK/gpu-$1" files=()
    shift 3
    echo "== $name, $(date -u +%H:%M:%S)"
    for pair in "$@"; do files+=("$REPOSITORY/challenger_datasets/${pair%%=*}.py"); done
    python fast/evaluate.py "$output" --gpu --threads "$CPUS" --ahead "$ahead" $options "${files[@]}" || return 1
    for pair in "$@"; do
        local model="${pair%%=*}"
        echo "-- $model"
        python fast/compare.py "$results/${pair#*=}" "$output/$model.json" | awk 'NR == 1 || $NF + 0 > 1e-7'
        cp "$output/$model.json" "$output/$name-$model.json"
        python upload.py "$RUN/$commit" "$output/$name-$model.json"
    done
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
export OCEANBENCH_START_DATES=2024-01-03,2024-04-03,2024-07-03,2024-10-02
run glo12-4 2 "" glo12=normal-1/glo12-4-starts.json
echo "== 10 times glonet, 4 starts, $(date -u +%H:%M:%S)"
files=()
for _ in $(seq 10); do files+=("$REPOSITORY/challenger_datasets/glonet.py"); done
python fast/evaluate.py "$WORK/gpu-members-4" --gpu --threads "$CPUS" --ahead 1 "${files[@]}"
unset OCEANBENCH_START_DATES
echo "== glonet, all starts, $(date -u +%H:%M:%S)"
python fast/evaluate.py "$WORK/gpu-glonet-year" --gpu --threads "$CPUS" --ahead 4 "$REPOSITORY/challenger_datasets/glonet.py"
python upload.py "$RUN/$commit" "$WORK/gpu-glonet-year/glonet.json"
echo "== end, $(date -u +%H:%M:%S)"
