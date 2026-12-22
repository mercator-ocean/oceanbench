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
python fast/check_drift.py gpu
python fast/read_layouts.py "$WORK/disk"
export OCEANBENCH_START_DATES=2024-01-03
run glonet-1 4 "" glonet=profile-1/glonet-default-scores.json
run glo12-1 2 "" glo12=profile-1/glo12-default-scores.json
# The same model several times, as the members of an ensemble. Only for the time and the memory.
for members in 5 10; do
    files=()
    for _ in $(seq "$members"); do files+=("$REPOSITORY/challenger_datasets/glonet.py"); done
    echo "== $members times glonet, $(date -u +%H:%M:%S)"
    python fast/evaluate.py "$WORK/gpu-members-$members" --gpu --threads "$CPUS" --ahead 1 "${files[@]}"
done
run two-twelfth-1 1 "" glo12=profile-1/glo12-default-scores.json xihe=normal-1/xihe-1-start.json
export OCEANBENCH_START_DATES=2024-01-03,2024-04-03,2024-07-03,2024-10-02
run glonet-4 4 "--cache $WORK/cache" glonet=normal-1/glonet-4-starts.json
run glonet-4-again 4 "--cache $WORK/cache" glonet=normal-1/glonet-4-starts.json
