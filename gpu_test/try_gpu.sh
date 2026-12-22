#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The parts on the GPU, then one start date and four start dates compared to the scores of the normal evaluation.

results="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
cd "$TESTS" || exit 1

run() { # run OUTPUT_NAME MODEL EXPECTED_SCORES
    local output="$WORK/gpu-$1"
    echo "== $1"
    python fast/evaluate.py "$output" --gpu "$REPOSITORY/challenger_datasets/$2.py" || return 1
    python fast/compare.py "$results/$3" "$output/$2.json"
    cp "$output/$2.json" "$output/$1.json"
    python upload.py "$RUN/$commit" "$output/$1.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
echo "== reader"
python -W ignore fast/check_reader.py gpu 2>&1 | tail -30
echo "== decode speed"
python -W ignore fast/decode_speed.py 2>&1 | tail -60

export OCEANBENCH_START_DATES=2024-01-03
run glonet-1 glonet profile-1/glonet-default-scores.json
run glo12-1 glo12 profile-1/glo12-default-scores.json
export OCEANBENCH_START_DATES=2024-01-03,2024-04-03,2024-07-03,2024-10-02
run glonet-4 glonet normal-1/glonet-4-starts.json
