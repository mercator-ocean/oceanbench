#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Checks, whole evaluations on the GPU compared with the normal scores, then the reading speed.

results="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
cd "$TESTS" || exit 1

run() { # run OUTPUT_NAME MODEL EXPECTED_SCORES
    local output="$WORK/gpu-$1"
    echo "== $1"
    python fast/where.py "$output" --gpu --threads "$CPUS" "$REPOSITORY/challenger_datasets/$2.py" || return 1
    python fast/compare.py "$results/$3" "$output/$2.json" | awk 'NR == 1 || $NF + 0 > 1e-7'
    cp "$output/$2.json" "$output/$1.json"
    python upload.py "$RUN/$commit" "$output/$1.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
python fast/check_reader.py gpu
export OCEANBENCH_START_DATES=2024-01-03
run glo12-1 glo12 profile-1/glo12-default-scores.json
run glonet-1 glonet profile-1/glonet-default-scores.json
python fast/read_processes.py
