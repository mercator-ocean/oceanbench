#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Whole evaluations with numpy, compared to the scores of the normal evaluation where they are there.

results="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
cd "$TESTS" || exit 1

run() { # run OUTPUT_NAME MODEL EXPECTED_SCORES
    local output="$WORK/numpy-$1"
    echo "== $1, $(date -u +%H:%M:%S)"
    python fast/evaluate.py "$output" --threads "$CPUS" --ahead 2 "$REPOSITORY/challenger_datasets/$2.py" || return 1
    python fast/compare.py "$results/$3" "$output/$2.json" | awk 'NR == 1 || $NF + 0 > 1e-7'
    cp "$output/$2.json" "$output/$1.json"
    python upload.py "$RUN/$commit" "$output/$1.json"
}

export OCEANBENCH_START_DATES=2024-01-03
run glonet-1 glonet profile-1/glonet-default-scores.json
export OCEANBENCH_START_DATES=2024-01-03,2024-04-03,2024-07-03,2024-10-02
run glonet-4 glonet normal-1/glonet-4-starts.json
# The whole year has no normal scores here, so it is compared to the scores of the GPU.
unset OCEANBENCH_START_DATES
run glonet-year glonet gpu-1/db2c763b/glonet.json
export OCEANBENCH_START_DATES=2024-01-03
run glo12-1 glo12 profile-1/glo12-default-scores.json
