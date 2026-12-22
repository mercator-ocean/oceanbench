#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Where the time of one 1/12 degree start goes on the GPU.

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
    grep "throttled\|nr_periods" /sys/fs/cgroup/cpu.stat
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
grep "throttled\|nr_periods" /sys/fs/cgroup/cpu.stat
export OCEANBENCH_START_DATES=2024-01-03
run glo12-1 glo12 profile-1/glo12-default-scores.json
