#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The checks of each part on the GPU, then one start date compared to the scores of the normal evaluation.

expected="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/profile-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
export OCEANBENCH_START_DATES=2024-01-03
cd "$TESTS" || exit 1

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
for check in reader scores drift observations; do
    echo "== $check"
    python -W ignore "fast/check_$check.py" gpu 2>&1 | tail -30
done
for model in glonet glo12; do
    output="$WORK/gpu-$model"
    python fast/evaluate.py "$output" --gpu "$REPOSITORY/challenger_datasets/$model.py" || continue
    python fast/compare.py "$expected/$model-default-scores.json" "$output/$model.json"
    python upload.py "$RUN/$commit" "$output/$model.json"
done
