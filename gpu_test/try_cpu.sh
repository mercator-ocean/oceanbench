#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# One start date with numpy, compared to the scores of the normal evaluation.

expected="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/profile-1"
export OCEANBENCH_START_DATES=2024-01-03
cd "$TESTS" || exit 1

for model in glonet glo12; do
    output="$WORK/numpy-$model"
    python fast/evaluate.py "$output" --threads "$CPUS" "$REPOSITORY/challenger_datasets/$model.py" || continue
    curl -sf "$expected/$model-default-scores.json" -o "$output/expected.json"
    python fast/compare.py "$output/expected.json" "$output/$model.json"
done
