#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# One start date with numpy, compared to the scores of the normal evaluation.

expected="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/profile-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
export OCEANBENCH_START_DATES=2024-01-03
cd "$TESTS" || exit 1

for model in glonet glo12; do
    output="$WORK/numpy-$model"
    python fast/evaluate.py "$output" --threads "$CPUS" --ahead 2 "$REPOSITORY/challenger_datasets/$model.py" || continue
    python fast/compare.py "$expected/$model-default-scores.json" "$output/$model.json"
    python upload.py "$RUN/$commit" "$output/$model.json"
done
