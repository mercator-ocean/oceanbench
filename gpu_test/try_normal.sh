#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The normal evaluation of four start dates in one job, as EDITO runs it today. Its scores are the expected ones.

export OCEANBENCH_START_DATES=2024-01-03,2024-04-03,2024-07-03,2024-10-02
for model in glonet glo12; do
    mkdir -p "$WORK/normal-$model"
    cd "$WORK/normal-$model" || exit 1
    python "$TESTS/normal_evaluation.py" "$REPOSITORY/challenger_datasets/$model.py" 2>&1 | grep -v "INFO" | tail -40
    for file in *.scores.json; do
        mv "$file" "$model-4-starts.json"
    done
    python "$TESTS/upload.py" "$RUN" "$model-4-starts.json"
done
