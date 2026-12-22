#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The normal evaluation of one start date of more models, as EDITO runs it today. Its scores are the expected ones.

export OCEANBENCH_START_DATES=2024-01-03
for model in hclimrep wenhai xihe; do
    mkdir -p "$WORK/normal-$model"
    cd "$WORK/normal-$model" || exit 1
    began=$(date +%s)
    python "$TESTS/normal_evaluation.py" "$REPOSITORY/challenger_datasets/$model.py" 2>&1 | grep -v "INFO" | tail -40
    echo "$model took $(($(date +%s) - began)) s"
    for file in *.scores.json; do
        mv "$file" "$model-1-start.json"
    done
    python "$TESTS/upload.py" "$RUN" "$model-1-start.json"
done
