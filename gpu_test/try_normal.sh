#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The evaluation of today (commit 42f4e01) for one start date. Its scores are the expected ones for the GPU.
# The last one runs the code of the branch without the GPU: its scores must be exactly the same as today.

today="$WORK/today"
git -C "$REPOSITORY" fetch --quiet --depth 1 origin 42f4e0105a59290f7fde43c16f0265f43e469bd7
git -C "$REPOSITORY" worktree add --quiet --detach "$today" FETCH_HEAD || exit 1

run() { # run NAME MODEL CODE_FOLDER
    mkdir -p "$WORK/normal/$1" && cd "$WORK/normal/$1" || return 1
    echo "== $1, $(date -u +%H:%M:%S)"
    PYTHONPATH="$3" python "$TESTS/normal_evaluation.py" "$REPOSITORY/challenger_datasets/$2.py" 2>&1 | grep -v INFO | tail -4
    mv ./*.scores.json "$1.json" && python "$TESTS/upload.py" "$RUN" "$1.json"
}

export OCEANBENCH_START_DATES=2024-01-03
for model in glonet glo12 xihe wenhai langya hclimrep glo12_persistence; do
    run "${model}_1_degree" "${model}_1_degree" "$today"
done
run langya langya "$today"
export OCEANBENCH_REGION=ibi
run glonet-ibi glonet "$today"
run glo12-ibi glo12 "$today"
export OCEANBENCH_REGION=global
run glonet-of-the-branch glonet "$REPOSITORY"
python "$TESTS/compare.py" \
    "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/profile-1/glonet-default-scores.json" \
    glonet-of-the-branch.json
unset OCEANBENCH_START_DATES
run glonet-52-starts glonet "$today"
