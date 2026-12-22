#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The evaluation of the main branch, for every published case. Its scores are the expected ones for the GPU.
# The first run is the code of the branch without the GPU: its scores must be exactly the ones of the main branch.

main_commit=0c4d0c582e1acc0c1b1777ff22fef140afa562a8
main_code="$WORK/main"
git -C "$REPOSITORY" fetch --quiet --depth 1 origin "$main_commit"
git -C "$REPOSITORY" worktree add --quiet --detach "$main_code" FETCH_HEAD || exit 1
source "$TESTS/case.sh"

run() { # run NAME CASE CODE_FOLDER
    choose_case "$2"
    mkdir -p "$WORK/reference/$1" && cd "$WORK/reference/$1" || return 1
    echo "== $1, $(date -u +%H:%M:%S)"
    PYTHONPATH="$3" python "$TESTS/normal_evaluation.py" "$3/challenger_datasets/$MODEL.py" 2>&1 | grep -v INFO | tail -4
    mv ./*.scores.json "$1.json" && python "$TESTS/upload.py" "$RUN" "$1.json"
}

run branch-without-gpu glonet-global-1 "$REPOSITORY"
run glonet-global-1 glonet-global-1 "$main_code"
python "$TESTS/compare.py" "$WORK/reference/glonet-global-1/glonet-global-1.json" \
    "$WORK/reference/branch-without-gpu/branch-without-gpu.json"
for case in glo12-global-1 glonet-global-4 glo12-global-4 \
    {hclimrep,njord,xihe,wenhai,langya,glo12_persistence}-global-1 \
    {glonet,glo12,hclimrep,njord,xihe,wenhai,langya,glo12_persistence}-ibi-1 \
    {glonet,glo12,hclimrep,njord,xihe,wenhai,langya,glo12_persistence}_1_degree-global-1; do
    run "$case" "$case" "$main_code"
done
touch "$TESTS/STOP"
