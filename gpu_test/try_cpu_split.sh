#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Without any GPU: the main branch against the main branch with cpu_change.patch, which computes metrics side by side.

main_commit=0c4d0c582e1acc0c1b1777ff22fef140afa562a8
git -C "$REPOSITORY" fetch --quiet --depth 1 origin "$main_commit"
for folder in main changed levels; do
    [ -d "$WORK/$folder" ] ||
        git -C "$REPOSITORY" worktree add --quiet --detach "$WORK/$folder" "$main_commit" || exit 1
done
for folder in changed levels; do
    git -C "$WORK/$folder" checkout --quiet -- . && git -C "$WORK/$folder" apply "$TESTS/cpu_change.patch" || exit 1
done
git -C "$WORK/levels" apply "$TESTS/cpu_levels.patch" || exit 1
reference="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/reference-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
source "$TESTS/case.sh"

run() { # run CASE CODE OPTIONS...
    local case="$1" code="$WORK/$2"
    shift 2
    choose_case "$case"
    rm -rf "$WORK/split" && mkdir -p "$WORK/split" && cd "$WORK/split" || return 1
    echo "== $case ${code##*/} $*, $(date -u +%H:%M:%S)"
    PYTHONPATH="$code:$TESTS" python "$TESTS/cpu_split.py" "$code/challenger_datasets/$MODEL.py" "$@" >output.txt 2>&1
    grep -E "^ROW| s  (rmsd|deviation)" output.txt || tail -30 output.txt
    python "$TESTS/compare.py" "$reference/$case.json" ./*.scores.json 2>&1 | awk 'NR == 1 || $NF + 0 > 0'
    grep "oom_kill " /sys/fs/cgroup/memory.events
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
}

bash "$TESTS/read_cost.sh"
run glo12-global-1 changed
run glo12-global-1 levels
run glonet-global-1 changed
run glonet-global-1 levels
OCEANBENCH_CLASS4_FAST_INTERPOLATION=1 run glonet-global-1 changed
OCEANBENCH_CLASS4_FAST_INTERPOLATION=1 run glo12-global-1 changed
run glo12-global-1 levels
run glo12-global-1 changed
run glonet-global-4 changed
run glonet-global-4 main
run glo12-global-4 changed
run glo12-global-4 levels
run glonet-global-1 main
run glonet-global-1 changed
run glonet-global-4 changed
echo "== end, $(date -u +%H:%M:%S)"
