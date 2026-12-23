#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Where the gain of the GPU comes from: the same evaluations with one step after the other on the card.
# The order changes from one round to the next, because the speed of the bucket does.

main_commit=0c4d0c582e1acc0c1b1777ff22fef140afa562a8
main_code="$WORK/main"
[ -d "$main_code" ] || {
    git -C "$REPOSITORY" fetch --quiet --depth 1 origin "$main_commit"
    git -C "$REPOSITORY" worktree add --quiet --detach "$main_code" FETCH_HEAD || exit 1
}
reference="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/reference-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
source "$TESTS/case.sh"
unset OCEANBENCH_GPU
declare -A ways=(
    [A]=today [B]=today [C]=new-card-cpu [D]=new-cpu-card [E]=new-card-card [F]=new-cpu-cpu [G]=today-card [H]=today-cpu
)

run() { # run CASE LETTERS
    local case="$1" letter
    shift
    choose_case "$case"
    for letter in $1; do
        local code="$REPOSITORY" options=()
        [ "$letter" != A ] || code="$main_code"
        [[ $letter != [CF] || $case == glonet-global-1 ]] || options=(_LARGEST_NUMBER_OF_PROCESSES=2)
        rm -rf "$WORK/gain" && mkdir -p "$WORK/gain" && cd "$WORK/gain" || return 1
        echo "== $case $letter, $(date -u +%H:%M:%S)"
        PYTHONPATH="$code:$TESTS" python "$TESTS/time_split.py" "$code/challenger_datasets/$MODEL.py" \
            "${ways[$letter]}" "${options[@]}" >output.txt 2>&1
        grep "^ROW" output.txt || tail -30 output.txt
        python "$TESTS/compare.py" "$reference/$case.json" ./*.scores.json 2>&1 | awk 'NR == 1 || $NF + 0 > 5e-6'
        grep "oom_kill " /sys/fs/cgroup/memory.events
        sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
        python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
    done
}

run glonet-global-1 "E E D C F G H B A"
run glo12-global-1 "E D C F"
run glo12-global-1 "A B"
run glonet-global-1 "A B H G F C D E"
run glonet-global-4 "E D C F G A"
run glonet-global-1 "E D C F G H B A"
run glonet-global-4 "A B G F C D E"
run glo12-global-1 "F C D E"
run glonet-global-4 "E D C F"
echo "== end, $(date -u +%H:%M:%S)"
