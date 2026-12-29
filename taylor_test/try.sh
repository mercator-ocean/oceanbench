#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Test only: the climatology at the observations of four start dates, then the scores of two models with it.

source "$TESTS/case.sh"
tables="$WORK/climatology-at-observations2024-v4"

save_log() {
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial.log" >/dev/null
}

build() { # build FIRST_DAY LAST_DAY
    echo "== climatology $1 to $2, $(date -u +%H:%M:%S)"
    python "$TESTS/measured.py" python "$REPOSITORY/helper_scripts/observations2024_v2/build_climatology.py" \
        --start "$1" --end "$2" --output-directory "$tables" 2>&1 | grep -v INFO | tail -40
    du -sk "$tables"
    save_log
}

evaluate() { # evaluate MODEL-REGION-STARTS
    choose_case "$1"
    echo "== $1, $(date -u +%H:%M:%S)"
    mkdir -p "$WORK/$1" && cd "$WORK/$1" || return 1
    python "$TESTS/measured.py" oceanbench evaluate "$REPOSITORY/challenger_datasets/$MODEL.py" 2>&1 |
        grep -E "^ROW| s  |WARN|rror" | tail -40
    grep "oom_kill " /sys/fs/cgroup/memory.events
    cp ./*.scores.json "$1.json"
    python "$TESTS/upload.py" "$RUN" "$1.json"
    save_log
}

mkdir -p "$tables"
build 2024-01-01 2024-01-31
build 2024-04-02 2024-04-14
build 2024-07-02 2024-07-14
build 2024-10-01 2024-10-13
python "$TESTS/upload.py" "" "$tables" | tail -1
evaluate glonet-global-4
evaluate glo12-global-4
echo "== end, $(date -u +%H:%M:%S)"
