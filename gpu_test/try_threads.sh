#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# 1/36 degree, the real command, a whole year, and the reading of the libraries.

run_command() { # run_command CASE: the command of the documentation
    choose_case "$1"
    echo "== $1 with the command, $(date -u +%H:%M:%S)"
    mkdir -p "$WORK/$1-command" && cd "$WORK/$1-command" || return 1
    time env -u OCEANBENCH_GPU oceanbench evaluate "$REPOSITORY/challenger_datasets/$MODEL.py" --gpu 2>&1 | tail -15
    python "$TESTS/compare.py" "$reference/$1.json" "$(find . -name '*.scores.json')" 2>&1 | awk 'NR == 1 || $NF + 0 > 1e-7'
}

run glo12-global-1-fine-grid-card-24 glo12-global-1 fine-grid card=24
run glo12-global-1-fine-grid glo12-global-1 fine-grid
run_command glonet-global-1
run glonet-global-52 glonet-global-52
run glo12-global-1-plain-reading glo12-global-1 plain-reading
run glo12-global-1-floor glo12-global-1 floor
