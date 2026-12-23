#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The final CPU branch and its steps against the main branch, on the same computer, with every saved level there.

source "$TESTS/cpu_steps/run.sh"

all=load+starts+processes

run glo12-global-4 main
run glo12-global-4 "$all"
run glo12-global-4 "$all"
run glo12-global-4 main
run glo12-global-52 "$all"
run glo12-global-16 "$all"
run glo12-global-16 main
run glo12-global-4 load
run glo12-global-4 starts
run glo12-global-4 processes
run glo12-global-52 main
echo "== end, $(date -u +%H:%M:%S)"
