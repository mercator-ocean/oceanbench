#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The steps of the CPU change, alone and together, two passes on the same computer.

source "$TESTS/cpu_steps/run.sh"

all=load+rows+starts+processes
without_blocks=load+starts+processes

run glo12-global-1 main
run glo12-global-1 "$without_blocks"
run glo12-global-1 "$all"
run glo12-global-1 "$without_blocks"
run glo12-global-1 "$all"
run glo12-global-1 main
run glo12-global-4 "$without_blocks"
run glo12-global-4 "$all"
run glo12-global-4 main
run glo12-global-1 load
run glo12-global-1 starts
run glo12-global-1 processes
run glo12-global-1 rows
run glo12-global-1 load
run glo12-global-1 starts
run glo12-global-1 processes
run glo12-global-1 rows
run glo12-global-4 "$without_blocks"
run glo12-global-4 "$all"
echo "== end, $(date -u +%H:%M:%S)"
