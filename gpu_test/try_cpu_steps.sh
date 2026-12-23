#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The steps of the CPU change, alone and together, two passes on the same computer.

source "$TESTS/cpu_steps/run.sh"

all=load+rows+starts+processes
without_blocks=load+starts+processes

run glonet-global-4 main
run glonet-global-4 "$without_blocks"
run glonet-global-4 "$all"
run glonet-global-4 "$without_blocks"
run glonet-global-4 "$all"
run glonet-global-4 main
run glonet-global-1 main
run glonet-global-1 "$without_blocks"
run glonet-global-1 "$all"
run glonet-global-1 load
run glonet-global-1 starts
run glonet-global-1 processes
run glonet-global-1 rows
run glonet-global-1 main
run glonet-global-1 "$without_blocks"
run glonet-global-1 "$all"
run glonet-global-1 load
run glonet-global-1 starts
run glonet-global-1 processes
run glonet-global-1 rows
run glonet-global-16 "$without_blocks"
run glonet-global-4 load
run glonet-global-4 starts
run glonet-global-4 processes
run glonet-global-4 rows
echo "== end, $(date -u +%H:%M:%S)"
