#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The CPU change against the main branch, on the same computer.

source "$TESTS/cpu_steps/run.sh"

all=load+rows+starts+processes
without_blocks=load+starts+processes

run glonet-global-4 "$without_blocks"
run glonet-global-4 "$all"
run glonet-global-4 "$without_blocks"
run glonet-global-4 "$all"
run glonet-global-1 main
run glonet-global-4 main
echo "== end, $(date -u +%H:%M:%S)"
