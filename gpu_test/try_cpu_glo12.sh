#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The gridded scores one start date after the other, and few memory pools in each process.

source "$TESTS/cpu_steps/run.sh"

run glo12-global-1 starts
run glo12-global-1 load+rows+starts+processes
run glo12-global-1 load+rows+starts+processes MALLOC_ARENA_MAX=2
groups glo12-global-1 MALLOC_ARENA_MAX=2
run glo12-global-4 load+rows+starts+processes MALLOC_ARENA_MAX=2
run glo12-global-4 starts
echo "== end, $(date -u +%H:%M:%S)"
