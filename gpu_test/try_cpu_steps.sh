#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The gridded scores one start date after the other, and few memory pools in each process.

source "$TESTS/cpu_steps/run.sh"

run glonet-global-1 starts
run glonet-global-4 starts
run glonet-global-4 load+rows+starts+processes
run glonet-global-4 load+rows+starts+processes MALLOC_ARENA_MAX=2
groups glonet-global-4 MALLOC_ARENA_MAX=2
groups glonet-global-16 MALLOC_ARENA_MAX=2
run glonet-global-52 load+rows+starts+processes MALLOC_ARENA_MAX=2
echo "== end, $(date -u +%H:%M:%S)"
