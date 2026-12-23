#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Second pass of the changes of the CPU evaluation.

source "$TESTS/cpu_steps/run.sh"

run glonet-global-1 rows
run glonet-global-1 fields
run glonet-global-1 load+fields+processes
run glo12-global-1 load+processes
run glonet-global-4 main
run glonet-global-4 load+processes
run glonet-global-4 load+rows+processes
run glonet-global-4 load+processes
run glonet-global-4 load
run glonet-global-4 processes
run glonet-global-1 load+fields+processes
run glonet-global-16 load+rows+processes
run glonet-global-16 main
echo "== end, $(date -u +%H:%M:%S)"
