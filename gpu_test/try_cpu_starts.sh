#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The Class IV scores of each start date as a task of their own.

source "$TESTS/cpu_steps/run.sh"

run glonet-global-4 load+rows+processes+starts
run glonet-global-4 load+rows+processes
run glonet-global-1 load+rows+processes+starts
run glonet-global-4 load+processes+starts
run glo12-global-1 load+rows+processes+starts
run glo12-global-4 load+rows+processes+starts
run glonet-global-16 load+rows+processes+starts
run glonet-global-4 load+rows+processes+starts
run glonet-global-4 load+rows+processes
run glonet-global-1 load+rows+processes+starts
echo "== end, $(date -u +%H:%M:%S)"
