#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Why the memory of a process grows with the start dates, and which setting of the C library stops it.

source "$TESTS/cpu_steps/run.sh"

groups glonet-global-1
groups glonet-global-4
groups glonet-global-4 MALLOC_TRIM_THRESHOLD_=65536
groups glonet-global-4 MALLOC_MMAP_THRESHOLD_=1048576
groups glonet-global-4 MALLOC_ARENA_MAX=2
groups glonet-global-16
groups glonet-global-16 MALLOC_TRIM_THRESHOLD_=65536
groups glonet-global-16 MALLOC_MMAP_THRESHOLD_=1048576
groups glonet-global-52 MALLOC_TRIM_THRESHOLD_=65536
echo "== end, $(date -u +%H:%M:%S)"
