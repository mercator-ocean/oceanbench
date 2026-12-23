#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The CPU change against the main branch, on the same computer.

source "$TESTS/cpu_steps/run.sh"

all=load+rows+starts+processes

run glo12-global-1 main
run glo12-global-1 starts
run glo12-global-1 "$all"
run glo12-global-1 "$all+four"
run glo12-global-1 "$all"
run glo12-global-1 "$all+four"
groups glo12-global-1
run glo12-global-1 "$all" "$nostore"
run glo12-global-4 "$all+four"
run glo12-global-4 "$all"
run glo12-global-4 starts
run glo12-global-4 "$all" "$nostore"
echo "== end, $(date -u +%H:%M:%S)"
