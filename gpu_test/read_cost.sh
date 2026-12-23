#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The cost of reading for several numbers of processes and threads. Each way runs twice, in the opposite order.

read_with() { # read_with TOKIO_THREADS ARGUMENTS...
    local tokio="$1"
    shift
    [ "$tokio" = default ] && unset TOKIO_WORKER_THREADS || export TOKIO_WORKER_THREADS="$tokio"
    echo "tokio $tokio $(python "$TESTS/read_cost.py" "$@" 2>&1 | grep -E "^READ|Error" | tail -2)"
}

ways=(
    "2 bucket loops 5 4 4"
    "default bucket one-loop 1 6 4"
    "2 bucket one-loop 1 6 4"
    "1 bucket one-loop 1 6 4"
    "2 bucket one-loop 2 4 4"
    "2 bucket sockets 1 6 4"
    "2 bucket sockets 4 2 4"
    "2 copernicus toolbox 5 8 2"
    "2 copernicus toolbox 4 24 2"
    "2 copernicus toolbox 8 1 2"
    "2 copernicus toolbox 16 1 2"
    "2 copernicus toolbox 24 1 2"
    "2 copernicus toolbox 8 3 2"
    "2 copernicus toolbox 1 1 0.5"
)
for way in "${ways[@]}"; do read_with $way; done
for ((position = ${#ways[@]} - 1; position >= 0; position--)); do read_with ${ways[$position]}; done
unset TOKIO_WORKER_THREADS
