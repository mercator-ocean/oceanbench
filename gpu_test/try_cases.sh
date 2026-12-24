#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# All the published cases with one start.

for model in glonet glo12 hclimrep njord xihe wenhai langya glo12_persistence; do
    for case in "$model-global-1" "$model-ibi-1" "${model}_1_degree-global-1"; do run "$case" "$case"; done
done
