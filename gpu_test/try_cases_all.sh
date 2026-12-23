#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# A 1/36 degree grid, all the published cases with one start, more starts, smaller cards, and the code without the GPU.

for memory in 24 21; do
    run "glo12-global-1-fine-grid-card-$memory" glo12-global-1 fine-grid "card=$memory"
done
for model in glonet glo12 hclimrep njord xihe wenhai langya glo12_persistence; do
    for case in "$model-global-1" "$model-ibi-1" "${model}_1_degree-global-1"; do run "$case" "$case"; done
done
for case in glonet-global-4 glo12-global-4; do run "$case" "$case"; done
for memory in 24 12; do run "glo12-global-1-card-$memory" glo12-global-1 "card=$memory"; done
run glonet-global-1-card-12 glonet-global-1 card=12
for case in glonet-global-1 glo12_1_degree-global-1 glo12-ibi-1; do run_without_gpu "$case"; done
run glo12-global-52 glo12-global-52
