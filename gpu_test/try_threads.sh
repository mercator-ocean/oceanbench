#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The 1/36 degree grid on a card of 24 GB, and the cases that the last changes touch.

run glo12-global-1-fine-grid-card-24 glo12-global-1 fine-grid card=24
for case in xihe_1_degree-global-1 wenhai_1_degree-global-1 glo12-global-1; do run "$case" "$case"; done

export TOKIO_WORKER_THREADS=2
for turn in 1 2; do
    run "glo12-global-1-toolbox-5-$turn" glo12-global-1 _TOOLBOX_THREADS=5 _MEMORY_OF_THE_FIELDS=0.8
    run "glo12-global-1-toolbox-3-$turn" glo12-global-1 _TOOLBOX_THREADS=3 _MEMORY_OF_THE_FIELDS=0.8
    run "glo12-global-1-toolbox-5-dask-8-$turn" glo12-global-1 _TOOLBOX_THREADS=5 _MEMORY_OF_THE_FIELDS=0.8 _LARGEST_NUMBER_OF_DASK_THREADS=8
    run "glonet-global-1-toolbox-5-$turn" glonet-global-1 _TOOLBOX_THREADS=5
    export TOKIO_WORKER_THREADS=1
    run "glo12-global-1-toolbox-5-tokio-1-$turn" glo12-global-1 _TOOLBOX_THREADS=5 _MEMORY_OF_THE_FIELDS=0.8
    export TOKIO_WORKER_THREADS=2
done
