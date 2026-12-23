#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Number of threads that read, in whole evaluations. Each setting runs twice, at different times.

(cd "$REPOSITORY" && python -m pytest -q --show-capture=no -p no:cacheprovider tests/test_gpu_decoding.py 2>&1 | tail -15)
python "$TESTS/copy_speed.py" 2>&1 | tail -20

for case in xihe_1_degree-global-1 wenhai_1_degree-global-1 langya-ibi-1; do run "$case" "$case"; done

for turn in 1 2; do
    run "glo12-global-1-now-$turn" glo12-global-1
    run "glo12-global-1-toolbox-8-$turn" glo12-global-1 _TOOLBOX_THREADS=8
    export TOKIO_WORKER_THREADS=2
    run "glo12-global-1-toolbox-8-tokio-2-$turn" glo12-global-1 _TOOLBOX_THREADS=8
    run "glo12-global-1-toolbox-8-tokio-2-memory-$turn" glo12-global-1 _TOOLBOX_THREADS=8 _MEMORY_OF_THE_FIELDS=0.8
    run "glo12-global-1-toolbox-5-tokio-2-memory-$turn" glo12-global-1 _TOOLBOX_THREADS=5 _MEMORY_OF_THE_FIELDS=0.8
    run "xihe-global-1-tokio-2-$turn" xihe-global-1 _TOOLBOX_THREADS=8
    run "glonet-global-4-tokio-2-$turn" glonet-global-4
    unset TOKIO_WORKER_THREADS
    run "xihe-global-1-now-$turn" xihe-global-1 _TOOLBOX_THREADS=8
    run "glonet-global-4-now-$turn" glonet-global-4
done

run_without_gpu glo12-ibi-1
