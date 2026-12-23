#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Whole evaluations on the GPU, compared with the scores of the main branch where they are there.

reference="https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-gpu/reference-1"
commit="$(git -C "$REPOSITORY" rev-parse --short=8 HEAD)"
export OCEANBENCH_GPU=1
source "$TESTS/case.sh"

run() { # run NAME CASE OPTIONS...
    local name="$1" case="$2"
    shift 2
    choose_case "$case"
    echo "== $name, $(date -u +%H:%M:%S)"
    sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" "$WORK/output.txt" >"$WORK/partial-$commit.log"
    python "$TESTS/upload.py" "$RUN" "$WORK/partial-$commit.log" >/dev/null
    mkdir -p "$WORK/$name" && cd "$WORK/$name" || return 1
    ${PROFILER:-} python "$TESTS/measured_evaluation.py" "$REPOSITORY/challenger_datasets/$MODEL.py" "$@" 2>&1 | grep -v INFO | tail -76
    [ -z "${PROFILER:-}" ] || python "$TESTS/profile_summary.py" lock.txt
    mv ./*.scores.json "$name.json" || return 1
    python "$TESTS/compare.py" "$reference/$case.json" "$name.json" 2>&1 | awk 'NR == 1 || $NF + 0 > 1e-7' | tail -40
    python "$TESTS/upload.py" "$RUN/$commit" "$name.json"
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
cd "$REPOSITORY" && python -m pytest -q -p no:cacheprovider tests/test_gpu_decoding.py tests/test_gpu_evaluation.py \
    tests/test_gpu_reading.py tests/test_seawater_density.py --tb=short --show-capture=no 2>&1 | tail -60

costs() {
    python "$TESTS/short_costs.py" "$@" 2>&1 | grep -v INFO | sed -E "s/(sername|assword)[^,]*/\1 HIDDEN/g" | tail -120
}
costs score
for protocol in https http https http; do costs bucket $protocol; done
for threads in 2 4; do TOKIO_WORKER_THREADS=$threads costs bucket https; done
for threads in 8 24 48; do costs copernicus $threads; done

run_without_gpu() { # run_without_gpu CASE: today's evaluation, with the code of this branch
    choose_case "$1"
    echo "== $1 without the GPU, $(date -u +%H:%M:%S)"
    mkdir -p "$WORK/$1-without-gpu" && cd "$WORK/$1-without-gpu" || return 1
    OCEANBENCH_GPU=0 python "$TESTS/normal_evaluation.py" "$REPOSITORY/challenger_datasets/$MODEL.py" 2>&1 | grep -v INFO | tail -5
    python "$TESTS/compare.py" "$reference/$1.json" ./*.scores.json 2>&1 | awk 'NR == 1 || $NF + 0 > 0' | tail -40
}

for model in glonet glo12 hclimrep njord xihe wenhai langya glo12_persistence; do
    run "${model}_1_degree-global-1" "${model}_1_degree-global-1"
    run "$model-ibi-1" "$model-ibi-1"
done
for case in glonet-global-1 glo12-global-1 glonet-global-4 glo12-global-4; do run "$case" "$case"; done
run glo12-global-1-fine-grid glo12-global-1 fine-grid
run glo12-global-1-more-processes glo12-global-1 _MEMORY_OF_THE_FIELDS=0.8
run glo12-global-1-fine-grid-card-24 glo12-global-1 fine-grid card=24
for case in glonet-global-1 glonet-ibi-1; do run_without_gpu "$case"; done
echo "== end, $(date -u +%H:%M:%S)"
