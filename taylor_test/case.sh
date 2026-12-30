# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# choose_case MODEL-REGION-STARTS, for example glonet-global-1: sets MODEL and the region and start dates to evaluate.

choose_case() {
    local dates=(2024-01-03 2024-04-03 2024-07-03 2024-10-02) starts="${1##*-}" region="${1%-*}"
    [ "$starts" -le 4 ] || for week in $(seq 1 "$starts"); do
        dates[week - 1]="$(date -d "2023-12-27 + $week weeks" +%Y-%m-%d)"
    done
    MODEL="${1%%-*}"
    export OCEANBENCH_REGION="${region#*-}"
    export OCEANBENCH_START_DATES="$(IFS=,; echo "${dates[*]:0:$starts}")"
    [ "$starts" != 52 ] || unset OCEANBENCH_START_DATES
}
