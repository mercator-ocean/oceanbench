# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Compare observation_days.py with the repo on real observations: same rows, same order, same bins.

python fast/check_observation_days.py CHALLENGER_FILE

The start dates come from OCEANBENCH_START_DATES.
"""

import sys
import time

import numpy

from fast.evaluate import VARIABLE_KEYS
from fast.observation_days import ObservationDays
from fast.observations import prepare_start
from oceanbench.core.classIV_support import class4_population_layers
from oceanbench.core.evaluate import (
    open_challenger_dataset,
    read_challenger_python_code,
    start_date_selection_from_environment,
)
from oceanbench.core.ocean_mask import ocean_mask
from oceanbench.core.references.observations import observations_by_start
from oceanbench.core.runtime_configuration import runtime_configuration_from_environment, set_runtime_configuration

set_runtime_configuration(runtime_configuration_from_environment())
challenger = open_challenger_dataset(read_challenger_python_code(sys.argv[1]), start_date_selection_from_environment())
starts = challenger["first_day_datetime"].values
leads = challenger.sizes["lead_day_index"]
layers = class4_population_layers(ocean_mask())

began = time.perf_counter()
days = ObservationDays(VARIABLE_KEYS, leads, starts, layers)
found = [days.start(start).result() for start in starts]
print(f"by day {time.perf_counter() - began:.1f} s for {len(starts)} starts", flush=True)

began = time.perf_counter()
expected = [prepare_start(table, VARIABLE_KEYS, leads, layers) for table in observations_by_start(challenger)]
print(f"repo {time.perf_counter() - began:.1f} s for {len(starts)} starts", flush=True)

for start, own, other in zip(starts, found, expected, strict=True):
    assert own.keys() == other.keys(), (own.keys(), other.keys())
    for key in own:
        a, b = own[key], other[key]
        assert a.first_day == b.first_day and numpy.array_equal(a.lead_edges, b.lead_edges), (key, a.lead_edges, b.lead_edges)
        for name in ("latitude", "longitude", "depth", "value"):
            assert numpy.array_equal(getattr(a, name), getattr(b, name)), (key, name)
        assert (numpy.array(a.bin_labels)[a.bin_code] == numpy.array(b.bin_labels)[b.bin_code]).all(), key
        print("CHECK same observations", str(start)[:10], key, a.value.size)
