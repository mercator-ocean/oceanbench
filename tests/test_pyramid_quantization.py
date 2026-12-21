# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pytest
import xarray

from oceanbench.pyramids.quantization import (
    QUANTIZED_FILL_VALUE,
    STORED_VALUE_RANGES,
    clip_to_stored_range,
    variable_quantization,
)


def _round_trip(values: numpy.ndarray, quantization) -> numpy.ndarray:
    stored = numpy.round((values - quantization.add_offset) / quantization.scale_factor)
    return stored * quantization.scale_factor + quantization.add_offset


@pytest.mark.parametrize("standard_name", STORED_VALUE_RANGES)
def test_round_trip_error_within_half_a_quantization_step(standard_name):
    values = numpy.linspace(*STORED_VALUE_RANGES[standard_name], 5000)
    quantization = variable_quantization(standard_name)
    decoded = _round_trip(values, quantization)
    assert numpy.abs(decoded - values).max() <= quantization.quantization_step / 2 + 1e-9


@pytest.mark.parametrize("standard_name", STORED_VALUE_RANGES)
def test_stored_levels_stay_below_the_fill_sentinel(standard_name):
    minimum_value, maximum_value = STORED_VALUE_RANGES[standard_name]
    values = xarray.DataArray([minimum_value - 100, minimum_value, maximum_value, maximum_value + 100])
    quantization = variable_quantization(standard_name)
    clipped = clip_to_stored_range(values, standard_name).values
    stored = numpy.round((clipped - quantization.add_offset) / quantization.scale_factor)
    assert stored.min() == 0
    assert stored.max() == QUANTIZED_FILL_VALUE - 1
