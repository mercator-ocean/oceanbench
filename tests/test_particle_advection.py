# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pytest
import xarray

from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.lagrangian_trajectory import _get_all_particles_positions
from oceanbench.core.particle_advection import particle_positions


def _random_currents(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> xarray.Dataset:
    generator = numpy.random.default_rng(123)
    dimensions = [Dimension.TIME.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
    shape = (5, latitudes.size, longitudes.size)
    is_land = generator.random(shape[1:]) < 0.1
    return xarray.Dataset(
        {
            variable.key(): (
                dimensions,
                numpy.where(is_land, numpy.nan, generator.normal(0, 1, shape)).astype("f4"),
            )
            for variable in (Variable.EASTWARD_SEA_WATER_VELOCITY, Variable.NORTHWARD_SEA_WATER_VELOCITY)
        },
        coords={
            Dimension.TIME.key(): numpy.datetime64("2024-01-03") + numpy.arange(5).astype("timedelta64[D]"),
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


@pytest.mark.parametrize(
    "longitudes", [numpy.arange(-180, 180, 0.25), numpy.arange(-20, 20, 0.25)], ids=["global", "region"]
)
def test_particle_positions_are_those_of_parcels(longitudes: numpy.ndarray) -> None:
    latitudes = numpy.arange(-10, 10.1, 0.25)
    dataset = _random_currents(latitudes, longitudes)
    generator = numpy.random.default_rng(321)
    start_latitudes = generator.choice(latitudes, 2000)
    start_longitudes = generator.choice(longitudes, 2000)

    positions = particle_positions(dataset, start_latitudes, start_longitudes)

    expected = _get_all_particles_positions(dataset, start_latitudes, start_longitudes)
    left_the_grid = numpy.isnan(expected["lat"].values).any()
    assert left_the_grid
    for name in ("lat", "lon"):
        numpy.testing.assert_array_equal(numpy.isnan(positions[name]), numpy.isnan(expected[name]))
        assert numpy.nanpercentile(abs(positions[name] - expected[name]), 99) < 1e-3
