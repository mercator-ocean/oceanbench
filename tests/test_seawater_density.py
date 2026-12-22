# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import dask.array
import numpy
import xarray

from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.mixed_layer_depth import _compute_absolute_salinity, _compute_potential_density
from oceanbench.core.seawater_density import potential_density


def _field(values: numpy.ndarray) -> xarray.DataArray:
    depths = numpy.array([0.494, 47.37, 222.5, 541.1])
    coordinates = {
        Dimension.DEPTH.key(): depths,
        Dimension.LATITUDE.key(): numpy.arange(-80, 90, 1.0),
        Dimension.LONGITUDE.key(): numpy.arange(-180, 180, 1.0),
    }
    shape = [len(coordinate) for coordinate in coordinates.values()]
    data = dask.array.from_array(values.reshape(shape).astype("f4"), chunks=(1, -1, -1))
    return xarray.DataArray(data, coords=coordinates, dims=list(coordinates))


def test_potential_density_is_the_one_of_gsw():
    point_count = 4 * 170 * 360
    random = numpy.random.default_rng(0)
    salinity = _field(random.uniform(-1, 41, point_count))
    temperature = _field(random.uniform(-2, 32, point_count))

    absolute_salinity = _compute_absolute_salinity(
        salinity,
        salinity[Dimension.DEPTH.key()],
        salinity[Dimension.LONGITUDE.key()],
        salinity[Dimension.LATITUDE.key()],
    )
    expected = _compute_potential_density(absolute_salinity, temperature)

    numpy.testing.assert_allclose(potential_density(salinity, temperature), expected, rtol=0, atol=2e-5)
