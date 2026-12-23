# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Potential density at the surface (TEOS-10) for NumPy and CuPy arrays.

The gsw package computes on the CPU only. The polynomials and their numbers are those of the gsw functions
CT_from_pt and sigma0. The salinity anomaly still comes from gsw, once for each grid.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial, reduce

import gsw
import numpy
import xarray

from oceanbench.core.arrays import is_on_gpu, on_gpu
from oceanbench.core.dataset_utils import Dimension

_SALINITY_SCALE = 0.0248826675584615
_SALINITY_OFFSET = 5.971840214030754e-1
_TEMPERATURE_SCALE = 0.025
_HEAT_CAPACITY = 3991.86795711963
_REFERENCE_DENSITY = 1000.0
_REFERENCE_SALINITY = 35.16504
_REFERENCE_SALINITY_RATIO = _REFERENCE_SALINITY / 35.0
_PRACTICAL_ANOMALY_RATIO = 0.35
_ATLAS_CELL_DEGREES = 4
_CENTRAL_AMERICA = 260, 292

# One row for each power of the square root of the scaled salinity, one column for each power of the temperature.
_POTENTIAL_ENTHALPY = (
    (
        61.01362420681071,
        168776.46138048015,
        -2735.2785605119625,
        2574.2164453821433,
        -1536.6644434977543,
        545.7340497931629,
        -50.91091728474331,
        -18.30489878927802,
    ),
    (0.0,),
    (
        268.5520265845071,
        -12019.028203559312,
        3734.858026725145,
        -2046.7671145057618,
        465.28655623826234,
        -0.6370820302376359,
        -10.650848542359153,
    ),
    (937.2099110620707, 588.1802812170108, 248.39476522971285, -3.871557904936333, -2.6268019854268356),
    (
        -1687.914374187449,
        936.3206544460336,
        -942.7827304544439,
        369.4389437509002,
        -33.83664947895248,
        -9.987880382780322,
    ),
    (246.9598888781377,),
    (123.59576582457964,),
    (-48.5891069025409,),
)

# One row for each power of the temperature, one column for each power of the square root of the shifted salinity.
_SPECIFIC_VOLUME = (
    (
        1.0769995862e-3,
        -3.1038981976e-4,
        6.6928067038e-4,
        -8.5047933937e-4,
        5.8086069943e-4,
        -2.1092370507e-4,
        3.1932457305e-5,
    ),
    (
        -1.5649734675e-5,
        3.5009599764e-5,
        -4.3592678561e-5,
        3.4532461828e-5,
        -1.1959409788e-5,
        1.3864594581e-6,
    ),
    (2.7762106484e-5, -3.7435842344e-5, 3.5907822760e-5, -1.8698584187e-5, 3.8595339244e-6),
    (-1.6521159259e-5, 2.4141479483e-5, -1.4353633048e-5, 2.2863324556e-6),
    (6.9111322702e-6, -8.7595873154e-6, 4.3703680598e-6),
    (-8.0539615540e-7, -3.3052758900e-7),
    (2.0543094268e-7,),
)


def _polynomial(coefficients, variable):
    return reduce(lambda total, coefficient: total * variable + coefficient, reversed(coefficients))


def _polynomial_of_two_variables(coefficients, row_variable, column_variable):
    return _polynomial([_polynomial(row, column_variable) for row in coefficients], row_variable)


def _density_formula(array_module, *fields):
    practical_salinity, salinity_anomaly, salinity_offset, temperature = (field.astype("f8") for field in fields)
    baltic_anomaly = -salinity_offset / _REFERENCE_SALINITY
    anomaly = array_module.where(salinity_offset > 0, baltic_anomaly, salinity_anomaly)
    absolute_salinity = practical_salinity * _REFERENCE_SALINITY_RATIO * (1 + anomaly) + salinity_offset
    scaled_salinity = _SALINITY_SCALE * array_module.maximum(absolute_salinity, 0.0)
    scaled_enthalpy = _polynomial_of_two_variables(
        _POTENTIAL_ENTHALPY, array_module.sqrt(scaled_salinity), temperature * _TEMPERATURE_SCALE
    )
    specific_volume = _polynomial_of_two_variables(
        _SPECIFIC_VOLUME,
        scaled_enthalpy / _HEAT_CAPACITY * _TEMPERATURE_SCALE,
        array_module.sqrt(scaled_salinity + _SALINITY_OFFSET),
    )
    return 1.0 / specific_volume - _REFERENCE_DENSITY


@lru_cache(maxsize=1)
def _density_formula_on_gpu():
    import cupy

    return cupy.fuse(kernel_name="potential_density")(partial(_density_formula, cupy))


def _salinity_offset(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> numpy.ndarray:
    """Absolute salinity of fresh water, zero outside the Baltic Sea."""
    return gsw.SA_from_SP(0.0, 0.0, longitudes, latitudes[:, None])


def _salinity_anomaly(depth: float, latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> numpy.ndarray:
    """Relative difference between the absolute and the reference salinity, the Baltic Sea aside."""
    ratio = gsw.Fdelta(gsw.p_from_z(-depth, latitudes)[:, None], longitudes, latitudes[:, None])
    return ratio / (1 + _PRACTICAL_ANOMALY_RATIO + _PRACTICAL_ANOMALY_RATIO * ratio)


def _longitudes_to_sample(longitudes: numpy.ndarray) -> numpy.ndarray:
    """gsw interpolates its atlas linearly in each cell of 4 degrees, except on both sides of Central America."""
    cells = numpy.floor(longitudes % 360 / _ATLAS_CELL_DEGREES)
    is_new_cell = cells[1:] != cells[:-1]
    is_american = (longitudes % 360 >= _CENTRAL_AMERICA[0]) & (longitudes % 360 <= _CENTRAL_AMERICA[1])
    is_first_or_last = numpy.append(True, is_new_cell) | numpy.append(is_new_cell, True)
    return numpy.flatnonzero(is_first_or_last | is_american)


@lru_cache(maxsize=256)
def _salinity_fields(depths: tuple, latitudes: bytes, longitudes: bytes, is_on_gpu: bool) -> tuple:
    """The salinity anomalies at some longitudes, how to interpolate them, and the salinity offset of one grid."""
    grid_latitudes, grid_longitudes = numpy.frombuffer(latitudes), numpy.frombuffer(longitudes)
    sampled = _longitudes_to_sample(grid_longitudes)
    with ThreadPoolExecutor() as threads:
        anomaly = partial(_salinity_anomaly, latitudes=grid_latitudes, longitudes=grid_longitudes[sampled])
        anomalies = numpy.stack(list(threads.map(anomaly, depths))).astype("f4")
    right = numpy.searchsorted(sampled, numpy.arange(grid_longitudes.size)).clip(1)
    first, last = grid_longitudes[sampled[right - 1]], grid_longitudes[sampled[right]]
    offset = _salinity_offset(grid_latitudes, grid_longitudes).astype("f4")
    weight = ((grid_longitudes - first) / (last - first)).astype("f4")
    fields = anomalies, right, weight, offset
    return tuple(map(on_gpu, fields)) if is_on_gpu else fields


def potential_density(practical_salinity: xarray.DataArray, temperature: xarray.DataArray) -> xarray.DataArray:
    """Same values as gsw.sigma0 after gsw.SA_from_SP and gsw.CT_from_pt, where the fields are, CPU or GPU."""
    grid_dimensions = [Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
    depths, latitudes, longitudes = (practical_salinity[name].values.astype("f8") for name in grid_dimensions)
    is_salinity_on_gpu = is_on_gpu(practical_salinity)
    sampled_anomalies, right, weight, salinity_offset = _salinity_fields(
        tuple(depths.tolist()), latitudes.tobytes(), longitudes.tobytes(), is_salinity_on_gpu
    )
    salinity_anomalies = sampled_anomalies[..., right - 1] * (1 - weight) + sampled_anomalies[..., right] * weight
    return xarray.apply_ufunc(
        _density_formula_on_gpu() if is_salinity_on_gpu else partial(_density_formula, numpy),
        practical_salinity,
        xarray.DataArray(salinity_anomalies, dims=grid_dimensions),
        xarray.DataArray(salinity_offset, dims=grid_dimensions[1:]),
        temperature,
    )
