# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from dataclasses import dataclass

import xarray

from oceanbench.core.dataset_utils import Variable

# Viewer fields are stored as uint16 with a per-variable scale and offset, land as an explicit fill value.
QUANTIZED_FILL_VALUE = 65535
# Every dataset and every start is stored with the same scale, so the starts of one dataset can be written
# apart and their chunks put together afterwards. Values outside of a range are stored as its bound.
STORED_VALUE_RANGES = {
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): (-10.0, 10.0),
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (-10.0, 50.0),
    Variable.SEA_WATER_SALINITY.key(): (-5.0, 50.0),
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(): (-5.0, 5.0),
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): (-5.0, 5.0),
}
# 1 mm, 0.01 °C, 0.001 PSU and 1 mm/s: finer than a map shows, and coarser steps compress better.
STORED_VALUE_STEPS = {
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): 0.001,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): 0.01,
    Variable.SEA_WATER_SALINITY.key(): 0.001,
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(): 0.001,
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): 0.001,
}


@dataclass(frozen=True)
class Quantization:
    """uint16 encoding of one variable: ``value = stored * scale_factor + add_offset``."""

    scale_factor: float
    add_offset: float
    fill_value: int = QUANTIZED_FILL_VALUE

    @property
    def quantization_step(self) -> float:
        """Largest possible round-trip error is half of this; the test bound is this."""
        return self.scale_factor


def variable_quantization(standard_name: str) -> Quantization:
    """The uint16 quantization of a variable, a fixed step from the lower bound of its stored value range."""
    return Quantization(
        scale_factor=STORED_VALUE_STEPS[standard_name], add_offset=STORED_VALUE_RANGES[standard_name][0]
    )


def clip_to_stored_range(values: xarray.DataArray, standard_name: str) -> xarray.DataArray:
    """The values with those outside of the stored range replaced by its bounds, since uint16 would wrap them."""
    minimum_value, maximum_value = STORED_VALUE_RANGES[standard_name]
    return values.clip(minimum_value, maximum_value, keep_attrs=True)


def zarr_encoding(quantization: Quantization, compressor: object) -> dict:
    """CF encoding that makes xarray write the variable as quantized uint16.

    xarray stores ``round((value - add_offset) / scale_factor)`` as ``uint16`` and
    maps NaN to ``_FillValue``; reading back with default decoding reverses it. The
    zarr chunk shape is adopted from the (already tiled) dask array, so no explicit
    ``chunks`` is set here.
    """
    return {
        "dtype": "uint16",
        "scale_factor": quantization.scale_factor,
        "add_offset": quantization.add_offset,
        "_FillValue": quantization.fill_value,
        "compressor": compressor,
    }
