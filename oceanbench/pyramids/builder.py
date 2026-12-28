# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Write the maps of one model as zarr v2 tiles, at the resolution of the model and at coarser levels."""

import json
import logging
import math
from pathlib import Path

import dask
import numcodecs
import numpy
import xarray
import zarr

from oceanbench.core.dataset_utils import Dimension, Variable

START_DATE_DIMENSION = "start_date"
LEAD_DAY_DIMENSION = "lead_day"
_LATITUDE = Dimension.LATITUDE.key()
_LONGITUDE = Dimension.LONGITUDE.key()
# The lowest and highest stored value of each variable and the step between two stored values. They are the same for
# all models and starts, so starts written apart can be joined. The steps are finer than a map shows.
STORED_VALUES = {
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): (-10.0, 10.0, 0.001),
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (-10.0, 50.0, 0.01),
    Variable.SEA_WATER_SALINITY.key(): (-5.0, 50.0, 0.005),
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(): (-5.0, 5.0, 0.002),
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): (-5.0, 5.0, 0.002),
}
_MISSING_VALUE = 65535
# A tile of about 1024 x 1024 cells is under 1 MB, one quick request for a browser.
_TILE_SIZE = 1024
_COARSEST_CELL_DEGREES = 1.0
# Browsers read zlib without a library. Neighbouring cells are close, so their differences take less space.
_COMPRESSOR = numcodecs.Zlib(level=6)
_FILTERS = [numcodecs.Delta(dtype="<u2")]
_ATTRIBUTION = {
    "attribution": (
        "Generated using E.U. Copernicus Marine Service Information; "
        "https://doi.org/10.48670/moi-00021 ; https://doi.org/10.48670/moi-00016"
    ),
    "disclaimer": (
        "This is an OceanBench-generated derived product and is not the authoritative "
        "Copernicus Marine product. The E.U. Copernicus Marine Service Information is "
        "provided without any warranty, express or implied, including the warranties of "
        "merchantability and fitness for a particular purpose. Neither the European Union, "
        "Mercator Ocean International nor OceanBench is liable for any consequence stemming "
        "from the use of this derived product."
    ),
    "source_products": {
        "GLORYS12": "GLOBAL_MULTIYEAR_PHY_001_030",
        "GLO12": "GLOBAL_ANALYSISFORECAST_PHY_001_024",
    },
    "derived_product": "OceanBench-generated",
}

_logger = logging.getLogger(__name__)


def variable_of_layer(layer_name: str) -> str:
    return next(variable for variable in STORED_VALUES if layer_name.startswith(variable))


def manifest_path_of(store_path: Path) -> Path:
    return store_path.with_suffix(".viewer-manifest.json")


def write_manifest(store_path: Path, manifest: dict) -> None:
    manifest_path_of(store_path).write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")


def _check_values(layers: xarray.Dataset) -> None:
    lowest_values, highest_values = dask.compute(layers.min(), layers.max())
    for name in layers.data_vars:
        lowest, highest = float(lowest_values[name]), float(highest_values[name])
        if not numpy.isfinite([lowest, highest]).all():
            raise ValueError(f"Layer {name!r} has no finite value, or an infinite one")
        minimum, maximum, _ = STORED_VALUES[variable_of_layer(name)]
        if lowest < minimum or highest > maximum:
            _logger.warning(
                f"Layer {name!r} spans [{lowest:.6g}, {highest:.6g}], it is stored within [{minimum}, {maximum}]."
            )


def _clip_to_stored_values(layer: xarray.DataArray) -> xarray.DataArray:
    minimum, maximum, _ = STORED_VALUES[variable_of_layer(layer.name)]
    return layer.clip(minimum, maximum, keep_attrs=True)


def _coarse_coordinate(coordinate: numpy.ndarray, coarse_size: int) -> numpy.ndarray:
    step = float(coordinate[1] - coordinate[0])
    if not numpy.allclose(numpy.diff(coordinate), step, rtol=1e-3, atol=0.0):
        raise ValueError("The maps need a regular grid: the coordinate steps are not constant.")
    return float(coordinate[0]) + step / 2.0 + 2.0 * step * numpy.arange(coarse_size)


def coarsen_by_two(layers: xarray.Dataset) -> xarray.Dataset:
    """
    Mean of each 2 x 2 block of cells without the land.

    The last block of an odd grid is centred like the others, since the viewer places a level from its first
    coordinate and a constant step.
    """
    coarse = layers.coarsen({_LATITUDE: 2, _LONGITUDE: 2}, boundary="pad").mean(skipna=True)
    return coarse.assign_coords(
        {name: _coarse_coordinate(layers[name].values, coarse.sizes[name]) for name in (_LATITUDE, _LONGITUDE)}
    )


def _levels(layers: xarray.Dataset) -> list[xarray.Dataset]:
    """The layers on their own grid, then each time half as fine, up to cells of about one degree."""
    levels = [layers]
    cell_degrees = float(numpy.median(numpy.abs(numpy.diff(layers[_LATITUDE].values))))
    while cell_degrees < _COARSEST_CELL_DEGREES and min(levels[-1].sizes[_LATITUDE], levels[-1].sizes[_LONGITUDE]) >= 4:
        levels.append(coarsen_by_two(levels[-1]))
        cell_degrees *= 2.0
    return levels


def tile_size(grid_size: int) -> int:
    """Close to 1024 cells, chosen so that the last tile is about as large as the others."""
    return math.ceil(grid_size / max(1, round(grid_size / _TILE_SIZE)))


def _layer_encoding(layer_name: str) -> dict:
    minimum, _, step = STORED_VALUES[variable_of_layer(layer_name)]
    return {
        "dtype": "uint16",
        "scale_factor": step,
        "add_offset": minimum,
        "_FillValue": _MISSING_VALUE,
        "compressor": _COMPRESSOR,
        "filters": _FILTERS,
    }


def _write_level(level: xarray.Dataset, store_path: Path, level_index: int) -> None:
    grid_tiles = {name: tile_size(level.sizes[name]) for name in (_LATITUDE, _LONGITUDE)}
    encoding = {name: {"compressor": _COMPRESSOR} for name in level.coords}
    encoding |= {name: _layer_encoding(name) for name in level.data_vars}
    # Days since a fixed date, since xarray counts from the first start otherwise, and joined starts must agree.
    encoding[START_DATE_DIMENSION] |= {"units": "days since 1970-01-01", "dtype": "int64", "chunks": (1,)}
    level.chunk({START_DATE_DIMENSION: 1, LEAD_DAY_DIMENSION: 1} | grid_tiles).drop_encoding().to_zarr(
        store_path,
        group=f"level/{level_index}",
        mode="a" if level_index else "w",
        encoding=encoding,
        consolidated=False,
    )


def _manifest(levels: list[xarray.Dataset], constant_lead_days: list[int] | None) -> dict:
    layers = levels[0]
    manifest = {
        "levels": [
            {
                "level": index,
                "latitude_size": level.sizes[_LATITUDE],
                "longitude_size": level.sizes[_LONGITUDE],
            }
            for index, level in enumerate(levels)
        ],
        "bounds": {
            "minimum_latitude": float(layers[_LATITUDE].min()),
            "minimum_longitude": float(layers[_LONGITUDE].min()),
        },
        "variables": {
            name: {key: _layer_encoding(name)[key] for key in ("scale_factor", "add_offset")}
            for name in layers.data_vars
        },
        "start_dates": [numpy.datetime_as_string(value, unit="D") for value in layers[START_DATE_DIMENSION].values],
        "lead_days": layers[LEAD_DAY_DIMENSION].values.tolist(),
    }
    return manifest | ({"constant_lead_days": constant_lead_days} if constant_lead_days else {})


def build_pyramid(layers: xarray.Dataset, store_path: Path, constant_lead_days: list[int] | None = None) -> None:
    """
    Write the maps of ``layers`` to ``store_path`` and, beside it, the manifest the viewer starts from.

    ``layers`` has the dimensions ``(start_date, lead_day, latitude, longitude)`` and the names given by
    ``viewer_layers``. ``constant_lead_days`` lists the lead days that all show the only stored one.
    """
    _check_values(layers)
    levels = _levels(layers.map(_clip_to_stored_values))
    for level_index, level in enumerate(levels):
        _write_level(level, store_path, level_index)
    zarr.open_group(str(store_path), mode="a").attrs.update(_ATTRIBUTION)
    zarr.consolidate_metadata(str(store_path))
    write_manifest(store_path, _manifest(levels, constant_lead_days))
