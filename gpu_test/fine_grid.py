# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
A synthetic evaluation at 1/36 degree: each point of the 1/12 degree fields becomes 3 x 3 points.

No forecast or reference of OceanBench is on a 1/36 degree grid. The scores must stay close to the 1/12 degree ones.
"""

import numpy
import xarray

from oceanbench.core import classIV_support, gpu_evaluation, metrics
from oceanbench.core.arrays import on_gpu

FINE_LATITUDES = numpy.linspace(-80, 90, 3 * 2041)
FINE_LONGITUDES = -180 + numpy.arange(3 * 4320) / 36


def _names(dataset: xarray.Dataset | xarray.DataArray) -> tuple[str, str]:
    return ("latitude", "longitude") if "latitude" in dataset.dims else ("lat", "lon")


def _is_fine(dataset: xarray.Dataset) -> bool:
    return dataset.sizes[_names(dataset)[0]] == FINE_LATITUDES.size


def _repeated(block):
    return numpy.repeat(numpy.repeat(block, 3, axis=-2), 3, axis=-1)


def _fine_variable(variable: xarray.DataArray, names: tuple[str, str]) -> xarray.DataArray:
    if not set(names) <= set(variable.dims):
        return variable
    variable = variable.transpose(..., *names)
    if variable.chunks is None:
        data = _repeated(variable.data)
    else:
        chunks = (
            *variable.data.chunks[:-2],
            *(tuple(3 * size for size in sizes) for sizes in variable.data.chunks[-2:]),
        )
        data = variable.data.map_blocks(_repeated, chunks=chunks, dtype=variable.dtype, meta=variable.data._meta)
    others = {name: values for name, values in variable.coords.items() if not set(names) & set(values.dims)}
    return xarray.DataArray(data, dims=variable.dims, coords=others, attrs=variable.attrs)


def fine(dataset: xarray.Dataset) -> xarray.Dataset:
    names = _names(dataset)
    return dataset.map(_fine_variable, names=names, keep_attrs=True).assign_coords(
        {
            names[0]: (names[0], FINE_LATITUDES, dataset[names[0]].attrs),
            names[1]: (names[1], FINE_LONGITUDES, dataset[names[1]].attrs),
        }
    )


def coarse(dataset: xarray.Dataset) -> xarray.Dataset:
    names = _names(dataset)
    return dataset.isel({name: slice(1, None, 3) for name in names}).assign_coords(
        {names[0]: numpy.linspace(-80, 90, 2041), names[1]: -180 + numpy.arange(4320) / 12}
    )


def _fine_reference(reference_dataset_of):
    def fine_reference(challenger_dataset):
        if not _is_fine(challenger_dataset):
            return reference_dataset_of(challenger_dataset)
        return fine(reference_dataset_of(coarse(challenger_dataset)))

    fine_reference.__name__ = reference_dataset_of.__name__
    return fine_reference


def use_fine_grid() -> None:
    parts = metrics._GRIDDED_METRIC_ARGUMENTS_AND_REFERENCES
    wrapped = {reference: _fine_reference(reference) for _, reference in parts.values()}
    for name, (arguments_of, reference) in list(parts.items()):
        parts[name] = (arguments_of, wrapped[reference])
    metrics.glorys_reanalysis_dataset = _fine_reference(metrics.glorys_reanalysis_dataset)
    metrics.glo12_analysis_dataset = _fine_reference(metrics.glo12_analysis_dataset)
    load_mean_dynamic_topography = classIV_support.load_mean_dynamic_topography
    classIV_support.get_dataset_resolution = lambda _dataset: "twelfth_degree"
    classIV_support.load_mean_dynamic_topography = lambda resolution: fine(
        load_mean_dynamic_topography(resolution).to_dataset(name="height")
    )["height"]
    metric_tables_on_gpu = gpu_evaluation.metric_tables_on_gpu
    gpu_evaluation.metric_tables_on_gpu = lambda dataset, region: metric_tables_on_gpu(fine(on_gpu(dataset)), region)
