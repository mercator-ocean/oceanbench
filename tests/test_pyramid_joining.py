# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from pathlib import Path

import numpy
import pytest
import xarray

from oceanbench.pyramids.builder import LEAD_DAY_DIMENSION, START_DATE_DIMENSION, VariableSpec, build_pyramid
from oceanbench.pyramids.joining import join_pyramids, join_stores

_SPECS = {"sea_water_salinity": VariableSpec("sea_water_salinity", "surface", "PSU", "haline")}


def _layers() -> xarray.Dataset:
    values = numpy.random.default_rng(5).normal(35.0, 1.0, size=(11, 2, 32, 40))
    values[..., :6, :6] = numpy.nan
    return xarray.Dataset(
        {"sea_water_salinity": ((START_DATE_DIMENSION, LEAD_DAY_DIMENSION, "latitude", "longitude"), values)},
        coords={
            START_DATE_DIMENSION: numpy.arange("2024-01-03", "2024-03-20", 7, dtype="datetime64[D]").astype(
                "datetime64[ns]"
            ),
            LEAD_DAY_DIMENSION: [1, 2],
            "latitude": numpy.arange(32) * 0.25,
            "longitude": numpy.arange(40) * 0.25,
        },
    ).chunk({START_DATE_DIMENSION: 1})


def _build(layers: xarray.Dataset, directory: Path) -> Path:
    output_path = directory / "synthetic.zarr"
    build_pyramid(layers, _SPECS, output_path=str(output_path), dataset_slug="synthetic", year=2024, tile_size=16)
    return output_path


def _contents(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()
    }


def _manifest_without_provenance(store_path: Path) -> dict:
    manifest = json.loads(store_path.with_name("synthetic.viewer-manifest.json").read_text(encoding="utf-8"))
    return {key: value for key, value in manifest.items() if key != "provenance"}


def test_joined_pyramids_equal_the_pyramid_of_all_the_starts(tmp_path):
    layers = _layers()
    whole = _build(layers, tmp_path / "whole")
    parts = [
        _build(layers.isel({START_DATE_DIMENSION: slice(first, last)}), tmp_path / f"part-{first}")
        for first, last in ((0, 4), (4, 8), (8, 11))
    ]

    joined = tmp_path / "joined" / "synthetic.zarr"
    join_pyramids(parts, joined)

    assert _contents(joined) == _contents(whole)
    assert _manifest_without_provenance(joined) == _manifest_without_provenance(whole)
    xarray.testing.assert_identical(
        xarray.open_zarr(joined, group="level/1").load(), xarray.open_zarr(whole, group="level/1").load()
    )


def test_stores_on_different_grids_are_rejected(tmp_path):
    layers = _layers()
    first = _build(layers.isel({START_DATE_DIMENSION: slice(0, 4)}), tmp_path / "first")
    shifted = layers.isel({START_DATE_DIMENSION: slice(4, 8)}).assign_coords(latitude=layers["latitude"] + 1)
    second = _build(shifted, tmp_path / "second")

    with pytest.raises(ValueError, match="differ"):
        join_stores([first, second], tmp_path / "joined.zarr")
