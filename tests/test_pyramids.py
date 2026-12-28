# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import logging
import zlib
from pathlib import Path

import numpy
import pytest
import xarray
import zarr

from oceanbench.pyramids import builder
from oceanbench.pyramids.builder import build_pyramid, coarsen_by_two, tile_size
from oceanbench.pyramids.challenger_layers import viewer_layers
from oceanbench.pyramids.joining import join_pyramids

TEMPERATURE = "sea_water_potential_temperature"
SALINITY = "sea_water_salinity"


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch):
    monkeypatch.setattr(builder, "_TILE_SIZE", 16)


def _layers(start_count: int = 2, cell_degrees: float = 0.25, latitude_count: int = 64) -> xarray.Dataset:
    generator = numpy.random.default_rng(1234)
    shape = (start_count, 2, latitude_count, 64)
    values = {TEMPERATURE: generator.normal(15.0, 5.0, shape), SALINITY: generator.normal(35.0, 1.0, shape)}
    for field in values.values():
        field[..., :6, :6] = numpy.nan
    return xarray.Dataset(
        {name: (("start_date", "lead_day", "latitude", "longitude"), field) for name, field in values.items()},
        coords={
            "start_date": numpy.datetime64("2024-01-03", "ns") + numpy.arange(start_count) * numpy.timedelta64(7, "D"),
            "lead_day": [1, 2],
            "latitude": numpy.arange(latitude_count) * cell_degrees - 8.0,
            "longitude": numpy.arange(64) * cell_degrees - 8.0,
        },
    )


def _build(layers: xarray.Dataset, directory: Path, **options) -> tuple[Path, dict]:
    store_path = directory / "model.zarr"
    build_pyramid(layers.chunk({"start_date": 1}), store_path, **options)
    return store_path, json.loads((directory / "model.viewer-manifest.json").read_text())


def test_the_levels_halve_the_grid_up_to_one_degree_and_keep_the_land(tmp_path):
    store_path, manifest = _build(_layers(), tmp_path)

    assert [(level["level"], level["latitude_size"]) for level in manifest["levels"]] == [(0, 64), (1, 32), (2, 16)]
    for level in range(3):
        assert numpy.isnan(xarray.open_zarr(store_path, group=f"level/{level}")[TEMPERATURE][0, 0, 0, 0])
    assert zarr.open_group(str(store_path), mode="r").attrs["attribution"].startswith("Generated using E.U. Copernicus")


def test_a_grid_of_one_degree_has_a_single_level(tmp_path):
    assert len(_build(_layers(cell_degrees=1.0), tmp_path)[1]["levels"]) == 1


def test_the_stored_values_are_the_forecast_within_half_a_step(tmp_path):
    layers = _layers()
    store_path, manifest = _build(layers, tmp_path)

    stored = xarray.open_zarr(store_path, group="level/0")
    for name in (TEMPERATURE, SALINITY):
        step = manifest["variables"][name]["scale_factor"]
        numpy.testing.assert_allclose(stored[name], layers[name], rtol=0, atol=0.501 * step)


@pytest.mark.parametrize(
    ("grid_size", "expected"), [(4320, 1080), (2160, 1080), (2041, 1021), (1440, 1440), (360, 360), (1537, 769)]
)
def test_tiles_divide_the_grid_evenly(monkeypatch, grid_size, expected):
    monkeypatch.setattr(builder, "_TILE_SIZE", 1024)
    assert tile_size(grid_size) == expected


def test_tiles_are_stored_as_differences(tmp_path):
    store_path, _ = _build(_layers(), tmp_path)

    differences = numpy.frombuffer(zlib.decompress((store_path / f"level/0/{SALINITY}/0.0.0.0").read_bytes()), "<u2")

    values = zarr.open_group(str(store_path), mode="r")[f"level/0/{SALINITY}"][0, 0, :16, :16]
    numpy.testing.assert_array_equal(numpy.cumsum(differences, dtype="uint16").reshape(16, 16), values)


def test_a_value_out_of_the_stored_range_is_stored_as_its_bound_with_a_warning(tmp_path, caplog):
    layers = _layers()
    layers[TEMPERATURE][0, 0, 10, 10] = 1.0e4

    with caplog.at_level(logging.WARNING, logger="oceanbench.pyramids.builder"):
        store_path, _ = _build(layers, tmp_path)

    assert float(xarray.open_zarr(store_path, group="level/0")[TEMPERATURE].max()) == pytest.approx(50.0)
    assert "it is stored within [-10.0, 50.0]" in caplog.text


def test_a_layer_without_finite_values_is_rejected(tmp_path):
    layers = _layers()
    layers[SALINITY][:] = numpy.nan
    with pytest.raises(ValueError, match=f"{SALINITY}.*no finite value"):
        _build(layers, tmp_path)


def test_the_manifest_lists_the_lead_days_of_a_constant_dataset(tmp_path):
    manifest = _build(_layers().isel(lead_day=[0]), tmp_path, constant_lead_days=[1, 2, 3])[1]
    assert (manifest["lead_days"], manifest["constant_lead_days"]) == ([1], [1, 2, 3])


def test_coarse_cells_are_the_mean_of_their_sea_cells_and_an_odd_grid_stays_regular():
    layers = _layers(latitude_count=17)
    coarse = coarsen_by_two(layers)

    block = layers[TEMPERATURE][0, 0, 4:6, 6:8]
    assert float(coarse[TEMPERATURE][0, 0, 2, 3]) == pytest.approx(float(block.mean()))
    numpy.testing.assert_allclose(coarse["latitude"], -7.875 + 0.5 * numpy.arange(9))


def test_an_irregular_grid_is_rejected():
    layers = _layers()
    with pytest.raises(ValueError, match="regular grid"):
        coarsen_by_two(layers.assign_coords(latitude=layers["latitude"] ** 3))


def _files(directory: Path) -> dict[str, bytes]:
    return {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def test_joined_maps_equal_the_maps_of_all_the_starts(tmp_path):
    layers = _layers(start_count=11)
    parts = [(0, 4), (4, 8), (8, 11)]
    for first, last in parts:
        _build(layers.isel(start_date=slice(first, last)), tmp_path / f"part-{first}")
    first_part = _files(tmp_path / "part-0")
    _build(layers, tmp_path / "whole")
    (tmp_path / "joined").mkdir()

    join_pyramids([tmp_path / f"part-{first}/model.zarr" for first, _ in parts], tmp_path / "joined/model.zarr")

    assert _files(tmp_path / "joined") == _files(tmp_path / "whole")
    assert _files(tmp_path / "part-0") == first_part


def test_maps_on_different_grids_are_not_joined(tmp_path):
    layers = _layers()
    first, _ = _build(layers, tmp_path / "first")
    second, _ = _build(layers.assign_coords(latitude=layers["latitude"] + 1), tmp_path / "second")
    with pytest.raises(ValueError, match="differ"):
        join_pyramids([first, second], tmp_path / "joined.zarr")


def test_the_deep_layers_are_the_nearest_model_levels_without_interpolation():
    depths = [0.5, 92.3, 210.0, 317.5]
    dimensions = ("first_day_datetime", "lead_day_index", "depth", "latitude", "longitude")
    temperature = numpy.broadcast_to(numpy.array(depths).reshape(1, 1, 4, 1, 1), (1, 2, 4, 3, 3))
    coordinates = ([numpy.datetime64("2024-01-03", "ns")], [0, 1], depths, numpy.arange(3.0), numpy.arange(3.0))
    challenger = xarray.Dataset(
        {TEMPERATURE: (dimensions, temperature, {"units": "degrees_C"})},
        coords=dict(zip(dimensions, coordinates, strict=True)),
    )

    layers = viewer_layers(challenger)

    # No level lies within one metre of 222 m, so this layer is left out.
    assert list(layers) == [TEMPERATURE, f"{TEMPERATURE}_92m", f"{TEMPERATURE}_318m"]
    assert layers[f"{TEMPERATURE}_92m"].attrs == {"units": "°C", "level_depth": 92.3}
    assert (layers[f"{TEMPERATURE}_318m"] == 317.5).all()
    assert layers["lead_day"].values.tolist() == [1, 2]


def test_the_currents_have_the_map_at_15_metres_alone():
    dimensions = ("first_day_datetime", "lead_day_index", "depth", "latitude", "longitude")
    names = [f"{direction}_sea_water_velocity" for direction in ("eastward", "northward")]
    field = numpy.array([1.0, 0.0]).reshape(1, 1, 2, 1, 1)
    coordinates = ([numpy.datetime64("2024-01-03", "ns")], [0], [10.0, 20.0], [0.0], [0.0])
    challenger = xarray.Dataset(
        {name: (dimensions, field) for name in names}, coords=dict(zip(dimensions, coordinates, strict=True))
    )

    layers = viewer_layers(challenger)

    assert list(layers) == [f"{name}_15m" for name in names]
    assert (layers[f"{names[0]}_15m"] == 0.5).all()
