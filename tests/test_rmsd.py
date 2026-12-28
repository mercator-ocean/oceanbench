# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest
import xarray

from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.ocean_mask import OCEAN_MASK_DEPTHS, OCEAN_MASK_STANDARD_DEPTHS
from oceanbench.core import rmsd as rmsd_module
from oceanbench.core.metrics import _reference_at_challenger_depths
from oceanbench.core.rmsd import (
    MISSING_FRACTION_COLUMN,
    DEPTH_LABELS,
    _ocean_mask_on_challenger_grid,
    _mean_over_starts,
    _rmsd_by_start,
    _snap_reference_spatial_coordinates_to_challenger,
    rmsd,
)


def _dataset_with_spatial_coordinates(
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
    values: numpy.ndarray,
) -> xarray.Dataset:
    variable_key = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
    return xarray.Dataset(
        {
            variable_key: (
                [
                    Dimension.FIRST_DAY_DATETIME.key(),
                    Dimension.LEAD_DAY_INDEX.key(),
                    Dimension.LATITUDE.key(),
                    Dimension.LONGITUDE.key(),
                ],
                values,
            )
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03"], dtype="datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): [0],
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def _all_wet_mask(dataset: xarray.Dataset) -> xarray.DataArray:
    depths = (
        dataset[Dimension.DEPTH.key()].values if Dimension.DEPTH.key() in dataset.dims else list(DEPTH_LABELS.values())
    )
    latitudes = dataset[Dimension.LATITUDE.key()].values
    longitudes = dataset[Dimension.LONGITUDE.key()].values
    return xarray.DataArray(
        numpy.ones((len(depths), len(latitudes), len(longitudes)), dtype=bool),
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): depths,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def _rmsd(
    challenger_dataset: xarray.Dataset, reference_dataset: xarray.Dataset, ocean_mask: xarray.DataArray
) -> xarray.Dataset:
    return _mean_over_starts(_rmsd_by_start(challenger_dataset, reference_dataset, ocean_mask))
def test_reference_at_challenger_depths_deduplicates_nearest_reference_levels() -> None:
    reference = xarray.Dataset(coords={Dimension.DEPTH.key(): [0.5, 50.0, 100.0]})
    challenger = xarray.Dataset(coords={Dimension.DEPTH.key(): [0.5, 1.0, 49.0, 50.0, 51.0, 100.0]})

    selected = _reference_at_challenger_depths(reference, challenger)

    numpy.testing.assert_array_equal(selected[Dimension.DEPTH.key()], [0.5, 50.0, 100.0])


def test_rmsd_uses_area_weights_without_land_in_denominator() -> None:
    variable_key = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
    values = numpy.array(
        [
            [
                [
                    [1.0, numpy.nan],
                    [3.0, 5.0],
                ]
            ],
            [
                [
                    [2.0, 4.0],
                    [numpy.nan, 6.0],
                ]
            ],
        ]
    )
    coordinates = {
        Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]"),
        Dimension.LEAD_DAY_INDEX.key(): [0],
        Dimension.LATITUDE.key(): [0.0, 60.0],
        Dimension.LONGITUDE.key(): [10.0, 11.0],
    }
    challenger_dataset = xarray.Dataset(
        {
            variable_key: (
                [
                    Dimension.FIRST_DAY_DATETIME.key(),
                    Dimension.LEAD_DAY_INDEX.key(),
                    Dimension.LATITUDE.key(),
                    Dimension.LONGITUDE.key(),
                ],
                values,
            )
        },
        coords=coordinates,
    )
    reference_dataset = xarray.zeros_like(challenger_dataset)

    rmsd_dataset = _rmsd(challenger_dataset, reference_dataset, _all_wet_mask(challenger_dataset))

    expected_first_day_rmsd = numpy.sqrt((1.0**2 * 1.0 + 3.0**2 * 0.5 + 5.0**2 * 0.5) / (1.0 + 0.5 + 0.5))
    expected_second_day_rmsd = numpy.sqrt((2.0**2 * 1.0 + 4.0**2 * 1.0 + 6.0**2 * 0.5) / (1.0 + 1.0 + 0.5))
    expected_rmsd = (expected_first_day_rmsd + expected_second_day_rmsd) / 2.0
    naive_land_weighted_rmsd = numpy.sqrt((1.0**2 * 1.0 + 3.0**2 * 0.5 + 5.0**2 * 0.5) / (1.0 + 1.0 + 0.5 + 0.5))
    actual_rmsd = float(rmsd_dataset[variable_key].sel({Dimension.LEAD_DAY_INDEX.key(): 0}))

    assert numpy.isclose(actual_rmsd, expected_rmsd)
    assert not numpy.isclose(actual_rmsd, naive_land_weighted_rmsd)


def test_rmsd_snaps_nearly_matching_spatial_coordinates_before_xarray_alignment() -> None:
    variable_key = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
    challenger_latitudes = numpy.array([0.0, 1.00001, 2.0], dtype=numpy.float32)
    reference_latitudes = numpy.array([0.0, 1.0, 2.0], dtype=numpy.float32)
    challenger_values = numpy.array(
        [
            [
                [
                    [1.0, 10.0, 2.0],
                    [100.0, 200.0, 300.0],
                    [3.0, 400.0, 4.0],
                ]
            ]
        ]
    )
    challenger_dataset = _dataset_with_spatial_coordinates(
        latitudes=challenger_latitudes,
        longitudes=numpy.array([10.0, 11.00001, 12.0], dtype=numpy.float32),
        values=challenger_values,
    )
    reference_dataset = _dataset_with_spatial_coordinates(
        latitudes=reference_latitudes,
        longitudes=numpy.array([10.0, 11.0, 12.0], dtype=numpy.float32),
        values=numpy.zeros_like(challenger_values),
    )

    rmsd_dataset = _rmsd(
        challenger_dataset,
        _snap_reference_spatial_coordinates_to_challenger(challenger_dataset, reference_dataset),
        _all_wet_mask(challenger_dataset),
    )

    latitude_weights = numpy.cos(numpy.deg2rad(challenger_latitudes))[:, numpy.newaxis]
    expected_rmsd = numpy.sqrt(
        numpy.sum(challenger_values[0, 0] ** 2 * latitude_weights)
        / numpy.sum(numpy.ones_like(challenger_values[0, 0]) * latitude_weights)
    )
    exactly_matching_values = challenger_values[0, 0][[0, 2]][:, [0, 2]]
    exactly_matching_latitude_weights = numpy.cos(numpy.deg2rad(reference_latitudes[[0, 2]]))[:, numpy.newaxis]
    unsnapped_rmsd = numpy.sqrt(
        numpy.sum(exactly_matching_values**2 * exactly_matching_latitude_weights)
        / numpy.sum(numpy.ones_like(exactly_matching_values) * exactly_matching_latitude_weights)
    )
    actual_rmsd = float(rmsd_dataset[variable_key].sel({Dimension.LEAD_DAY_INDEX.key(): 0}))

    assert numpy.isclose(actual_rmsd, expected_rmsd)
    assert not numpy.isclose(actual_rmsd, unsnapped_rmsd)


def test_rmsd_snaps_reference_to_challenger_when_challenger_has_one_extra_coordinate() -> None:
    variable_key = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
    matched_challenger_latitudes = numpy.linspace(-50.0, 50.0, 1000, dtype=numpy.float32)
    challenger_latitudes = numpy.concatenate(
        [
            matched_challenger_latitudes,
            numpy.array([51.0], dtype=numpy.float32),
        ]
    )
    challenger_longitudes = numpy.array([10.0, 20.0], dtype=numpy.float32)
    reference_latitudes = matched_challenger_latitudes + numpy.float32(1e-5)
    reference_longitudes = challenger_longitudes + numpy.float32(1e-5)
    challenger_values = numpy.arange(challenger_latitudes.size * challenger_longitudes.size, dtype=float).reshape(
        1,
        1,
        challenger_latitudes.size,
        challenger_longitudes.size,
    )
    challenger_dataset = _dataset_with_spatial_coordinates(
        latitudes=challenger_latitudes,
        longitudes=challenger_longitudes,
        values=challenger_values,
    )
    reference_dataset = _dataset_with_spatial_coordinates(
        latitudes=reference_latitudes,
        longitudes=reference_longitudes,
        values=numpy.zeros((1, 1, reference_latitudes.size, reference_longitudes.size)),
    )

    rmsd_dataset = _rmsd(
        challenger_dataset,
        _snap_reference_spatial_coordinates_to_challenger(challenger_dataset, reference_dataset),
        _all_wet_mask(challenger_dataset),
    )

    latitude_weights = numpy.cos(numpy.deg2rad(matched_challenger_latitudes))[:, numpy.newaxis]
    matched_challenger_values = challenger_values[0, 0, : matched_challenger_latitudes.size]
    expected_rmsd = numpy.sqrt(
        numpy.sum(matched_challenger_values**2 * latitude_weights)
        / numpy.sum(numpy.ones_like(matched_challenger_values) * latitude_weights)
    )
    unsnapped_squared_error = (challenger_dataset - reference_dataset) ** 2
    actual_rmsd = float(rmsd_dataset[variable_key].sel({Dimension.LEAD_DAY_INDEX.key(): 0}))

    assert unsnapped_squared_error.sizes[Dimension.LATITUDE.key()] == 0
    assert unsnapped_squared_error.sizes[Dimension.LONGITUDE.key()] == 0
    assert numpy.isclose(actual_rmsd, expected_rmsd)


def test_rmsd_raises_when_spatial_coordinate_alignment_is_ambiguous() -> None:
    challenger_dataset = _dataset_with_spatial_coordinates(
        latitudes=numpy.array([0.0, 0.00001], dtype=numpy.float32),
        longitudes=numpy.array([10.0], dtype=numpy.float32),
        values=numpy.zeros((1, 1, 2, 1), dtype=float),
    )
    reference_dataset = _dataset_with_spatial_coordinates(
        latitudes=numpy.array([0.0], dtype=numpy.float32),
        longitudes=numpy.array([10.0], dtype=numpy.float32),
        values=numpy.zeros((1, 1, 1, 1), dtype=float),
    )

    with pytest.raises(ValueError, match="latitude coordinates: multiple challenger coordinates match"):
        _snap_reference_spatial_coordinates_to_challenger(challenger_dataset, reference_dataset)


def test_rmsd_raises_when_too_much_spatial_grid_is_unmatched() -> None:
    challenger_latitudes = numpy.linspace(-50.0, 50.0, 1000, dtype=numpy.float32)
    challenger_longitudes = numpy.array([10.0, 20.0], dtype=numpy.float32)
    reference_latitudes = challenger_latitudes[:998] + numpy.float32(1e-5)
    challenger_dataset = _dataset_with_spatial_coordinates(
        latitudes=challenger_latitudes,
        longitudes=challenger_longitudes,
        values=numpy.zeros((1, 1, challenger_latitudes.size, challenger_longitudes.size), dtype=float),
    )
    reference_dataset = _dataset_with_spatial_coordinates(
        latitudes=reference_latitudes,
        longitudes=challenger_longitudes,
        values=numpy.zeros((1, 1, reference_latitudes.size, challenger_longitudes.size), dtype=float),
    )

    with pytest.raises(
        ValueError,
        match="matched 99.8000%.*required at least 99.9000%.*latitude=99.8000%.*longitude=100.0000%",
    ):
        _snap_reference_spatial_coordinates_to_challenger(challenger_dataset, reference_dataset)


def test_rmsd_takes_the_square_root_per_first_day_and_depth_before_averaging_over_first_days() -> None:
    variable_key = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    dimension_names = [
        Dimension.FIRST_DAY_DATETIME.key(),
        Dimension.LEAD_DAY_INDEX.key(),
        Dimension.DEPTH.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
    ]
    # Latitude weights are cos(0) = 1 and cos(60) = 0.5, so a column [a, b] has weighted mean square
    # (a^2 + b^2 / 2) / 1.5: [1, 5] -> 9, [2, 10] -> 36, [a, a] -> a^2.
    values = numpy.array(
        [
            [[[[1.0], [5.0]], [[1.0], [1.0]]], [[[2.0], [2.0]], [[2.0], [10.0]]]],
            [[[[2.0], [10.0]], [[1.0], [5.0]]], [[[4.0], [4.0]], [[6.0], [6.0]]]],
        ]
    )
    coordinates = {
        Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]"),
        Dimension.LEAD_DAY_INDEX.key(): [0, 1],
        Dimension.DEPTH.key(): [0.5, 50.0],
        Dimension.LATITUDE.key(): [0.0, 60.0],
        Dimension.LONGITUDE.key(): [10.0],
    }
    challenger_dataset = xarray.Dataset({variable_key: (dimension_names, values)}, coords=coordinates)

    rmsd_dataset = _rmsd(challenger_dataset, xarray.zeros_like(challenger_dataset), _all_wet_mask(challenger_dataset))

    numpy.testing.assert_allclose(
        rmsd_dataset[variable_key].transpose(Dimension.LEAD_DAY_INDEX.key(), Dimension.DEPTH.key()).values,
        [[(3.0 + 6.0) / 2, (1.0 + 3.0) / 2], [(2.0 + 4.0) / 2, (6.0 + 6.0) / 2]],
    )


MASK_TEST_LATITUDES = numpy.array([0.0, 30.0, 60.0])
MASK_TEST_LONGITUDES = numpy.array([10.0])


def _temperature_dataset(surface_values: list[float], deep_value: float) -> xarray.Dataset:
    variable_key = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    depths = OCEAN_MASK_STANDARD_DEPTHS
    values = numpy.full((1, 1, len(depths), len(MASK_TEST_LATITUDES), len(MASK_TEST_LONGITUDES)), deep_value)
    values[0, 0, 0, :, 0] = surface_values
    return xarray.Dataset(
        {
            variable_key: (
                [
                    Dimension.FIRST_DAY_DATETIME.key(),
                    Dimension.LEAD_DAY_INDEX.key(),
                    Dimension.DEPTH.key(),
                    Dimension.LATITUDE.key(),
                    Dimension.LONGITUDE.key(),
                ],
                values,
            )
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03"], dtype="datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): [0],
            Dimension.DEPTH.key(): depths,
            Dimension.LATITUDE.key(): MASK_TEST_LATITUDES,
            Dimension.LONGITUDE.key(): MASK_TEST_LONGITUDES,
        },
    )


def _surface_mask(dry_latitudes: list[float]) -> xarray.DataArray:
    values = numpy.ones(
        (len(OCEAN_MASK_DEPTHS), len(MASK_TEST_LATITUDES), len(MASK_TEST_LONGITUDES)),
        dtype=bool,
    )
    values[0, numpy.isin(MASK_TEST_LATITUDES, dry_latitudes), :] = False
    return xarray.DataArray(
        values,
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): OCEAN_MASK_DEPTHS,
            Dimension.LATITUDE.key(): MASK_TEST_LATITUDES,
            Dimension.LONGITUDE.key(): MASK_TEST_LONGITUDES,
        },
    )


def test_gridded_rmsd_puts_only_the_six_standard_depths_of_the_mask_on_the_challenger_grid() -> None:
    challenger_mask = _ocean_mask_on_challenger_grid(
        _surface_mask(dry_latitudes=[60.0]),
        _temperature_dataset(surface_values=[4.0, 4.0, 4.0], deep_value=1.0),
    )

    assert challenger_mask[Dimension.DEPTH.key()].values.tolist() == list(DEPTH_LABELS.values())


SURFACE_TEMPERATURE_LABEL = "Temperature (°C) [sea_water_potential_temperature]{surface}"
FIFTY_METERS_TEMPERATURE_LABEL = "Temperature (°C) [sea_water_potential_temperature]{50m}"


def test_rmsd_scores_only_the_mask_wet_cells_and_reports_the_missing_ones() -> None:
    challenger_dataset = _temperature_dataset(surface_values=[numpy.nan, 4.0, 100.0], deep_value=1.0)
    reference_dataset = xarray.zeros_like(challenger_dataset)

    table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        ocean_mask=_surface_mask(dry_latitudes=[60.0]),
    )

    assert table.columns.tolist() == ["Lead day 1", MISSING_FRACTION_COLUMN]
    assert table.loc[SURFACE_TEMPERATURE_LABEL, "Lead day 1"] == 4.0
    assert numpy.isclose(
        table.loc[SURFACE_TEMPERATURE_LABEL, MISSING_FRACTION_COLUMN],
        1.0 / (1.0 + numpy.cos(numpy.deg2rad(30.0))),
    )
    assert table.loc[FIFTY_METERS_TEMPERATURE_LABEL, "Lead day 1"] == 1.0
    assert table.loc[FIFTY_METERS_TEMPERATURE_LABEL, MISSING_FRACTION_COLUMN] == 0.0


def test_rmsd_keeps_the_table_of_each_start_date_from_the_same_computation() -> None:
    first_start = _temperature_dataset(surface_values=[numpy.nan, 4.0, 100.0], deep_value=1.0)
    second_start = _temperature_dataset(surface_values=[2.0, 6.0, 100.0], deep_value=3.0).assign_coords(
        {Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-10"], dtype="datetime64[ns]")}
    )
    challenger_dataset = xarray.concat([first_start, second_start], dim=Dimension.FIRST_DAY_DATETIME.key())
    arguments = {
        "reference_dataset": xarray.zeros_like(challenger_dataset),
        "variables": [Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        "ocean_mask": _surface_mask(dry_latitudes=[60.0]),
    }

    table, start_scores = rmsd_module.rmsd_with_start_scores(challenger_dataset=challenger_dataset, **arguments)

    pandas.testing.assert_frame_equal(table, rmsd(challenger_dataset=challenger_dataset, **arguments))
    for start_table, start_dataset in zip(start_scores.tables, [first_start, second_start], strict=True):
        single_start_arguments = arguments | {"reference_dataset": xarray.zeros_like(start_dataset)}
        pandas.testing.assert_series_equal(
            start_table["Lead day 1"], rmsd(challenger_dataset=start_dataset, **single_start_arguments)["Lead day 1"]
        )


def test_rmsd_excludes_a_mask_dry_cell_even_when_both_sides_are_finite() -> None:
    challenger_dataset = _temperature_dataset(surface_values=[4.0, 4.0, 100.0], deep_value=1.0)
    reference_dataset = xarray.zeros_like(challenger_dataset)

    masked_table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        ocean_mask=_surface_mask(dry_latitudes=[60.0]),
    )
    unmasked_table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        ocean_mask=_surface_mask(dry_latitudes=[]),
    )

    assert masked_table.loc[SURFACE_TEMPERATURE_LABEL, "Lead day 1"] == 4.0
    assert masked_table.loc[SURFACE_TEMPERATURE_LABEL, MISSING_FRACTION_COLUMN] == 0.0
    assert unmasked_table.loc[SURFACE_TEMPERATURE_LABEL, "Lead day 1"] > 40.0


def _depth_free_dataset(variable_values: dict[str, list[float]]) -> xarray.Dataset:
    dimensions = [
        Dimension.FIRST_DAY_DATETIME.key(),
        Dimension.LEAD_DAY_INDEX.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
    ]
    return xarray.Dataset(
        {
            variable_key: (
                dimensions,
                numpy.array(values).reshape(1, 1, len(MASK_TEST_LATITUDES), len(MASK_TEST_LONGITUDES)),
            )
            for variable_key, values in variable_values.items()
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03"], dtype="datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): [0],
            Dimension.DEPTH.key(): OCEAN_MASK_STANDARD_DEPTHS,
            Dimension.LATITUDE.key(): MASK_TEST_LATITUDES,
            Dimension.LONGITUDE.key(): MASK_TEST_LONGITUDES,
        },
    )


MIXED_LAYER_DEPTH_LABEL = "Mixed layer depth (m) [ocean_mixed_layer_thickness]{surface}"
MERIDIONAL_GEOSTROPHIC_LABEL = (
    "Meridional geostrophic current (m/s) [geostrophic_northward_sea_water_velocity]{surface}"
)
ZONAL_GEOSTROPHIC_LABEL = "Zonal geostrophic current (m/s) [geostrophic_eastward_sea_water_velocity]{surface}"


def test_rmsd_scores_a_dataset_whose_only_variable_has_no_depth() -> None:
    variable_key = Variable.MIXED_LAYER_DEPTH.key()
    challenger_dataset = _depth_free_dataset({variable_key: [numpy.nan, 4.0, 100.0]})
    reference_dataset = xarray.zeros_like(challenger_dataset)

    table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[Variable.MIXED_LAYER_DEPTH],
        ocean_mask=_surface_mask(dry_latitudes=[60.0]),
    )

    assert list(table.index) == [MIXED_LAYER_DEPTH_LABEL]
    assert table.loc[MIXED_LAYER_DEPTH_LABEL, "Lead day 1"] == 4.0
    assert numpy.isclose(
        table.loc[MIXED_LAYER_DEPTH_LABEL, MISSING_FRACTION_COLUMN],
        1.0 / (1.0 + numpy.cos(numpy.deg2rad(30.0))),
    )


def test_rmsd_scores_a_dataset_whose_two_variables_have_no_depth() -> None:
    northward_key = Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY.key()
    eastward_key = Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY.key()
    challenger_dataset = _depth_free_dataset(
        {
            northward_key: [0.0, 4.0, 100.0],
            eastward_key: [0.0, 4.0, 100.0],
        }
    )
    reference_dataset = xarray.zeros_like(challenger_dataset)

    table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[
            Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY,
            Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY,
        ],
        ocean_mask=_surface_mask(dry_latitudes=[60.0]),
    )

    assert sorted(table.index) == sorted([MERIDIONAL_GEOSTROPHIC_LABEL, ZONAL_GEOSTROPHIC_LABEL])
    for label in (MERIDIONAL_GEOSTROPHIC_LABEL, ZONAL_GEOSTROPHIC_LABEL):
        assert numpy.isfinite(table.loc[label, "Lead day 1"])
        assert table.loc[label, MISSING_FRACTION_COLUMN] == 0.0


def test_rmsd_regrids_a_finer_offset_mask_onto_the_challenger_grid() -> None:
    variable_key = Variable.MIXED_LAYER_DEPTH.key()
    challenger_dataset = _depth_free_dataset({variable_key: [numpy.nan, 4.0, 100.0]})
    reference_dataset = xarray.zeros_like(challenger_dataset)
    fine_latitudes = numpy.arange(-1.0, 62.0, 0.5) + 0.125
    fine_longitudes = numpy.array([9.625, 10.125, 10.625])
    values = numpy.ones((len(OCEAN_MASK_DEPTHS), len(fine_latitudes), len(fine_longitudes)), dtype=bool)
    values[0, numpy.abs(fine_latitudes - 60.0).argmin(), 1] = False
    fine_mask = xarray.DataArray(
        values,
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): OCEAN_MASK_DEPTHS,
            Dimension.LATITUDE.key(): fine_latitudes,
            Dimension.LONGITUDE.key(): fine_longitudes,
        },
    )

    table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[Variable.MIXED_LAYER_DEPTH],
        ocean_mask=fine_mask,
    )

    assert table.loc[MIXED_LAYER_DEPTH_LABEL, "Lead day 1"] == 4.0
    assert numpy.isclose(
        table.loc[MIXED_LAYER_DEPTH_LABEL, MISSING_FRACTION_COLUMN],
        1.0 / (1.0 + numpy.cos(numpy.deg2rad(30.0))),
    )


def test_rmsd_reports_as_missing_only_the_ocean_cells_where_the_reference_has_a_value() -> None:
    variable_key = Variable.MIXED_LAYER_DEPTH.key()
    challenger_dataset = _depth_free_dataset({variable_key: [numpy.nan, numpy.nan, 4.0]})
    reference_dataset = _depth_free_dataset({variable_key: [numpy.nan, 0.0, 0.0]})

    table = rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=reference_dataset,
        variables=[Variable.MIXED_LAYER_DEPTH],
        ocean_mask=_surface_mask(dry_latitudes=[]),
    )

    assert table.loc[MIXED_LAYER_DEPTH_LABEL, "Lead day 1"] == 4.0
    assert numpy.isclose(
        table.loc[MIXED_LAYER_DEPTH_LABEL, MISSING_FRACTION_COLUMN],
        numpy.cos(numpy.deg2rad(30.0)) / (numpy.cos(numpy.deg2rad(30.0)) + numpy.cos(numpy.deg2rad(60.0))),
    )


def test_rmsd_reads_each_start_date_and_variable_once_and_one_after_the_other() -> None:
    variables = [Variable.SEA_WATER_POTENTIAL_TEMPERATURE, Variable.SEA_WATER_SALINITY]
    variable_keys = [variable.key() for variable in variables]
    one_start_dataset = _temperature_dataset([1.0, 2.0, 3.0], deep_value=1.0)
    start_dates = numpy.array(["2024-01-03", "2024-01-10", "2024-01-17"], dtype="datetime64[ns]")
    eager_dataset = xarray.concat([one_start_dataset] * len(start_dates), dim=Dimension.FIRST_DAY_DATETIME.key())
    eager_dataset = eager_dataset.assign_coords({Dimension.FIRST_DAY_DATETIME.key(): start_dates})
    eager_dataset = eager_dataset.assign({key: eager_dataset[variable_keys[0]] for key in variable_keys})
    read_blocks = []

    def read_block(block: numpy.ndarray, variable_key: str, block_info: dict) -> numpy.ndarray:
        read_blocks.append((block_info[0]["chunk-location"][0], variable_key))
        return block

    challenger_dataset = eager_dataset.chunk({Dimension.FIRST_DAY_DATETIME.key(): 1})
    challenger_dataset = challenger_dataset.map(
        lambda array: array.copy(
            data=array.data.map_blocks(read_block, variable_key=array.name, dtype=float, meta=numpy.empty(0))
        )
    )

    rmsd(
        challenger_dataset=challenger_dataset,
        reference_dataset=xarray.zeros_like(eager_dataset),
        variables=variables,
        ocean_mask=_surface_mask(dry_latitudes=[]),
    )

    assert read_blocks == [(start, variable_key) for start in range(3) for variable_key in variable_keys]


def test_each_metric_has_one_return_type_and_a_variant_that_keeps_the_start_scores():
    import inspect

    from oceanbench.core import lagrangian_trajectory, metrics
    from oceanbench.core.scores import GRIDDED_METRIC_FUNCTION_NAMES, LAGRANGIAN_METRIC_FUNCTION_NAMES

    def return_annotation(function):
        return inspect.signature(function).return_annotation

    for name in GRIDDED_METRIC_FUNCTION_NAMES:
        assert return_annotation(getattr(metrics, name)) == return_annotation(rmsd_module.rmsd), name
    for name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
        assert return_annotation(getattr(metrics, name)) == return_annotation(
            lagrangian_trajectory.deviation_of_lagrangian_trajectories
        ), name
    assert set(metrics._GRIDDED_METRIC_ARGUMENTS_AND_REFERENCES) == set(GRIDDED_METRIC_FUNCTION_NAMES)
    assert set(metrics._LAGRANGIAN_METRIC_REFERENCES) == set(LAGRANGIAN_METRIC_FUNCTION_NAMES)
    assert return_annotation(metrics.gridded_metric_with_start_scores) == return_annotation(
        rmsd_module.rmsd_with_start_scores
    )
    assert return_annotation(metrics.lagrangian_metric_with_start_deviations) == return_annotation(
        lagrangian_trajectory.deviation_of_lagrangian_trajectories_with_start_deviations
    )
    assert metrics._CLASS4_VARIABLES is metrics._SCORED_OCEAN_VARIABLES
