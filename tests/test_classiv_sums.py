# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas

from oceanbench.core import classIV
from oceanbench.core.classIV import (
    CLASS4_SUM_COLUMNS,
    class4_rmsd_and_sums,
    class4_rmsd_and_sums_by_start,
    class4_table_from_sums,
    rmsd_class4_validation,
)
from oceanbench.core.classIV_support import _CLASS4_OBSERVATIONS_CACHE
from oceanbench.core.dataset_utils import Dimension
from tests import synthetic_class4

_TEMPERATURE = "Temperature (°C) [sea_water_potential_temperature]"
_SALINITY = "Salinity (PSU) [sea_water_salinity]"
# Class IV table of the synthetic data computed by the code of main 210f1e2.
_EXPECTED_CLASS4_TABLE = pandas.DataFrame(
    [
        [numpy.nan, numpy.nan, 1.6351224696048696, numpy.nan, numpy.nan],
        [1.3761407723557493, 1.8265336631826121, numpy.nan, 2.0, 0.0],
        [1.0331997915188074, 0.8331441979294442, 0.9864481333554291, 33.0, 3.0],
        [1.154034653719385, 1.068165555464438, 0.9937730285717536, 58.0, 2.0],
        [1.2648846142294516, 1.2066023682196694, 1.0104602872852257, 77.0, 4.0],
        [0.18820749300503686, 0.172703125371561, 0.00434269130126097, 2.0, 0.0],
        [0.08840498180133982, 0.12642939915899065, 0.10272910136555183, 33.0, 3.0],
        [0.11302024382689588, 0.1197397717004122, 0.10710207160250156, 58.0, 2.0],
        [0.1187089333700049, 0.12820777852550716, 0.11783319096054798, 77.0, 4.0],
    ],
    index=[
        f"{_TEMPERATURE}{{surface}}",
        f"{_TEMPERATURE}{{0-5m}}",
        f"{_TEMPERATURE}{{5-100m}}",
        f"{_TEMPERATURE}{{100-300m}}",
        f"{_TEMPERATURE}{{300-600m}}",
        f"{_SALINITY}{{0-5m}}",
        f"{_SALINITY}{{5-100m}}",
        f"{_SALINITY}{{100-300m}}",
        f"{_SALINITY}{{300-600m}}",
    ],
    columns=["Lead day 1", "Lead day 2", "Lead day 3", "Observations", "Missing"],
)


def _class4_arguments() -> tuple:
    return (
        synthetic_class4.challenger_dataset(),
        synthetic_class4.observations_dataset(),
        synthetic_class4.ocean_mask(),
        synthetic_class4.VARIABLES,
    )


def _class4_table() -> pandas.DataFrame:
    return rmsd_class4_validation(*_class4_arguments())


def _sums() -> pandas.DataFrame:
    return class4_rmsd_and_sums(*_class4_arguments(), keep_sums=True)[1]


def _class4_arguments_sorted_by_start() -> tuple:
    observations = synthetic_class4.observations_dataset()
    order = numpy.argsort(
        observations[Dimension.FIRST_DAY_DATETIME.key()].values, kind="stable"
    )
    return (
        synthetic_class4.challenger_dataset(),
        observations.isel({observations[Dimension.TIME.key()].dims[0]: order}),
        synthetic_class4.ocean_mask(),
        synthetic_class4.VARIABLES,
    )


def test_class4_scores_are_the_scores_of_main() -> None:
    pandas.testing.assert_frame_equal(
        _class4_table(), _EXPECTED_CLASS4_TABLE, check_exact=False, rtol=1e-12
    )


def test_class4_scores_from_the_sums_are_the_scores_of_main() -> None:
    table, _ = class4_rmsd_and_sums(*_class4_arguments(), keep_sums=True)

    pandas.testing.assert_frame_equal(
        table, _EXPECTED_CLASS4_TABLE, check_exact=False, rtol=1e-12
    )


def test_sums_hold_one_row_per_start_date_depth_bin_and_lead_day() -> None:
    sums = _sums()

    assert list(sums.columns) == CLASS4_SUM_COLUMNS
    assert not sums.duplicated(["variable", "first_day", "depth_bin", "lead_day"]).any()
    assert (sums["count"] == sums["scored"] + sums["missing"]).all()
    assert sums["missing"].sum() > 0
    assert sums["first_day"].nunique() > 1


def test_the_sums_of_some_start_dates_give_the_table_of_all_of_them() -> None:
    sums = _sums()
    first_days = sorted(sums["first_day"].unique())
    halves = [
        sums[sums["first_day"].isin(first_days[:2])],
        sums[sums["first_day"].isin(first_days[2:])],
    ]

    merged = class4_table_from_sums(
        pandas.concat(halves, ignore_index=True), synthetic_class4.LEAD_DAYS_COUNT
    )

    pandas.testing.assert_frame_equal(
        merged, class4_table_from_sums(sums, synthetic_class4.LEAD_DAYS_COUNT)
    )


def test_a_bin_without_challenger_values_has_no_rmsd() -> None:
    sums = pandas.DataFrame(
        [
            [
                "sea_water_salinity",
                pandas.Timestamp("2023-01-04"),
                "0-5m",
                0,
                0.0,
                0,
                3,
                3,
            ]
        ],
        columns=CLASS4_SUM_COLUMNS,
    )

    table = class4_table_from_sums(sums, 2)

    assert numpy.isnan(table.iloc[0, 0]) and table.iloc[0]["Missing"] == 3


def test_class4_one_start_at_a_time_gives_the_sums_of_all_starts_at_once(
    monkeypatch,
) -> None:
    arguments = _class4_arguments_sorted_by_start()
    table_by_start, sums_by_start = class4_rmsd_and_sums(*arguments, keep_sums=True)
    monkeypatch.setattr(classIV, "_start_observation_slices", lambda observations: None)
    table_at_once, sums_at_once = class4_rmsd_and_sums(*arguments, keep_sums=True)

    pandas.testing.assert_frame_equal(table_by_start, table_at_once, check_exact=True)
    pandas.testing.assert_frame_equal(
        sums_by_start.sort_values(
            ["variable", "first_day", "depth_bin", "lead_day"]
        ).reset_index(drop=True),
        sums_at_once.sort_values(
            ["variable", "first_day", "depth_bin", "lead_day"]
        ).reset_index(drop=True),
        check_exact=True,
    )


def test_class4_given_the_observations_one_start_at_a_time_gives_the_table_and_sums_of_all_starts() -> (
    None
):
    challenger, observations, mask, variables = _class4_arguments_sorted_by_start()
    start_observations = (
        observations.isel({observations[Dimension.TIME.key()].dims[0]: start_slice})
        for start_slice in classIV._start_observation_slices(observations)
    )
    table, sums = class4_rmsd_and_sums(
        challenger, observations, mask, variables, keep_sums=True
    )
    table_by_start, sums_by_start = class4_rmsd_and_sums_by_start(
        challenger, start_observations, mask, variables, keep_sums=True
    )

    pandas.testing.assert_frame_equal(table_by_start, table, check_exact=True)
    pandas.testing.assert_frame_equal(sums_by_start, sums, check_exact=True)
    assert (
        class4_rmsd_and_sums_by_start(
            challenger, iter([]), mask, variables, keep_sums=False
        )[1]
        is None
    )


def test_each_class4_run_starts_with_an_empty_observation_cache() -> None:
    _CLASS4_OBSERVATIONS_CACHE[(0, 0)] = (
        pandas.DataFrame(),
        numpy.array([]),
        "observation",
    )

    _sums()

    assert (0, 0) not in _CLASS4_OBSERVATIONS_CACHE
