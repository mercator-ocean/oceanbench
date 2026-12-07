# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import datetime
import functools

import numpy
import pandas
import pytest
import xarray
from scipy.ndimage import gaussian_filter

import oceanbench.core.metrics as core_metrics
import oceanbench.core.smoothing_controlled_rmsd as smoothing_controlled_rmsd
from oceanbench.core.classIV import class4_rmsd_and_sums
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.ocean_mask import OCEAN_MASK_DEPTHS
from oceanbench.core.scores import score_rows, scores_document
from oceanbench.core.regions import custom_region, resolve_region, subset_dataset_to_region
from oceanbench.core.smoothing_controlled_rmsd import (
    GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT,
    KILOMETERS_PER_DEGREE,
    ROW_DIAGNOSTICS_ATTRIBUTE,
    SIGMAS_KILOMETERS,
    SMOOTHING_MARGIN_KILOMETERS,
    SMOOTHING_WIDTHS_KILOMETERS,
    _sufficient_statistics_of_group,
    activity,
    gaussian_means,
    prepare_climatology_variable,
    region_with_smoothing_margin,
    score_smoothing_controlled_rmsd,
    smoothing_controlled_rmsd_class4_validation,
    sum_of_squared_errors,
)

TEMPERATURE = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
FIRST_DAYS = pandas.date_range("2024-01-03", periods=6, freq="7D").values
LEAD_DAYS_COUNT = 2
MODEL_DEPTHS = numpy.array([0.494025, 47.37369])
FIRST_LATITUDE = 20.0
FIRST_LONGITUDE = -50.0
DOMAIN_DEGREES = 10.0
EDDY_RADIUS_KILOMETERS = 40.0
EDDY_COUNT = 15
DISPLACEMENT_KILOMETERS = 45.0
OBSERVATIONS_PER_DAY = 300
OBSERVATION_NOISE = 0.1


def _grid(step: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    count = int(round(DOMAIN_DEGREES / step)) + 1
    return FIRST_LATITUDE + step * numpy.arange(count), FIRST_LONGITUDE + step * numpy.arange(count)


def _climatology_values(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> numpy.ndarray:
    """A climatology with fronts of a few degrees, so its Gaussian means differ from its point values."""
    return (
        20.0
        - 0.3 * (latitudes - FIRST_LATITUDE)
        + 1.5
        * numpy.sin(numpy.deg2rad(120.0 * (latitudes - FIRST_LATITUDE)))
        * numpy.cos(numpy.deg2rad(90.0 * (longitudes - FIRST_LONGITUDE)))
    )


def _climatology_field(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> numpy.ndarray:
    return _climatology_values(latitudes[:, None], longitudes[None, :])


def _eddies(seed: int) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    generator = numpy.random.default_rng(seed)
    return (
        generator.uniform(FIRST_LATITUDE, FIRST_LATITUDE + DOMAIN_DEGREES, EDDY_COUNT),
        generator.uniform(FIRST_LONGITUDE, FIRST_LONGITUDE + DOMAIN_DEGREES, EDDY_COUNT),
        generator.choice([-1.0, 1.0], EDDY_COUNT),
    )


def _eddy_field(
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
    eddies: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray],
    displacement_kilometers: float = 0.0,
) -> numpy.ndarray:
    eddy_latitudes, eddy_longitudes, amplitudes = eddies
    directions = numpy.random.default_rng(len(eddy_latitudes)).uniform(0, 2 * numpy.pi, len(eddy_latitudes))
    shifted_latitudes = eddy_latitudes + displacement_kilometers * numpy.sin(directions) / KILOMETERS_PER_DEGREE
    shifted_longitudes = eddy_longitudes + displacement_kilometers * numpy.cos(directions) / (
        KILOMETERS_PER_DEGREE * numpy.cos(numpy.deg2rad(eddy_latitudes))
    )
    northward = (latitudes[..., None] - shifted_latitudes) * KILOMETERS_PER_DEGREE
    eastward = (
        (longitudes[..., None] - shifted_longitudes)
        * KILOMETERS_PER_DEGREE
        * numpy.cos(numpy.deg2rad(shifted_latitudes))
    )
    return numpy.sum(amplitudes * numpy.exp(-(northward**2 + eastward**2) / (2 * EDDY_RADIUS_KILOMETERS**2)), axis=-1)


def _forecast_anomalies(step: float, displacement_kilometers: float) -> numpy.ndarray:
    latitudes, longitudes = _grid(step)
    latitude_grid, longitude_grid = numpy.meshgrid(latitudes, longitudes, indexing="ij")
    return numpy.stack(
        [
            numpy.stack(
                [
                    _eddy_field(latitude_grid, longitude_grid, _eddies(10 * start + lead), displacement_kilometers)
                    for lead in range(LEAD_DAYS_COUNT)
                ]
            )
            for start in range(len(FIRST_DAYS))
        ]
    )


def _challenger(anomalies: numpy.ndarray, step: float = 1 / 12) -> xarray.Dataset:
    latitudes, longitudes = _grid(step)
    values = anomalies[:, :, None, :, :] + _climatology_field(latitudes, longitudes)[None, None, None]
    return xarray.Dataset(
        {
            TEMPERATURE: (
                [
                    Dimension.FIRST_DAY_DATETIME.key(),
                    Dimension.LEAD_DAY_INDEX.key(),
                    Dimension.DEPTH.key(),
                    Dimension.LATITUDE.key(),
                    Dimension.LONGITUDE.key(),
                ],
                numpy.repeat(values, len(MODEL_DEPTHS), axis=2),
            )
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): FIRST_DAYS,
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(LEAD_DAYS_COUNT),
            Dimension.DEPTH.key(): MODEL_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def _climatology() -> xarray.Dataset:
    latitudes, longitudes = _grid(1 / 12)
    field = _climatology_field(latitudes, longitudes)
    return xarray.Dataset(
        {
            TEMPERATURE: (
                [Dimension.TIME.key(), Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
                numpy.broadcast_to(field, (12, len(MODEL_DEPTHS)) + field.shape).copy(),
            )
        },
        coords={
            Dimension.TIME.key(): pandas.date_range("2004-01-01", periods=12, freq="MS").values,
            Dimension.DEPTH.key(): MODEL_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def _observations() -> xarray.Dataset:
    generator = numpy.random.default_rng(1988)
    records = []
    for start, first_day in enumerate(FIRST_DAYS):
        for lead in range(LEAD_DAYS_COUNT):
            latitudes = generator.uniform(FIRST_LATITUDE + 2, FIRST_LATITUDE + DOMAIN_DEGREES - 2, OBSERVATIONS_PER_DAY)
            longitudes = generator.uniform(
                FIRST_LONGITUDE + 2, FIRST_LONGITUDE + DOMAIN_DEGREES - 2, OBSERVATIONS_PER_DAY
            )
            truth = _eddy_field(latitudes, longitudes, _eddies(10 * start + lead)) + _climatology_values(
                latitudes, longitudes
            )
            records.append(
                pandas.DataFrame(
                    {
                        Dimension.TIME.key(): first_day + numpy.timedelta64(lead, "D"),
                        Dimension.LATITUDE.key(): latitudes,
                        Dimension.LONGITUDE.key(): longitudes,
                        Dimension.FIRST_DAY_DATETIME.key(): first_day,
                        Dimension.DEPTH.key(): 0.0,
                        TEMPERATURE: truth + OBSERVATION_NOISE * generator.standard_normal(OBSERVATIONS_PER_DAY),
                    }
                )
            )
    dataframe = pandas.concat(records, ignore_index=True)
    return xarray.Dataset({column: ("observation", dataframe[column].values) for column in dataframe.columns})


def _ocean_mask() -> xarray.DataArray:
    latitudes, longitudes = _grid(1 / 12)
    return xarray.DataArray(
        numpy.full((len(OCEAN_MASK_DEPTHS), len(latitudes), len(longitudes)), True),
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): OCEAN_MASK_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


@pytest.fixture(scope="module")
def observations() -> xarray.Dataset:
    return _observations()


@pytest.fixture(scope="module")
def displaced_anomalies() -> numpy.ndarray:
    return _forecast_anomalies(1 / 12, DISPLACEMENT_KILOMETERS)


def _statistics(challenger: xarray.Dataset, observations: xarray.Dataset) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    captured = []
    original = smoothing_controlled_rmsd.score_smoothing_controlled_rmsd

    def capture(statistics: pandas.DataFrame) -> pandas.DataFrame:
        captured.append(statistics)
        return original(statistics)

    smoothing_controlled_rmsd.score_smoothing_controlled_rmsd = capture
    try:
        table = _controlled(challenger, observations)
    finally:
        smoothing_controlled_rmsd.score_smoothing_controlled_rmsd = original
    return captured[0], table


def _controlled(challenger: xarray.Dataset, observations: xarray.Dataset) -> pandas.DataFrame:
    return smoothing_controlled_rmsd_class4_validation(
        challenger_dataset=challenger,
        reference_dataset=observations,
        ocean_mask=_ocean_mask(),
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        climatology_dataset=_climatology(),
    )


def _plain(challenger: xarray.Dataset, observations: xarray.Dataset) -> pandas.DataFrame:
    table, _ = class4_rmsd_and_sums(
        challenger_dataset=challenger,
        reference_dataset=observations,
        ocean_mask=_ocean_mask(),
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        keep_sums=False,
    )
    return table


def _in_sample_rmsd(statistics: pandas.DataFrame) -> pandas.Series:
    def best(group: pandas.DataFrame) -> float:
        sums = group.groupby("width_km")[["count", "sum_yy", "sum_aa", "sum_ya"]].sum()
        errors = sums["sum_yy"] - sums["sum_ya"] ** 2 / sums["sum_aa"]
        return float(numpy.sqrt(errors.min() / sums["count"].iloc[0]))

    return statistics.groupby("lead_day").apply(best)


def _lead_columns(table: pandas.DataFrame) -> list[str]:
    return [column for column in table.columns if column.startswith("Lead day")]


def test_forcing_no_smoothing_and_unit_slope_reproduces_the_rmsd(observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    statistics, _ = _statistics(challenger, observations)
    plain = _plain(challenger, observations)

    forced = [
        numpy.sqrt(
            sum_of_squared_errors(statistics[statistics["lead_day"] == lead], 0.0, 1.0)
            / statistics.loc[(statistics["lead_day"] == lead) & (statistics["width_km"] == 0.0), "count"].sum()
        )
        for lead in range(LEAD_DAYS_COUNT)
    ]

    numpy.testing.assert_allclose(forced, plain[_lead_columns(plain)].iloc[0].values, rtol=1e-12)


def test_the_table_has_the_shape_and_counts_of_the_rmsd_table(observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    plain = _plain(challenger, observations)
    controlled = _controlled(challenger, observations)

    assert controlled.index.tolist() == plain.index.tolist()
    assert controlled.columns.tolist() == plain.columns.tolist()
    pandas.testing.assert_frame_equal(controlled[["Observations", "Missing"]], plain[["Observations", "Missing"]])
    diagnostics = controlled.attrs[ROW_DIAGNOSTICS_ATTRIBUTE]
    assert set(diagnostics["smoothing_width_km"].iloc[0]) <= {0.0, *SIGMAS_KILOMETERS}


def test_the_rmsd_table_is_unchanged_by_the_controlled_metric(observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    before = _plain(challenger, observations)
    _controlled(challenger, observations)
    after = _plain(challenger, observations)

    pandas.testing.assert_frame_equal(before, after, check_exact=True)


@pytest.mark.parametrize("factor", [0.3, 2.5])
def test_damping_or_inflating_the_anomaly_leaves_the_score_unchanged(observations, displaced_anomalies, factor) -> None:
    reference_statistics, reference_table = _statistics(_challenger(displaced_anomalies), observations)
    scaled_statistics, scaled_table = _statistics(_challenger(factor * displaced_anomalies), observations)

    numpy.testing.assert_allclose(
        _in_sample_rmsd(scaled_statistics), _in_sample_rmsd(reference_statistics), rtol=0, atol=1e-10
    )
    lead_columns = _lead_columns(reference_table)
    numpy.testing.assert_allclose(
        scaled_table[lead_columns].values, reference_table[lead_columns].values, rtol=0, atol=1e-10
    )


def test_the_in_sample_controlled_rmsd_is_not_above_the_rmsd(observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    statistics, _ = _statistics(challenger, observations)
    plain = _plain(challenger, observations)

    assert (_in_sample_rmsd(statistics).values <= plain[_lead_columns(plain)].iloc[0].values + 1e-12).all()


def _blurred(anomalies: numpy.ndarray, sigma_kilometers: float) -> numpy.ndarray:
    grid_kilometers = KILOMETERS_PER_DEGREE / 12
    return gaussian_filter(
        anomalies,
        sigma=(0, 0, sigma_kilometers / grid_kilometers, sigma_kilometers / grid_kilometers / numpy.cos(0.43)),
        mode="nearest",
    )


def _controlled_values(anomalies: numpy.ndarray, observations: xarray.Dataset) -> numpy.ndarray:
    table = _controlled(_challenger(anomalies), observations)
    return table[_lead_columns(table)].iloc[0].values


def test_a_blurred_forecast_does_not_beat_the_original_by_more_than_one_percent(
    observations, displaced_anomalies
) -> None:
    original = _controlled_values(displaced_anomalies, observations)
    plain_original = _plain(_challenger(displaced_anomalies), observations)
    plain_blurred = _plain(_challenger(_blurred(displaced_anomalies, 30.0)), observations)
    blurred = _controlled_values(_blurred(displaced_anomalies, 30.0), observations)

    assert (
        plain_blurred[_lead_columns(plain_blurred)].values < plain_original[_lead_columns(plain_original)].values
    ).all()
    assert (blurred >= 0.99 * original).all()


def test_blur_with_white_noise_or_fake_eddies_is_worse_than_the_original(observations, displaced_anomalies) -> None:
    original = _controlled_values(displaced_anomalies, observations)
    blurred = _blurred(displaced_anomalies, 30.0)
    noise = 0.3 * numpy.random.default_rng(7).standard_normal(blurred.shape)
    fake_eddies = numpy.stack(
        [_forecast_anomalies(1 / 12, 0.0)[(start + 1) % len(FIRST_DAYS)] * 0.5 for start in range(len(FIRST_DAYS))]
    )

    assert (_controlled_values(blurred + noise, observations) > original).all()
    assert (_controlled_values(blurred + fake_eddies, observations) > original).all()


_INTERIOR_OBSERVATIONS = pandas.DataFrame(
    {
        Dimension.LATITUDE.key(): numpy.linspace(23.0, 27.0, 40),
        Dimension.LONGITUDE.key(): numpy.linspace(-47.0, -43.0, 40),
        Dimension.DEPTH.key(): 0.0,
    }
)


def _eddy_data_array(step: float, land_east_of: float | None = None) -> xarray.DataArray:
    latitudes, longitudes = _grid(step)
    latitude_grid, longitude_grid = numpy.meshgrid(latitudes, longitudes, indexing="ij")
    values = _eddy_field(latitude_grid, longitude_grid, _eddies(3))[None]
    if land_east_of is not None:
        values[:, :, longitudes > land_east_of] = numpy.nan
    return xarray.DataArray(
        values,
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): [0.0],
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def test_gaussian_means_of_one_field_on_quarter_and_twelfth_degree_grids_agree_from_30_km() -> None:
    def means(step: float) -> numpy.ndarray:
        return gaussian_means(_eddy_data_array(step), _INTERIOR_OBSERVATIONS, numpy.array([0.0]))

    quarter, twelfth = means(1 / 4), means(1 / 12)
    from_30_km = numpy.array(SIGMAS_KILOMETERS) >= 30

    assert numpy.abs(quarter[from_30_km] - twelfth[from_30_km]).max() < 0.03 * numpy.abs(twelfth).max()


def test_gaussian_means_skip_land_and_renormalise() -> None:
    latitudes, longitudes = _grid(1 / 12)
    values = numpy.full((1, len(latitudes), len(longitudes)), 2.0)
    values[:, :, longitudes > -45.0] = numpy.nan
    field = xarray.DataArray(
        values,
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): [0.0],
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )
    observation_group = pandas.DataFrame(
        {Dimension.LATITUDE.key(): [25.0], Dimension.LONGITUDE.key(): [-45.5], Dimension.DEPTH.key(): [0.0]}
    )

    numpy.testing.assert_allclose(gaussian_means(field, observation_group, numpy.array([0.0])), 2.0, rtol=1e-9)


def _statistics_rows(first_days: list[str], sum_ya: list[float]) -> pandas.DataFrame:
    return pandas.DataFrame(
        {
            "first_day": pandas.to_datetime(numpy.repeat(first_days, 2)),
            "depth_bin": "surface",
            "lead_day": 0,
            "width_km": [0.0, 15.0] * len(first_days),
            "count": 10,
            "sum_yy": 10.0,
            "sum_aa": 10.0,
            "sum_ya": sum_ya,
        }
    )


def test_scoring_fits_on_one_fold_and_scores_the_other() -> None:
    statistics = _statistics_rows(["2024-01-03", "2024-01-10"], [8.0, 2.0, 2.0, 8.0])

    score = score_smoothing_controlled_rmsd(statistics).iloc[0]

    assert score["cross_fitted"]
    expected_error = 2 * (10.0 - 2 * 0.8 * 2.0 + 0.8**2 * 10.0)
    assert score["rmsd"] == pytest.approx(numpy.sqrt(expected_error / 20))


def test_scoring_a_single_start_is_in_sample() -> None:
    statistics = _statistics_rows(["2024-01-03"], [5.0, 8.0])

    score = score_smoothing_controlled_rmsd(statistics).iloc[0]

    assert not score["cross_fitted"]
    assert score["width_km"] == 15.0
    assert score["slope"] == pytest.approx(0.8)
    assert score["rmsd"] == pytest.approx(numpy.sqrt((10.0 - 6.4) / 10))


def _activity_of(observed_anomalies: numpy.ndarray, forecast_anomalies: numpy.ndarray, offset: float = 0.0) -> float:
    climatology = numpy.zeros_like(observed_anomalies)
    smoothed = numpy.full((len(SIGMAS_KILOMETERS), len(observed_anomalies)), numpy.nan)
    statistics = _sufficient_statistics_of_group(
        observed_anomalies + offset, forecast_anomalies + offset, climatology, smoothed
    )
    return activity(pandas.DataFrame({"width_km": SMOOTHING_WIDTHS_KILOMETERS} | statistics))


@pytest.mark.parametrize("factor", [1.0, 0.5, 2.0])
def test_activity_is_the_centred_amplitude_ratio(factor) -> None:
    observed = numpy.random.default_rng(3).normal(size=500)

    assert _activity_of(observed, factor * observed) == pytest.approx(factor)
    assert _activity_of(observed, factor * observed, offset=7.0) == pytest.approx(factor)


def test_activity_is_missing_without_the_anomaly_sums() -> None:
    statistics = _statistics_rows(["2024-01-03"], [5.0, 8.0])

    assert numpy.isnan(activity(statistics))


def test_the_anomaly_sums_leave_the_rmsd_unchanged() -> None:
    statistics = _statistics_rows(["2024-01-03", "2024-01-10"], [8.0, 2.0, 2.0, 8.0])
    with_sums = statistics.assign(sum_y=3.0, sum_a=-2.0)

    assert score_smoothing_controlled_rmsd(with_sums)["rmsd"].equals(
        score_smoothing_controlled_rmsd(statistics)["rmsd"]
    )


def test_scores_file_rows_carry_the_fitted_width_and_slope(observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    table = _controlled(challenger, observations)
    rows = score_rows("smoothing_controlled_rmsd_of_variables_compared_to_observations", table)

    assert {row["metric"] for row in rows} == {"smoothing_controlled_rmsd_of_variables"}
    assert all(row["smoothing_width_km"] in {0.0, *SIGMAS_KILOMETERS} for row in rows)
    assert all(row["activity"] is None or row["activity"] > 0 for row in rows)
    scores_document(
        "synthetic",
        "",
        challenger,
        resolve_region("global"),
        {"smoothing_controlled_rmsd_of_variables_compared_to_observations": table},
        {},
    )


def test_climatology_sea_level_uses_the_glorys_shift(monkeypatch) -> None:
    latitudes, longitudes = _grid(1 / 12)
    coordinates = {Dimension.LATITUDE.key(): latitudes, Dimension.LONGITUDE.key(): longitudes}
    dimensions = [Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
    sea_surface_height = xarray.DataArray(
        numpy.full((len(latitudes), len(longitudes)), 0.5), dims=dimensions, coords=coordinates
    )
    mean_dynamic_topography = xarray.DataArray(
        numpy.full((len(latitudes), len(longitudes)), 0.2), dims=dimensions, coords=coordinates
    )
    monkeypatch.setattr(
        smoothing_controlled_rmsd, "load_mean_dynamic_topography", lambda resolution: mean_dynamic_topography
    )

    sea_level_anomaly = prepare_climatology_variable(sea_surface_height, Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key())

    numpy.testing.assert_allclose(sea_level_anomaly.values, 0.5 - 0.2 - GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT)


def test_smoothing_margin_grows_a_regional_box_and_keeps_the_globe() -> None:
    margin_region = region_with_smoothing_margin("ibi")
    ibi_bounds = resolve_region("ibi").bounds

    assert region_with_smoothing_margin("global") == "global"
    assert margin_region.bounds.minimum_latitude == pytest.approx(
        ibi_bounds.minimum_latitude - SMOOTHING_MARGIN_KILOMETERS / KILOMETERS_PER_DEGREE
    )
    assert margin_region.bounds.minimum_longitude < ibi_bounds.minimum_longitude - SMOOTHING_MARGIN_KILOMETERS / (
        KILOMETERS_PER_DEGREE
    )


def _temperature_only(function):
    return lambda **arguments: function(**(arguments | {"variables": [Variable.SEA_WATER_POTENTIAL_TEMPERATURE]}))


def _regional_controlled(monkeypatch, challenger, observations, region) -> pandas.DataFrame:
    monkeypatch.setattr(core_metrics, "observations", lambda dataset: observations)
    monkeypatch.setattr(
        core_metrics, "observations_by_start", lambda dataset, last_start_date=None: iter([observations])
    )
    monkeypatch.setattr(core_metrics, "CLASS4_VARIABLES", [Variable.SEA_WATER_POTENTIAL_TEMPERATURE])
    monkeypatch.setattr(core_metrics, "ocean_mask", _ocean_mask)
    monkeypatch.setattr(
        core_metrics,
        "smoothing_controlled_rmsd_class4_validation",
        _temperature_only(core_metrics.smoothing_controlled_rmsd_class4_validation),
    )
    return core_metrics.smoothing_controlled_rmsd_of_variables_compared_to_observations(
        challenger, region=region, climatology_dataset=_climatology()
    )


def test_regional_box_edges_are_smoothed_with_the_challenger_outside_the_box(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    box = custom_region("box", "Box", FIRST_LATITUDE + 2, FIRST_LATITUDE + 8, FIRST_LONGITUDE + 2, FIRST_LONGITUDE + 8)
    whole_domain = _controlled(challenger, observations)

    regional = _regional_controlled(monkeypatch, challenger, observations, box)
    box_only = smoothing_controlled_rmsd_class4_validation(
        challenger_dataset=subset_dataset_to_region(challenger, box),
        reference_dataset=observations,
        ocean_mask=_ocean_mask(),
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        climatology_dataset=_climatology(),
    )

    pandas.testing.assert_frame_equal(regional, whole_domain.loc[regional.index])
    assert not numpy.allclose(box_only[_lead_columns(box_only)].values, regional[_lead_columns(regional)].values)


def test_regional_scores_count_the_observations_of_the_class4_rmsd(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    box = custom_region(
        "box", "Box", FIRST_LATITUDE + 2.05, FIRST_LATITUDE + 7.95, FIRST_LONGITUDE + 2.05, FIRST_LONGITUDE + 7.95
    )
    controlled = _regional_controlled(monkeypatch, challenger, observations, box)
    plain = core_metrics.rmsd_of_variables_compared_to_observations(challenger, region=box)

    assert (controlled.iloc[:, -1] > 0).all()  # observations between the box edge and the grid are missing
    pandas.testing.assert_frame_equal(controlled.iloc[:, -2:], plain.iloc[:, -2:])


def test_climatology_month_cache_keeps_only_the_months_in_use() -> None:
    climatology = _climatology()[TEMPERATURE]
    month_cache: dict = {}
    for first_day in ("2024-01-03", "2024-03-06", "2024-07-17"):
        observation_group = pandas.DataFrame(
            {
                Dimension.TIME.key(): [numpy.datetime64(first_day)],
                Dimension.LATITUDE.key(): [25.0],
                Dimension.LONGITUDE.key(): [-45.0],
                Dimension.DEPTH.key(): [0.0],
            }
        )
        smoothing_controlled_rmsd.climatology_at_observations(climatology, observation_group, month_cache=month_cache)

    assert sorted(month_cache) == [6, 7]  # July and August, zero based


@pytest.mark.parametrize("factor", [-1.0, -3.0])
def test_a_forecast_of_the_opposite_sign_does_not_score_like_a_perfect_one(observations, factor) -> None:
    truth = _forecast_anomalies(1 / 12, 0.0)
    perfect = _controlled(_challenger(truth), observations)
    opposite = _controlled(_challenger(factor * truth), observations)
    lead_columns = _lead_columns(perfect)

    assert (opposite[lead_columns].values > 2 * perfect[lead_columns].values).all()
    assert (opposite.attrs[ROW_DIAGNOSTICS_ATTRIBUTE]["smoothing_slope"][lead_columns].values == 0.0).all()


def test_the_fitted_slope_is_never_negative() -> None:
    statistics = _statistics_rows(["2024-01-03", "2024-01-10"], [-8.0, -2.0, -2.0, -8.0])

    score = score_smoothing_controlled_rmsd(statistics).iloc[0]

    assert score["slope"] == 0.0
    assert score["rmsd"] == pytest.approx(1.0)


def test_a_challenger_equal_to_the_climatology_on_another_grid_with_coasts_has_no_anomaly(observations) -> None:
    challenger = _challenger(numpy.zeros((len(FIRST_DAYS), LEAD_DAYS_COUNT) + (len(_grid(1 / 4)[0]),) * 2), step=1 / 4)
    ocean_mask = _ocean_mask()
    ocean_mask[:, :, ocean_mask[Dimension.LONGITUDE.key()].values > -45.0] = False
    captured = []
    original = smoothing_controlled_rmsd.score_smoothing_controlled_rmsd
    smoothing_controlled_rmsd.score_smoothing_controlled_rmsd = lambda statistics: captured.append(
        statistics
    ) or original(statistics)
    try:
        smoothing_controlled_rmsd_class4_validation(
            challenger_dataset=challenger,
            reference_dataset=observations,
            ocean_mask=ocean_mask,
            variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
            climatology_dataset=_climatology(),
        )
    finally:
        smoothing_controlled_rmsd.score_smoothing_controlled_rmsd = original

    smoothed = captured[0].loc[captured[0]["width_km"] > 0.0, "sum_aa"]
    numpy.testing.assert_allclose(smoothed.values, 0.0, atol=1e-18)


def test_an_uneven_grid_spacing_raises() -> None:
    latitudes = numpy.concatenate([numpy.arange(-5.0, 0.0, 1.0), numpy.arange(0.0, 5.0, 0.25)])
    longitudes = numpy.arange(0.0, 10.0, 0.25)

    with pytest.raises(ValueError, match="uniform latitude spacing"):
        smoothing_controlled_rmsd.grid_gaussian_means(
            numpy.zeros((len(latitudes), len(longitudes))), latitudes, longitudes
        )


def test_a_longitude_grid_across_the_date_line_is_uniform() -> None:
    latitudes = numpy.arange(-5.0, 5.0, 0.25)
    longitudes = numpy.concatenate([numpy.arange(170.0, 180.0, 0.25), numpy.arange(-180.0, -170.0, 0.25)])

    means = smoothing_controlled_rmsd.grid_gaussian_means(
        numpy.ones((len(latitudes), len(longitudes))), latitudes, longitudes
    )

    numpy.testing.assert_allclose(means, 1.0, rtol=1e-9)


def test_observations_are_those_of_the_class4_rmsd_with_the_last_start_date(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    last_start_dates = []

    def by_start(dataset, last_start_date=None):
        last_start_dates.append(last_start_date)
        return iter([observations])

    monkeypatch.setattr(core_metrics, "observations_by_start", by_start)
    monkeypatch.setattr(core_metrics, "ocean_mask", _ocean_mask)
    monkeypatch.setattr(
        core_metrics,
        "smoothing_controlled_rmsd_class4_validation",
        _temperature_only(core_metrics.smoothing_controlled_rmsd_class4_validation),
    )
    last_start_date = datetime.date(2030, 1, 1)
    core_metrics.smoothing_controlled_rmsd_of_variables_compared_to_observations(
        challenger, climatology_dataset=_climatology(), last_start_date=last_start_date
    )

    assert last_start_dates == [last_start_date]


def test_the_cached_ocean_weights_give_the_gaussian_means_bit_for_bit() -> None:
    latitudes, longitudes = _grid(1 / 12)
    generator = numpy.random.default_rng(7)
    values = generator.normal(0.0, 1.0, (3, 2, len(latitudes), len(longitudes)))
    values[:, :, 10:40, 20:70] = numpy.nan
    values[:, 1, 100:130, 5:30] = numpy.nan
    cache = smoothing_controlled_rmsd.OceanWeightsCache()
    uncached = smoothing_controlled_rmsd.grid_gaussian_means(values, latitudes, longitudes)
    first = smoothing_controlled_rmsd.grid_gaussian_means(values, latitudes, longitudes, weights_cache=cache)
    second = smoothing_controlled_rmsd.grid_gaussian_means(values, latitudes, longitudes, weights_cache=cache)
    assert numpy.array_equal(first, uncached, equal_nan=True)
    assert numpy.array_equal(second, uncached, equal_nan=True)
    full = smoothing_controlled_rmsd.OceanWeightsCache(maximum_bytes=0)
    assert numpy.array_equal(
        smoothing_controlled_rmsd.grid_gaussian_means(values, latitudes, longitudes, weights_cache=full),
        uncached,
        equal_nan=True,
    )


def test_a_full_ocean_weights_cache_drops_the_least_recently_used_patterns_and_keeps_the_means() -> None:
    latitudes, longitudes = _grid(1 / 12)
    generator = numpy.random.default_rng(11)
    fields = [generator.normal(0.0, 1.0, (len(latitudes), len(longitudes))) for _ in range(3)]
    for index, field in enumerate(fields):
        field[10 + 20 * index : 30 + 20 * index, 40:60] = numpy.nan
    pattern_bytes = len(SIGMAS_KILOMETERS) * len(latitudes) * len(longitudes) * 8
    cache = smoothing_controlled_rmsd.OceanWeightsCache(maximum_bytes=2 * pattern_bytes)

    for field in fields + fields[:1]:
        assert numpy.array_equal(
            smoothing_controlled_rmsd.grid_gaussian_means(field, latitudes, longitudes, weights_cache=cache),
            smoothing_controlled_rmsd.grid_gaussian_means(field, latitudes, longitudes),
            equal_nan=True,
        )

    keys = [(field.shape, numpy.packbits(numpy.isfinite(field)).tobytes()) for field in fields]
    assert list(cache.weights) == [keys[2], keys[0]]


def _land_ocean_mask() -> xarray.DataArray:
    ocean_mask = _ocean_mask()
    ocean_mask[:, 30:60, 40:80] = False
    return ocean_mask


def _controlled_by_start(observations: xarray.Dataset, challenger: xarray.Dataset) -> pandas.DataFrame:
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    return smoothing_controlled_rmsd_class4_validation(
        challenger_dataset=challenger,
        reference_dataset=[
            observations.isel(observation=observations[first_day_key].values == first_day) for first_day in FIRST_DAYS
        ],
        ocean_mask=_land_ocean_mask(),
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        climatology_dataset=_climatology(),
    )


def _assert_identical_tables(table: pandas.DataFrame, expected: pandas.DataFrame) -> None:
    pandas.testing.assert_frame_equal(table, expected, check_exact=True)
    for variable_key, statistics in expected.attrs[smoothing_controlled_rmsd.SUFFICIENT_STATISTICS_ATTRIBUTE].items():
        pandas.testing.assert_frame_equal(
            table.attrs[smoothing_controlled_rmsd.SUFFICIENT_STATISTICS_ATTRIBUTE][variable_key],
            statistics,
            check_exact=True,
        )


def test_the_scores_do_not_depend_on_how_many_start_dates_are_scored_together(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    monkeypatch.setattr(smoothing_controlled_rmsd, "_STARTS_PER_STATISTICS_BATCH", len(FIRST_DAYS))
    single_batch = _controlled_by_start(observations, challenger)

    for starts_per_batch in (1, 4):
        monkeypatch.setattr(smoothing_controlled_rmsd, "_STARTS_PER_STATISTICS_BATCH", starts_per_batch)
        _assert_identical_tables(_controlled_by_start(observations, challenger), single_batch)


def test_the_ocean_weights_cache_does_not_change_the_scores(monkeypatch, observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    cached = _controlled_by_start(observations, challenger)
    monkeypatch.setattr(
        smoothing_controlled_rmsd,
        "OceanWeightsCache",
        functools.partial(smoothing_controlled_rmsd.OceanWeightsCache, maximum_bytes=0),
    )

    _assert_identical_tables(_controlled_by_start(observations, challenger), cached)


def test_the_smoothed_anomaly_takes_the_climatology_at_the_observation_time() -> None:
    """
    A forecast equal to the January climatology, under a climatology that only shifts by a constant from month to
    month, has an anomaly that is uniform in space at any time, so its Gaussian means at an observation must equal
    the point anomaly at the observation time, at every width. The second lead day crosses mid January, where the
    monthly interpolation changes months.
    """
    first_day = numpy.datetime64("2024-01-15", "ns")
    latitudes, longitudes = _grid(1 / 12)
    field = _climatology_field(latitudes, longitudes)
    challenger = xarray.Dataset(
        {
            TEMPERATURE: (
                [
                    Dimension.FIRST_DAY_DATETIME.key(),
                    Dimension.LEAD_DAY_INDEX.key(),
                    Dimension.DEPTH.key(),
                    Dimension.LATITUDE.key(),
                    Dimension.LONGITUDE.key(),
                ],
                numpy.broadcast_to(field, (1, LEAD_DAYS_COUNT, len(MODEL_DEPTHS)) + field.shape).copy(),
            )
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): [first_day],
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(LEAD_DAYS_COUNT),
            Dimension.DEPTH.key(): MODEL_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )
    climatology = _climatology()
    month_shifts = 0.5 * numpy.arange(12)
    climatology[TEMPERATURE] = climatology[TEMPERATURE] + xarray.DataArray(month_shifts, dims=Dimension.TIME.key())
    generator = numpy.random.default_rng(3)
    records = []
    for lead in range(LEAD_DAYS_COUNT):
        hours = numpy.linspace(1.0, 23.0, OBSERVATIONS_PER_DAY)
        observation_latitudes = generator.uniform(FIRST_LATITUDE + 2, FIRST_LATITUDE + 8, OBSERVATIONS_PER_DAY)
        observation_longitudes = generator.uniform(FIRST_LONGITUDE + 2, FIRST_LONGITUDE + 8, OBSERVATIONS_PER_DAY)
        records.append(
            pandas.DataFrame(
                {
                    Dimension.TIME.key(): first_day
                    + numpy.timedelta64(lead, "D")
                    + (hours * 3600).astype("timedelta64[s]"),
                    Dimension.LATITUDE.key(): observation_latitudes,
                    Dimension.LONGITUDE.key(): observation_longitudes,
                    Dimension.FIRST_DAY_DATETIME.key(): first_day,
                    Dimension.DEPTH.key(): 0.0,
                    TEMPERATURE: _climatology_values(observation_latitudes, observation_longitudes)
                    + generator.standard_normal(OBSERVATIONS_PER_DAY),
                }
            )
        )
    dataframe = pandas.concat(records, ignore_index=True)
    observations = xarray.Dataset({column: ("observation", dataframe[column].values) for column in dataframe.columns})
    ocean_mask = _ocean_mask()
    ocean_mask[:, :, ocean_mask[Dimension.LONGITUDE.key()].values > -45.0] = False
    captured = []
    original = smoothing_controlled_rmsd.score_smoothing_controlled_rmsd
    smoothing_controlled_rmsd.score_smoothing_controlled_rmsd = lambda statistics: captured.append(
        statistics
    ) or original(statistics)
    try:
        smoothing_controlled_rmsd_class4_validation(
            challenger_dataset=challenger,
            reference_dataset=observations,
            ocean_mask=ocean_mask,
            variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
            climatology_dataset=climatology,
        )
    finally:
        smoothing_controlled_rmsd.score_smoothing_controlled_rmsd = original

    statistics = captured[0]
    assert (statistics.groupby("lead_day")["count"].first() > 0).all()
    for column in ("sum_aa", "sum_ya", "sum_a"):
        by_width = statistics.pivot_table(index=["lead_day", "depth_bin"], columns="width_km", values=column)
        numpy.testing.assert_allclose(
            by_width.values, numpy.repeat(by_width[[0.0]].values, by_width.shape[1], axis=1), rtol=1e-9
        )
