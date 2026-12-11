# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import datetime
import functools

import jsonschema
import numpy
import pandas
import pytest
import xarray
from scipy.ndimage import gaussian_filter

import oceanbench.core.anomaly_statistics as anomaly_statistics
import oceanbench.core.metrics as core_metrics
from oceanbench.core.anomaly_statistics import (
    GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT,
    KILOMETERS_PER_DEGREE,
    SIGMAS_KILOMETERS,
    SMOOTHING_MARGIN_KILOMETERS,
    SMOOTHING_WIDTHS_KILOMETERS,
    STATISTICS_COLUMNS,
    STATISTICS_KEY_COLUMNS,
    _sufficient_statistics_of_group,
    captured_drawn_by_cell,
    captured_drawn_table,
    class4_anomaly_statistics,
    gaussian_means,
    prepare_climatology_variable,
    read_sufficient_statistics,
    region_with_smoothing_margin,
    write_sufficient_statistics,
)
from oceanbench.core.classIV import class4_rmsd_and_sums
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.ocean_mask import OCEAN_MASK_DEPTHS
from oceanbench.core.regions import custom_region, resolve_region, subset_dataset_to_region
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.scores import (
    CAPTURED_DRAWN_ROW_FIELD,
    CAPTURED_DRAWN_START_DATES_FIELD,
    CLASS4_METRIC_FUNCTION_NAME,
    rows_with_captured_drawn,
    score_rows,
    scores_document,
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


def _statistics(
    challenger: xarray.Dataset, observations, ocean_mask: xarray.DataArray | None = None, climatology=None
) -> pandas.DataFrame:
    return class4_anomaly_statistics(
        challenger_dataset=challenger,
        reference_dataset=observations,
        ocean_mask=_ocean_mask() if ocean_mask is None else ocean_mask,
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        climatology_dataset=_climatology() if climatology is None else climatology,
    )[TEMPERATURE]


def _plain(challenger: xarray.Dataset, observations: xarray.Dataset) -> pandas.DataFrame:
    table, _ = class4_rmsd_and_sums(
        challenger_dataset=challenger,
        reference_dataset=observations,
        ocean_mask=_ocean_mask(),
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        keep_sums=False,
    )
    return table


def _unsmoothed(table: pandas.DataFrame) -> pandas.DataFrame:
    return table[(table["width_km"] == 0.0) & (table["count"] > 0)].set_index(["depth_bin", "lead_day"])


def _blurred(anomalies: numpy.ndarray, sigma_kilometers: float) -> numpy.ndarray:
    grid_kilometers = KILOMETERS_PER_DEGREE / 12
    return gaussian_filter(
        anomalies,
        sigma=(0, 0, sigma_kilometers / grid_kilometers, sigma_kilometers / grid_kilometers / numpy.cos(0.43)),
        mode="nearest",
    )


def test_the_rmsd_of_each_class4_row_is_its_bias_and_its_captured_and_drawn_shares(
    observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    rows = rows_with_captured_drawn(
        score_rows(CLASS4_METRIC_FUNCTION_NAME, _plain(challenger, observations)),
        {TEMPERATURE: _statistics(challenger, observations)},
    )
    scored_rows = [row for row in rows if row["value"] is not None]

    assert scored_rows
    for row in scored_rows:
        cell = row[CAPTURED_DRAWN_ROW_FIELD]
        assert cell["smoothing_widths_km"] == list(SMOOTHING_WIDTHS_KILOMETERS)
        assert row["value"] ** 2 == pytest.approx(
            cell["bias"] ** 2 + cell["observed_variance"] * (1 + cell["drawn"][0] - 2 * cell["captured"][0]),
            rel=1e-9,
        )
    for row in [row for row in scored_rows if row["lead_day"] == 1]:
        assert row[CAPTURED_DRAWN_ROW_FIELD]["count"] == row["observations"] - row["missing"]


@pytest.mark.parametrize("factor", [0.3, 2.5, -1.0])
def test_scaling_the_forecast_anomaly_scales_captured_and_its_square_scales_drawn(
    observations, displaced_anomalies, factor
) -> None:
    reference = captured_drawn_table(_statistics(_challenger(displaced_anomalies), observations))
    scaled = captured_drawn_table(_statistics(_challenger(factor * displaced_anomalies), observations))

    numpy.testing.assert_allclose(scaled["captured"], factor * reference["captured"], rtol=1e-8, atol=1e-12)
    numpy.testing.assert_allclose(scaled["drawn"], factor**2 * reference["drawn"], rtol=1e-8, atol=1e-12)
    pandas.testing.assert_series_equal(scaled["observed_variance"], reference["observed_variance"])


def test_a_wider_smoothing_draws_less_and_a_blurred_forecast_draws_less_than_the_original(
    observations, displaced_anomalies
) -> None:
    original = captured_drawn_table(_statistics(_challenger(displaced_anomalies), observations))
    blurred = captured_drawn_table(_statistics(_challenger(_blurred(displaced_anomalies, 30.0)), observations))

    for _, cell in original[original["count"] > 0].groupby(["depth_bin", "lead_day"]):
        assert (numpy.diff(cell.sort_values("width_km")["drawn"].values) < 0).all()
    assert (_unsmoothed(blurred)["drawn"] < _unsmoothed(original)["drawn"]).all()


def _sums_of_start(first_day: str, observed: numpy.ndarray, forecast: numpy.ndarray) -> dict:
    return {
        "first_day": pandas.Timestamp(first_day),
        "depth_bin": "surface",
        "lead_day": 0,
        "width_km": 0.0,
        "count": len(observed),
        "sum_yy": numpy.sum(observed**2),
        "sum_aa": numpy.sum(forecast**2),
        "sum_ya": numpy.sum(observed * forecast),
        "sum_y": numpy.sum(observed),
        "sum_a": numpy.sum(forecast),
    }


def test_captured_and_drawn_are_the_shares_of_the_anomalies_pooled_over_all_starts() -> None:
    generator = numpy.random.default_rng(5)
    observed = generator.normal(0.4, 1.0, 90)
    forecast = 0.6 * observed + generator.normal(-0.2, 0.5, 90)
    statistics = pandas.DataFrame(
        [
            _sums_of_start(first_day, observed[part], forecast[part])
            for first_day, part in zip(["2024-01-03", "2024-01-10", "2024-01-17"], numpy.split(numpy.arange(90), 3))
        ]
    )

    cell = captured_drawn_table(statistics).iloc[0]

    observed_variance = numpy.var(observed)
    assert cell["count"] == 90
    assert cell["observed_variance"] == pytest.approx(observed_variance, rel=1e-12)
    assert cell["bias"] == pytest.approx(numpy.mean(forecast) - numpy.mean(observed), rel=1e-12)
    assert cell["captured"] == pytest.approx(numpy.cov(forecast, observed, ddof=0)[0, 1] / observed_variance, rel=1e-12)
    assert cell["drawn"] == pytest.approx(numpy.var(forecast) / observed_variance, rel=1e-12)


def test_a_cell_without_observations_has_no_captured_and_drawn_shares() -> None:
    empty = _sums_of_start("2024-01-03", numpy.array([]), numpy.array([]))
    statistics = pandas.DataFrame([empty | {"width_km": width} for width in SMOOTHING_WIDTHS_KILOMETERS])

    cell = captured_drawn_by_cell({TEMPERATURE: statistics})[(TEMPERATURE, "surface", 0)]

    assert cell["count"] == 0
    assert cell["observed_variance"] is None and cell["bias"] is None
    assert cell["captured"] == [None] * len(SMOOTHING_WIDTHS_KILOMETERS)
    assert cell["drawn"] == [None] * len(SMOOTHING_WIDTHS_KILOMETERS)


def _class4_row(lead_day: int, reference: str = "observations") -> dict:
    return {
        "metric": "rmsd_of_variables",
        "reference": reference,
        "variable": "temperature",
        "standard_name": TEMPERATURE,
        "depth": "surface",
        "unit": "°C",
        "lead_day": lead_day,
        "value": 1.0,
    }


def test_the_captured_and_drawn_field_goes_to_the_class4_row_of_its_variable_depth_and_lead_day() -> None:
    generator = numpy.random.default_rng(8)
    observed = generator.normal(size=20)
    statistics = pandas.DataFrame(
        [
            _sums_of_start("2024-01-03", observed, scale * observed) | {"width_km": width}
            for width, scale in zip(SMOOTHING_WIDTHS_KILOMETERS, [1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
        ]
    )
    rows = [_class4_row(1), _class4_row(2), _class4_row(1, reference="glorys_reanalysis")]

    with_field = rows_with_captured_drawn(rows, {TEMPERATURE: statistics})

    assert with_field[0][CAPTURED_DRAWN_ROW_FIELD]["count"] == 20
    numpy.testing.assert_allclose(with_field[0][CAPTURED_DRAWN_ROW_FIELD]["captured"], [1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    numpy.testing.assert_allclose(with_field[0][CAPTURED_DRAWN_ROW_FIELD]["drawn"], [1.0, 0.81, 0.64, 0.49, 0.36, 0.25])
    assert with_field[1:] == rows[1:]


def test_the_scores_file_schema_accepts_the_captured_and_drawn_field_and_rejects_a_malformed_one(
    observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    document = scores_document(
        "synthetic",
        "",
        challenger,
        resolve_region("global"),
        {CLASS4_METRIC_FUNCTION_NAME: _plain(challenger, observations)},
        {},
        {TEMPERATURE: _statistics(challenger, observations)},
    )
    row = next(row for row in document["rows"] if CAPTURED_DRAWN_ROW_FIELD in row)
    cell = row[CAPTURED_DRAWN_ROW_FIELD]

    validate_against_schema(document, "scores-v1")
    assert document[CAPTURED_DRAWN_START_DATES_FIELD] == [str(day)[:10] for day in FIRST_DAYS]
    assert len(cell["per_start"]["error_square_sum"]) == len(FIRST_DAYS)
    for malformed in (
        cell | {"captured": ["high"] * len(cell["captured"])},
        {key: value for key, value in cell.items() if key != "drawn"},
        cell | {"count": -1},
        cell | {"smoothing_widths_km": []},
        cell | {"error_bars": cell["error_bars"] | {"captured": [0.1]}},
        cell | {"error_bars": cell["error_bars"] | {"map_covariance": [0.1, 0.2]}},
        cell | {"per_start": cell["per_start"] | {"count": [1.5]}},
        cell | {"per_start": {key: value for key, value in cell["per_start"].items() if key != "error_sum"}},
    ):
        with pytest.raises(jsonschema.ValidationError):
            validate_against_schema(document | {"rows": [row | {CAPTURED_DRAWN_ROW_FIELD: malformed}]}, "scores-v1")


def test_the_statistics_are_read_back_as_written_and_earlier_columns_are_left_out(
    tmp_path, observations, displaced_anomalies
) -> None:
    statistics = _statistics(_challenger(displaced_anomalies), observations)
    write_sufficient_statistics({TEMPERATURE: statistics.assign(total=1.0)}, tmp_path / "statistics.npz")

    read_back = read_sufficient_statistics(tmp_path / "statistics.npz")[TEMPERATURE]

    assert read_back.columns.tolist() == STATISTICS_KEY_COLUMNS + STATISTICS_COLUMNS
    pandas.testing.assert_frame_equal(read_back, statistics[read_back.columns], check_dtype=False, check_exact=True)


_INTERIOR_OBSERVATIONS = pandas.DataFrame(
    {
        Dimension.LATITUDE.key(): numpy.linspace(23.0, 27.0, 40),
        Dimension.LONGITUDE.key(): numpy.linspace(-47.0, -43.0, 40),
        Dimension.DEPTH.key(): 0.0,
    }
)


def _eddy_data_array(step: float) -> xarray.DataArray:
    latitudes, longitudes = _grid(step)
    latitude_grid, longitude_grid = numpy.meshgrid(latitudes, longitudes, indexing="ij")
    return xarray.DataArray(
        _eddy_field(latitude_grid, longitude_grid, _eddies(3))[None],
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


def test_the_statistics_are_the_six_sums_of_the_anomalies() -> None:
    observed = numpy.random.default_rng(3).normal(size=50)
    smoothed = numpy.full((len(SIGMAS_KILOMETERS), len(observed)), numpy.nan)

    statistics = _sufficient_statistics_of_group(observed, 0.5 * observed, numpy.zeros_like(observed), smoothed)

    assert list(statistics) == STATISTICS_COLUMNS == ["count", "sum_yy", "sum_aa", "sum_ya", "sum_y", "sum_a"]
    numpy.testing.assert_allclose(statistics["sum_ya"], 0.5 * numpy.sum(observed**2))
    numpy.testing.assert_allclose(statistics["sum_a"], 0.5 * numpy.sum(observed))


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
    monkeypatch.setattr(anomaly_statistics, "load_mean_dynamic_topography", lambda resolution: mean_dynamic_topography)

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


def _regional_statistics(monkeypatch, challenger, observations, region) -> pandas.DataFrame:
    monkeypatch.setattr(core_metrics, "observations", lambda dataset: observations)
    monkeypatch.setattr(
        core_metrics, "observations_by_start", lambda dataset, last_start_date=None: iter([observations])
    )
    monkeypatch.setattr(core_metrics, "CLASS4_VARIABLES", [Variable.SEA_WATER_POTENTIAL_TEMPERATURE])
    monkeypatch.setattr(core_metrics, "ocean_mask", _ocean_mask)
    return core_metrics.class4_anomaly_statistics_compared_to_observations(
        challenger, region=region, climatology_dataset=_climatology()
    )[TEMPERATURE]


def test_regional_box_edges_are_smoothed_with_the_challenger_outside_the_box(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    box = custom_region("box", "Box", FIRST_LATITUDE + 2, FIRST_LATITUDE + 8, FIRST_LONGITUDE + 2, FIRST_LONGITUDE + 8)
    whole_domain = _statistics(challenger, observations)

    regional = _regional_statistics(monkeypatch, challenger, observations, box)
    box_only = _statistics(subset_dataset_to_region(challenger, box), observations)

    pandas.testing.assert_frame_equal(regional, whole_domain)
    assert not numpy.allclose(box_only["sum_aa"].values, regional["sum_aa"].values)


def test_regional_statistics_count_the_observations_of_the_class4_rmsd(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    box = custom_region(
        "box", "Box", FIRST_LATITUDE + 2.05, FIRST_LATITUDE + 7.95, FIRST_LONGITUDE + 2.05, FIRST_LONGITUDE + 7.95
    )
    regional = _regional_statistics(monkeypatch, challenger, observations, box)
    plain = core_metrics.rmsd_of_variables_compared_to_observations(challenger, region=box)

    first_lead_day = regional[(regional["width_km"] == 0.0) & (regional["lead_day"] == 0)]

    assert (plain["Missing"] > 0).all()  # observations between the box edge and the grid are missing
    assert first_lead_day["count"].sum() == (plain["Observations"] - plain["Missing"]).sum()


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
        anomaly_statistics.climatology_at_observations(climatology, observation_group, month_cache=month_cache)

    assert sorted(month_cache) == [6, 7]  # July and August, zero based


def test_a_challenger_equal_to_the_climatology_on_another_grid_with_coasts_has_no_anomaly(observations) -> None:
    challenger = _challenger(numpy.zeros((len(FIRST_DAYS), LEAD_DAYS_COUNT) + (len(_grid(1 / 4)[0]),) * 2), step=1 / 4)
    ocean_mask = _ocean_mask()
    ocean_mask[:, :, ocean_mask[Dimension.LONGITUDE.key()].values > -45.0] = False

    statistics = _statistics(challenger, observations, ocean_mask=ocean_mask)

    numpy.testing.assert_allclose(statistics.loc[statistics["width_km"] > 0.0, "sum_aa"].values, 0.0, atol=1e-18)


def test_an_uneven_grid_spacing_raises() -> None:
    latitudes = numpy.concatenate([numpy.arange(-5.0, 0.0, 1.0), numpy.arange(0.0, 5.0, 0.25)])
    longitudes = numpy.arange(0.0, 10.0, 0.25)

    with pytest.raises(ValueError, match="uniform latitude spacing"):
        anomaly_statistics.grid_gaussian_means(numpy.zeros((len(latitudes), len(longitudes))), latitudes, longitudes)


def test_a_longitude_grid_across_the_date_line_is_uniform() -> None:
    latitudes = numpy.arange(-5.0, 5.0, 0.25)
    longitudes = numpy.concatenate([numpy.arange(170.0, 180.0, 0.25), numpy.arange(-180.0, -170.0, 0.25)])

    means = anomaly_statistics.grid_gaussian_means(numpy.ones((len(latitudes), len(longitudes))), latitudes, longitudes)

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
    monkeypatch.setattr(core_metrics, "CLASS4_VARIABLES", [Variable.SEA_WATER_POTENTIAL_TEMPERATURE])
    last_start_date = datetime.date(2030, 1, 1)
    core_metrics.class4_anomaly_statistics_compared_to_observations(
        challenger, climatology_dataset=_climatology(), last_start_date=last_start_date
    )

    assert last_start_dates == [last_start_date]


def test_the_cached_ocean_weights_give_the_gaussian_means_bit_for_bit() -> None:
    latitudes, longitudes = _grid(1 / 12)
    generator = numpy.random.default_rng(7)
    values = generator.normal(0.0, 1.0, (3, 2, len(latitudes), len(longitudes)))
    values[:, :, 10:40, 20:70] = numpy.nan
    values[:, 1, 100:130, 5:30] = numpy.nan
    cache = anomaly_statistics.OceanWeightsCache()
    uncached = anomaly_statistics.grid_gaussian_means(values, latitudes, longitudes)
    first = anomaly_statistics.grid_gaussian_means(values, latitudes, longitudes, weights_cache=cache)
    second = anomaly_statistics.grid_gaussian_means(values, latitudes, longitudes, weights_cache=cache)
    assert numpy.array_equal(first, uncached, equal_nan=True)
    assert numpy.array_equal(second, uncached, equal_nan=True)
    full = anomaly_statistics.OceanWeightsCache(maximum_bytes=0)
    assert numpy.array_equal(
        anomaly_statistics.grid_gaussian_means(values, latitudes, longitudes, weights_cache=full),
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
    cache = anomaly_statistics.OceanWeightsCache(maximum_bytes=2 * pattern_bytes)

    for field in fields + fields[:1]:
        assert numpy.array_equal(
            anomaly_statistics.grid_gaussian_means(field, latitudes, longitudes, weights_cache=cache),
            anomaly_statistics.grid_gaussian_means(field, latitudes, longitudes),
            equal_nan=True,
        )

    keys = [(field.shape, numpy.packbits(numpy.isfinite(field)).tobytes()) for field in fields]
    assert list(cache.weights) == [keys[2], keys[0]]


def _land_ocean_mask() -> xarray.DataArray:
    ocean_mask = _ocean_mask()
    ocean_mask[:, 30:60, 40:80] = False
    return ocean_mask


def _statistics_by_start(observations: xarray.Dataset, challenger: xarray.Dataset) -> pandas.DataFrame:
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    return _statistics(
        challenger,
        [observations.isel(observation=observations[first_day_key].values == first_day) for first_day in FIRST_DAYS],
        ocean_mask=_land_ocean_mask(),
    )


def test_the_statistics_do_not_depend_on_how_many_start_dates_are_computed_together(
    monkeypatch, observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    monkeypatch.setattr(anomaly_statistics, "_STARTS_PER_STATISTICS_BATCH", len(FIRST_DAYS))
    single_batch = _statistics_by_start(observations, challenger)

    for starts_per_batch in (1, 4):
        monkeypatch.setattr(anomaly_statistics, "_STARTS_PER_STATISTICS_BATCH", starts_per_batch)
        pandas.testing.assert_frame_equal(
            _statistics_by_start(observations, challenger), single_batch, check_exact=True
        )


def test_the_ocean_weights_cache_does_not_change_the_statistics(monkeypatch, observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    cached = _statistics_by_start(observations, challenger)
    monkeypatch.setattr(
        anomaly_statistics,
        "OceanWeightsCache",
        functools.partial(anomaly_statistics.OceanWeightsCache, maximum_bytes=0),
    )

    pandas.testing.assert_frame_equal(_statistics_by_start(observations, challenger), cached, check_exact=True)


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
    climatology[TEMPERATURE] = climatology[TEMPERATURE] + xarray.DataArray(
        0.5 * numpy.arange(12), dims=Dimension.TIME.key()
    )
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

    statistics = _statistics(challenger, observations, ocean_mask=ocean_mask, climatology=climatology)

    assert (statistics.groupby("lead_day")["count"].first() > 0).all()
    for column in ("sum_aa", "sum_ya", "sum_a"):
        by_width = statistics.pivot_table(index=["lead_day", "depth_bin"], columns="width_km", values=column)
        numpy.testing.assert_allclose(
            by_width.values, numpy.repeat(by_width[[0.0]].values, by_width.shape[1], axis=1), rtol=1e-9
        )
