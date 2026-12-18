# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import logging

import jsonschema
import numpy
import pandas
import pytest
import xarray

import oceanbench.core.anomaly_statistics as anomaly_statistics
import oceanbench.core.classIV as classIV
import oceanbench.core.metrics as core_metrics
from oceanbench.core.anomaly_statistics import (
    GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT,
    STATISTICS_COLUMNS,
    PointClimatologyUnavailableError,
    STATISTICS_KEY_COLUMNS,
    captured_drawn_by_cell,
    captured_drawn_table,
    class4_anomaly_sums,
    merged_sufficient_statistics,
    point_climatology_reader,
    _prepare_climatology_variable,
    read_sufficient_statistics,
    write_sufficient_statistics,
)
from oceanbench.core.classIV import class4_rmsd_and_sums, class4_rmsd_and_sums_by_start
from oceanbench.core.classIV_support import _horizontally_interpolated_profiles, interpolate_vertically_bracket
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.ocean_mask import OCEAN_MASK_DEPTHS
from oceanbench.core.regions import custom_region, resolve_region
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
KILOMETERS_PER_DEGREE = 111.195
EDDY_RADIUS_KILOMETERS = 40.0
EDDY_COUNT = 15
DISPLACEMENT_KILOMETERS = 45.0
OBSERVATIONS_PER_DAY = 300
OBSERVATION_NOISE = 0.1
MONTHLY_SHIFT = 0.5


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


def _challenger(anomalies: numpy.ndarray, first_days: numpy.ndarray = FIRST_DAYS) -> xarray.Dataset:
    latitudes, longitudes = _grid(1 / 12)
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
            Dimension.FIRST_DAY_DATETIME.key(): first_days,
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(LEAD_DAYS_COUNT),
            Dimension.DEPTH.key(): MODEL_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def _climatology(monthly_shift: float = 0.0) -> xarray.Dataset:
    latitudes, longitudes = _grid(1 / 12)
    field = _climatology_field(latitudes, longitudes)
    return xarray.Dataset(
        {
            TEMPERATURE: (
                [Dimension.TIME.key(), Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
                field[None, None]
                + monthly_shift * numpy.arange(12)[:, None, None, None]
                + 0 * MODEL_DEPTHS[:, None, None],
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


def _land_ocean_mask() -> xarray.DataArray:
    ocean_mask = _ocean_mask()
    ocean_mask[:, 30:60, 40:80] = False
    return ocean_mask


@pytest.fixture(scope="module")
def observations() -> xarray.Dataset:
    return _observations()


@pytest.fixture(scope="module")
def displaced_anomalies() -> numpy.ndarray:
    return _forecast_anomalies(1 / 12, DISPLACEMENT_KILOMETERS)


def _class4(
    challenger: xarray.Dataset,
    observations: xarray.Dataset,
    keep_sums: bool = False,
    ocean_mask: xarray.DataArray | None = None,
    climatology: xarray.Dataset | None = None,
):
    return class4_rmsd_and_sums(
        challenger_dataset=challenger,
        reference_dataset=observations,
        ocean_mask=_ocean_mask() if ocean_mask is None else ocean_mask,
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        keep_sums=keep_sums,
        point_climatology=point_climatology_reader(
            _climatology() if climatology is None else climatology, [TEMPERATURE]
        ),
    )


def _statistics(challenger: xarray.Dataset, observations: xarray.Dataset) -> pandas.DataFrame:
    return _class4(challenger, observations).anomaly_statistics[TEMPERATURE]


def test_the_rmsd_of_each_class4_row_is_its_bias_and_its_captured_and_drawn_shares(
    observations, displaced_anomalies
) -> None:
    results = _class4(_challenger(displaced_anomalies), observations)
    rows = rows_with_captured_drawn(score_rows(CLASS4_METRIC_FUNCTION_NAME, results.table), results.anomaly_statistics)
    scored_rows = [row for row in rows if row["value"] is not None]

    assert scored_rows
    for row in scored_rows:
        cell = row[CAPTURED_DRAWN_ROW_FIELD]
        assert row["value"] ** 2 == pytest.approx(
            cell["bias"] ** 2 + cell["observed_variance"] * (1 + cell["drawn"] - 2 * cell["captured"]),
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


def test_a_challenger_equal_to_the_climatology_has_no_anomaly(observations) -> None:
    statistics = _statistics(_challenger(numpy.zeros((len(FIRST_DAYS), LEAD_DAYS_COUNT) + (121, 121))), observations)

    assert (statistics["count"] > 0).all()
    numpy.testing.assert_allclose(statistics[["sum_aa", "sum_ya", "sum_a"]].values, 0.0, atol=1e-18)


def _sums_of_start(first_day: str, observed: numpy.ndarray, forecast: numpy.ndarray) -> dict:
    return {
        "first_day": pandas.Timestamp(first_day),
        "depth_bin": "surface",
        "lead_day": 0,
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
    statistics = pandas.DataFrame([_sums_of_start("2024-01-03", numpy.array([]), numpy.array([]))])

    cell = captured_drawn_by_cell({TEMPERATURE: statistics})[(TEMPERATURE, "surface", 0)]

    assert cell["count"] == 0
    assert cell["observed_variance"] is None and cell["bias"] is None
    assert cell["captured"] is None and cell["drawn"] is None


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
    observed = numpy.random.default_rng(8).normal(size=20)
    statistics = pandas.DataFrame([_sums_of_start("2024-01-03", observed, 0.8 * observed)])
    rows = [_class4_row(1), _class4_row(2), _class4_row(1, reference="glorys_reanalysis")]

    with_field = rows_with_captured_drawn(rows, {TEMPERATURE: statistics})

    assert with_field[0][CAPTURED_DRAWN_ROW_FIELD]["count"] == 20
    assert with_field[0][CAPTURED_DRAWN_ROW_FIELD]["captured"] == pytest.approx(0.8)
    assert with_field[0][CAPTURED_DRAWN_ROW_FIELD]["drawn"] == pytest.approx(0.64)
    assert with_field[1:] == rows[1:]


def test_the_scores_file_schema_accepts_the_captured_and_drawn_field_and_rejects_a_malformed_one(
    observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    results = _class4(challenger, observations)
    document = scores_document(
        "synthetic",
        "",
        challenger,
        resolve_region("global"),
        {CLASS4_METRIC_FUNCTION_NAME: results.table},
        {},
        results.anomaly_statistics,
    )
    row = next(row for row in document["rows"] if CAPTURED_DRAWN_ROW_FIELD in row)
    cell = row[CAPTURED_DRAWN_ROW_FIELD]

    error_bars = {"map_covariance": [1e-4, 0.0, 1e-4], "captured": [0.1, 0.2], "drawn": [0.3, 0.4], "rmsd": [0.5, 0.6]}

    validate_against_schema(document, "scores-v1")
    validate_against_schema(
        document | {"rows": [row | {CAPTURED_DRAWN_ROW_FIELD: cell | {"error_bars": error_bars}}]}, "scores-v1"
    )
    assert document[CAPTURED_DRAWN_START_DATES_FIELD] == [str(day)[:10] for day in FIRST_DAYS]
    assert len(cell["per_start"]["error_square_sum"]) == len(FIRST_DAYS)
    for malformed in (
        cell | {"captured": "high"},
        cell | {"captured": [cell["captured"]]},
        {key: value for key, value in cell.items() if key != "drawn"},
        cell | {"count": -1},
        cell | {"error_bars": error_bars | {"captured": [0.1]}},
        cell | {"error_bars": error_bars | {"map_covariance": [0.1, 0.2]}},
        cell | {"per_start": cell["per_start"] | {"count": [1.5]}},
        cell | {"per_start": {key: value for key, value in cell["per_start"].items() if key != "error_sum"}},
    ):
        with pytest.raises(jsonschema.ValidationError):
            validate_against_schema(document | {"rows": [row | {CAPTURED_DRAWN_ROW_FIELD: malformed}]}, "scores-v1")


def test_the_statistics_are_read_back_as_written(tmp_path, observations, displaced_anomalies) -> None:
    statistics = _statistics(_challenger(displaced_anomalies), observations)
    write_sufficient_statistics({TEMPERATURE: statistics}, tmp_path / "statistics.npz")

    read_back = read_sufficient_statistics(tmp_path / "statistics.npz")[TEMPERATURE]

    assert read_back.columns.tolist() == STATISTICS_KEY_COLUMNS + STATISTICS_COLUMNS
    pandas.testing.assert_frame_equal(read_back, statistics, check_dtype=False, check_exact=True)


def test_the_anomaly_sums_are_the_six_sums_of_the_scored_observations() -> None:
    generator = numpy.random.default_rng(3)
    observed = generator.normal(size=60)
    model = observed + generator.normal(0.2, 0.3, 60)
    climatology = generator.normal(size=60)
    observed[3], model[7], climatology[11] = numpy.nan, numpy.nan, numpy.nan
    observations_dataframe = pandas.DataFrame(
        {
            "first_day": numpy.repeat(pandas.to_datetime(["2024-01-03", "2024-01-10"]), 30),
            "lead_day": numpy.tile(numpy.repeat([0, 1], 15), 2),
            "depth_bin": "surface",
            "observation_value": observed,
            "model_value": model,
        }
    )

    sums = class4_anomaly_sums(observations_dataframe, climatology)

    assert sums.columns.tolist() == STATISTICS_KEY_COLUMNS + STATISTICS_COLUMNS
    assert len(sums) == 4
    for row in sums.itertuples():
        is_cell = (
            (observations_dataframe["first_day"] == row.first_day)
            & (observations_dataframe["lead_day"] == row.lead_day)
        ).values
        is_scored = is_cell & numpy.isfinite(observed) & numpy.isfinite(model) & numpy.isfinite(climatology)
        observed_anomaly = observed[is_scored] - climatology[is_scored]
        forecast_anomaly = model[is_scored] - climatology[is_scored]
        assert row.count == is_scored.sum()
        numpy.testing.assert_allclose(
            [row.sum_yy, row.sum_aa, row.sum_ya, row.sum_y, row.sum_a],
            [
                numpy.sum(observed_anomaly**2),
                numpy.sum(forecast_anomaly**2),
                numpy.sum(observed_anomaly * forecast_anomaly),
                numpy.sum(observed_anomaly),
                numpy.sum(forecast_anomaly),
            ],
            rtol=1e-12,
        )
    assert sums["count"].sum() == 57


def _observation_table(times: numpy.ndarray, depths: numpy.ndarray | float = 0.0) -> pandas.DataFrame:
    generator = numpy.random.default_rng(13)
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): times,
            Dimension.LATITUDE.key(): generator.uniform(FIRST_LATITUDE + 1, FIRST_LATITUDE + 9, len(times)),
            Dimension.LONGITUDE.key(): generator.uniform(FIRST_LONGITUDE + 1, FIRST_LONGITUDE + 9, len(times)),
            Dimension.DEPTH.key(): depths,
        }
    )


def _linear_in_time(times: numpy.ndarray) -> numpy.ndarray:
    month_starts = pandas.date_range("2023-12-01", "2025-02-01", freq="MS")
    mid_months = month_starts[:-1] + (month_starts[1:] - month_starts[:-1]) / 2
    month_shifts = MONTHLY_SHIFT * ((mid_months.month.values - 1) % 12)
    return numpy.interp(
        pandas.DatetimeIndex(times).asi8.astype(float), mid_months.asi8.astype(float), month_shifts.astype(float)
    )


def test_the_point_climatology_is_linear_in_time_between_mid_months_across_the_year_end() -> None:
    times = pandas.date_range("2024-01-01", "2024-03-01", freq="7h").values
    observation_table = _observation_table(times)
    field_at_observations = (
        _climatology()[TEMPERATURE]
        .isel(time=0, depth=0)
        .interp(
            latitude=xarray.DataArray(observation_table[Dimension.LATITUDE.key()].values),
            longitude=xarray.DataArray(observation_table[Dimension.LONGITUDE.key()].values),
        )
    )

    point_climatology = point_climatology_reader(_climatology(MONTHLY_SHIFT), [TEMPERATURE])(
        TEMPERATURE, observation_table
    )

    numpy.testing.assert_allclose(point_climatology, field_at_observations.values + _linear_in_time(times), rtol=1e-9)


def test_the_point_climatology_interpolates_as_the_class4_across_the_longitude_seam_and_off_the_grid() -> None:
    generator = numpy.random.default_rng(5)
    latitudes, longitudes, depths = numpy.arange(-10.0, 10.5), numpy.arange(-180.0, 180.0), numpy.array([1.0, 50.0])
    field = generator.normal(15.0, 3.0, (len(depths), len(latitudes), len(longitudes)))
    field[:, 4, [5, 359]] = numpy.nan
    dimensions = [Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
    coordinates = {Dimension.DEPTH.key(): depths, Dimension.LATITUDE.key(): latitudes}
    month_field = xarray.DataArray(field, dims=dimensions, coords=coordinates | {Dimension.LONGITUDE.key(): longitudes})
    climatology = xarray.Dataset(
        {TEMPERATURE: ([Dimension.TIME.key(), *dimensions], numpy.broadcast_to(field, (12, *field.shape)))},
        coords=coordinates
        | {
            Dimension.LONGITUDE.key(): longitudes,
            Dimension.TIME.key(): pandas.date_range("2004-01-01", periods=12, freq="MS").values,
        },
    )
    observation_latitudes = numpy.concatenate([generator.uniform(-10, 10, 40), [3.0, 10.0, 10.5, -6.2, -6.2, 0.4]])
    observation_longitudes = numpy.concatenate(
        [generator.uniform(-200, 200, 40), [5.0, 179.5, 20.0, 179.7, 179.7, 5.2]]
    )
    observation_table = pandas.DataFrame(
        {
            Dimension.TIME.key(): numpy.datetime64("2024-02-02", "ns"),
            Dimension.LATITUDE.key(): observation_latitudes,
            Dimension.LONGITUDE.key(): observation_longitudes,
            Dimension.DEPTH.key(): numpy.concatenate([generator.uniform(0, 60, 40), [1.0, 50.0, 20.0, 5.0, 30.0, 1.0]]),
        }
    )
    class4_values = interpolate_vertically_bracket(
        _horizontally_interpolated_profiles(month_field, observation_table),
        depths,
        observation_table[Dimension.DEPTH.key()].values,
    )

    point_climatology = point_climatology_reader(climatology, [TEMPERATURE])(TEMPERATURE, observation_table)

    numpy.testing.assert_array_equal(point_climatology, class4_values)
    assert numpy.isnan(point_climatology).any() and not numpy.isnan(point_climatology).all()


def test_the_point_climatology_reads_the_given_months_once_when_it_is_built(monkeypatch) -> None:
    reads = []
    read_levels = anomaly_statistics._read_levels

    def counted_read_levels(climatology, month, block):
        reads.append(month)
        return read_levels(climatology, month, block)

    monkeypatch.setattr(anomaly_statistics, "_read_levels", counted_read_levels)
    point_climatology = point_climatology_reader(_climatology(MONTHLY_SHIFT), [TEMPERATURE], months=[11, 0, 1, 2])
    assert reads == [11, 0, 1, 2]

    for first_day in ("2024-01-03", "2024-01-05", "2024-03-06", "2024-01-03"):
        point_climatology(TEMPERATURE, _observation_table(numpy.array([numpy.datetime64(first_day, "ns")] * 5)))

    assert reads == [11, 0, 1, 2]


def test_the_point_climatology_refuses_observations_that_need_a_month_it_did_not_read() -> None:
    point_climatology = point_climatology_reader(_climatology(MONTHLY_SHIFT), [TEMPERATURE], months=[0, 1])

    with pytest.raises(ValueError, match="months \\[11\\]"):
        point_climatology(TEMPERATURE, _observation_table(numpy.array([numpy.datetime64("2024-01-03", "ns")] * 5)))


def test_climatology_levels_kept_as_integer_codes_give_back_the_values_read() -> None:
    encoding = {"scale_factor": 0.001, "add_offset": 20.0, "_FillValue": -32767, "dtype": "int16"}
    on_codes = numpy.array([[19.5, 20.123, numpy.nan]])
    off_codes = numpy.array([[19.5, 20.1234, numpy.nan]])

    packed = anomaly_statistics._packed(on_codes, encoding)

    assert packed.encoding is not None
    numpy.testing.assert_array_equal(anomaly_statistics._unpacked(packed), on_codes)
    assert anomaly_statistics._packed(off_codes, encoding).encoding is None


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

    sea_level_anomaly = _prepare_climatology_variable(sea_surface_height, Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key())

    numpy.testing.assert_allclose(sea_level_anomaly.values, 0.5 - 0.2 - GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT)


def test_the_statistics_do_not_depend_on_how_the_class4_rmsd_goes_through_the_start_dates(
    observations, displaced_anomalies
) -> None:
    challenger = _challenger(displaced_anomalies)
    all_starts = _class4(challenger, observations, ocean_mask=_land_ocean_mask()).anomaly_statistics
    with_sums = _class4(challenger, observations, keep_sums=True, ocean_mask=_land_ocean_mask()).anomaly_statistics
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    by_start = class4_rmsd_and_sums_by_start(
        challenger_dataset=challenger,
        start_reference_datasets=[
            observations.isel(observation=observations[first_day_key].values == first_day) for first_day in FIRST_DAYS
        ],
        ocean_mask=_land_ocean_mask(),
        variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        keep_sums=False,
        point_climatology=point_climatology_reader(_climatology(), [TEMPERATURE]),
    ).anomaly_statistics

    for statistics in (with_sums, by_start):
        pandas.testing.assert_frame_equal(statistics[TEMPERATURE], all_starts[TEMPERATURE], rtol=1e-12)


def test_shards_of_start_dates_merge_into_the_statistics_of_all_starts(observations, displaced_anomalies) -> None:
    challenger = _challenger(displaced_anomalies)
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    shards = [
        _class4(
            challenger.isel({first_day_key: part}),
            observations.isel(observation=numpy.isin(observations[first_day_key].values, FIRST_DAYS[part])),
        ).anomaly_statistics
        for part in (slice(3, 6), slice(0, 3))
    ]

    merged = merged_sufficient_statistics(shards)

    pandas.testing.assert_frame_equal(merged[TEMPERATURE], _statistics(challenger, observations), rtol=1e-12)


def _climatology_missing_from_the_second_call(calls: list) -> callable:
    def point_climatology(variable_key: str, observations: pandas.DataFrame) -> numpy.ndarray:
        calls.append(variable_key)
        if len(calls) > 1:
            raise PointClimatologyUnavailableError("No table for 20240110.zarr.")
        return point_climatology_reader(_climatology(), [TEMPERATURE])(variable_key, observations)

    return point_climatology


def test_a_missing_climatology_leaves_out_the_shares_of_all_starts_with_one_warning_and_keeps_the_rmsd(
    observations, displaced_anomalies, caplog
) -> None:
    challenger = _challenger(displaced_anomalies)
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()

    def by_start(point_climatology):
        return class4_rmsd_and_sums_by_start(
            challenger_dataset=challenger,
            start_reference_datasets=[
                observations.isel(observation=observations[first_day_key].values == first_day)
                for first_day in FIRST_DAYS
            ],
            ocean_mask=_ocean_mask(),
            variables=[Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
            keep_sums=True,
            point_climatology=point_climatology,
        )

    calls: list = []
    with caplog.at_level(logging.WARNING, logger=classIV.__name__):
        without = by_start(_climatology_missing_from_the_second_call(calls))
    with_climatology = by_start(point_climatology_reader(_climatology(), [TEMPERATURE]))

    assert len(FIRST_DAYS) > 2 and len(calls) == 2
    assert without.anomaly_statistics is None and with_climatology.anomaly_statistics is not None
    assert [record.getMessage() for record in caplog.records if record.name == classIV.__name__] == [
        "No table for 20240110.zarr. The captured and drawn shares of the Taylor diagram are left out of this "
        "evaluation, the other scores are computed as usual."
    ]
    pandas.testing.assert_frame_equal(without.table, with_climatology.table)
    pandas.testing.assert_frame_equal(without.sums, with_climatology.sums)


def _use_synthetic_references(monkeypatch, observations: xarray.Dataset) -> None:
    monkeypatch.setattr(core_metrics, "observations", lambda dataset: observations)
    monkeypatch.setattr(
        core_metrics, "observations_by_start", lambda dataset, last_start_date=None: iter([observations])
    )
    monkeypatch.setattr(core_metrics, "_CLASS4_VARIABLES", [Variable.SEA_WATER_POTENTIAL_TEMPERATURE])
    monkeypatch.setattr(core_metrics, "ocean_mask", _ocean_mask)
    monkeypatch.setattr(
        core_metrics,
        "stored_point_climatology_reader",
        lambda days: point_climatology_reader(_climatology(), [TEMPERATURE]),
    )


def test_regional_statistics_count_the_observations_of_the_class4_rmsd(
    monkeypatch, observations, displaced_anomalies
) -> None:
    _use_synthetic_references(monkeypatch, observations)
    box = custom_region(
        "box", "Box", FIRST_LATITUDE + 2.05, FIRST_LATITUDE + 7.95, FIRST_LONGITUDE + 2.05, FIRST_LONGITUDE + 7.95
    )

    table, statistics = core_metrics.class4_rmsd_and_anomaly_statistics_compared_to_observations(
        _challenger(displaced_anomalies), region=box
    )
    first_lead_day = statistics[TEMPERATURE].query("lead_day == 0")

    assert (table["Missing"] > 0).all()
    assert first_lead_day["count"].sum() == (table["Observations"] - table["Missing"]).sum()


def test_the_kept_start_sums_hold_the_same_statistics(monkeypatch, observations, displaced_anomalies) -> None:
    _use_synthetic_references(monkeypatch, observations)
    challenger = _challenger(displaced_anomalies)

    _, start_sums = core_metrics.class4_rmsd_and_sums_compared_to_observations(challenger)
    _, statistics = core_metrics.class4_rmsd_and_anomaly_statistics_compared_to_observations(challenger)

    pandas.testing.assert_frame_equal(start_sums.anomaly_statistics[TEMPERATURE], statistics[TEMPERATURE], rtol=1e-12)


def test_the_class4_metrics_without_the_climatology_give_the_same_rmsd_and_no_shares(
    monkeypatch, observations, displaced_anomalies, caplog
) -> None:
    _use_synthetic_references(monkeypatch, observations)
    challenger = _challenger(displaced_anomalies)
    with_table, with_sums = core_metrics.class4_rmsd_and_sums_compared_to_observations(challenger)
    with_statistics = core_metrics.class4_rmsd_and_anomaly_statistics_compared_to_observations(challenger)[1]
    calls: list = []

    def missing(variable_key: str, observations: pandas.DataFrame) -> numpy.ndarray:
        calls.append(variable_key)
        raise PointClimatologyUnavailableError("No table for 20240103.zarr.")

    monkeypatch.setattr(core_metrics, "stored_point_climatology_reader", lambda days: missing)
    with caplog.at_level(logging.WARNING, logger=classIV.__name__):
        without_table, without_sums = core_metrics.class4_rmsd_and_sums_compared_to_observations(challenger)
        without = core_metrics.class4_rmsd_and_anomaly_statistics_compared_to_observations(challenger)

    assert with_sums.anomaly_statistics is not None and with_statistics is not None
    assert without_sums.anomaly_statistics is None and without[1] is None
    assert len(calls) == 2
    assert len([record for record in caplog.records if record.name == classIV.__name__]) == 2
    pandas.testing.assert_frame_equal(without_table, with_table)
    pandas.testing.assert_frame_equal(without[0], with_table)
    pandas.testing.assert_frame_equal(without_sums.sums, with_sums.sums)
