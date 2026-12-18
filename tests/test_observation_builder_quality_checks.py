# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import datetime
import importlib.util
from pathlib import Path

import copernicusmarine
import numpy
import pandas
import xarray

ROOT = Path(__file__).resolve().parent.parent


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_observations", ROOT / "helper_scripts" / "observations2024_v2" / "build_observations.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _builder()

DRIFTER = builder.OBS_TYPE_DRIFTER_SST
PROFILE = builder.OBS_TYPE_ARGO
DAY = datetime.date(2024, 9, 6)
EMPTY_REJECT_LIST = pandas.DataFrame(
    {
        "platform_code": pandas.Series([], dtype=str),
        "obs_type": pandas.Series([], dtype=int),
        "variable": pandas.Series([], dtype=str),
        "first_day": pandas.Series([], dtype=object),
        "last_day": pandas.Series([], dtype=object),
        "reason": pandas.Series([], dtype=str),
    }
)


def _frame(rows: list[dict]) -> pandas.DataFrame:
    """Rows of the deduplicated frame with the given values. Each row gets its own latitude by default."""
    count = len(rows)
    return pandas.DataFrame(
        {
            "obs_type": numpy.array([row["obs_type"] for row in rows], dtype=numpy.int8),
            "platform_code": [row.get("platform", "") for row in rows],
            builder.VAR_TEMP: [row.get("temperature", numpy.nan) for row in rows],
            builder.VAR_SAL: [row.get("salinity", numpy.nan) for row in rows],
            "qc_keep": numpy.array([row.get("qc_keep", 1) for row in rows], dtype=numpy.int8),
            "qc_reason": ["" if row.get("qc_keep", 1) == 1 else "position_qc" for row in rows],
            builder.VAR_ZOS: numpy.full(count, numpy.nan),
            builder.VAR_UO: numpy.full(count, numpy.nan),
            builder.VAR_VO: numpy.full(count, numpy.nan),
            "time_ns": [numpy.datetime64(row.get("time", f"{DAY}T12:00"), "ns") for row in rows],
            builder.VAR_DEPTH: [row.get("depth", 0.5) for row in rows],
            builder.VAR_LAT: [row.get("latitude", 10.0 + 0.01 * index) for index, row in enumerate(rows)],
            builder.VAR_LON: [row.get("longitude", -40.0) for row in rows],
        }
    )


def _climatology(rows: list[dict]):
    """Surface temperature climatology that returns the clim_temperature of each row, matched by latitude."""
    climatology = {
        row.get("latitude", 10.0 + 0.01 * index): row.get("clim_temperature", numpy.nan)
        for index, row in enumerate(rows)
    }

    def surface_temperature_climatology(time_ns, latitude, longitude) -> numpy.ndarray:
        return numpy.array([climatology[value] for value in latitude])

    return surface_temperature_climatology


def _sea_ice(rows: list[dict]):
    """Sea ice lookup that returns the sea_ice of each row, NaN where the row has none (open ocean)."""
    concentration = {
        row.get("latitude", 10.0 + 0.01 * index): row.get("sea_ice", numpy.nan) for index, row in enumerate(rows)
    }
    calls = []

    def sea_ice(date, latitude, longitude):
        calls.append(len(latitude))
        return numpy.array([concentration[value] for value in latitude])

    sea_ice.calls = calls
    return sea_ice


def _check(rows: list[dict], reject_list: pandas.DataFrame = EMPTY_REJECT_LIST, sea_ice=None, date=DAY):
    return builder.apply_quality_checks(
        _frame(rows),
        date,
        builder.POLICY,
        _climatology(rows),
        sea_ice or _sea_ice(rows),
        reject_list,
    )


def test_policy_thresholds_and_reasons():
    assert builder.POLICY["drifter_temperature_climatology_anomaly_max_degc"] == 10.0
    assert builder.POLICY["drifter_temperature_under_sea_ice_max_degc"] == 2.0
    assert builder.POLICY["sea_ice_concentration_min_percent"] == 80.0
    assert len(builder.QUALITY_CHECK_REASONS) == 3
    assert all(len(reason) <= builder.STR_WIDTHS["qc_reason"] for reason in builder.QUALITY_CHECK_REASONS)


def test_single_spike_is_flagged_and_a_front_below_the_threshold_is_kept():
    rows = [
        {"obs_type": DRIFTER, "platform": "spike", "temperature": 11.23, "clim_temperature": 25.65},
        {"obs_type": DRIFTER, "platform": "spike", "temperature": 25.4, "clim_temperature": 25.6},
        {"obs_type": DRIFTER, "platform": "spike", "temperature": 25.9, "clim_temperature": 25.7},
        {"obs_type": DRIFTER, "platform": "front", "temperature": 19.5, "clim_temperature": 10.0},
        {"obs_type": DRIFTER, "platform": "front", "temperature": 11.0, "clim_temperature": 10.1},
    ]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["climatology_anomaly", "", "", "", ""]
    assert checked["qc_keep"].tolist() == [0, 1, 1, 1, 1]
    assert numpy.isnan(checked[builder.VAR_TEMP].iloc[0])
    assert checked[builder.VAR_TEMP].iloc[1:].tolist() == [25.4, 25.9, 19.5, 11.0]
    assert counts["climatology_anomaly"] == 1
    assert counts["drifter_temperatures_checked"] == 5


def test_warm_drifter_under_sea_ice_is_flagged_and_open_water_is_kept():
    rows = [
        {
            "obs_type": DRIFTER,
            "platform": "4701567",
            "temperature": 8.75,
            "clim_temperature": -1.67,
            "latitude": 73.22,
            "sea_ice": 95.0,
        },
        {
            "obs_type": DRIFTER,
            "platform": "4701548",
            "temperature": 4.2,
            "clim_temperature": -1.5,
            "latitude": 84.8,
            "sea_ice": 92.0,
        },
        {
            "obs_type": DRIFTER,
            "platform": "4701548",
            "temperature": -1.2,
            "clim_temperature": -1.5,
            "latitude": 84.81,
            "sea_ice": 92.0,
        },
        {
            "obs_type": DRIFTER,
            "platform": "open",
            "temperature": 4.2,
            "clim_temperature": 2.5,
            "latitude": 79.0,
            "sea_ice": 10.0,
        },
        {
            "obs_type": DRIFTER,
            "platform": "edge",
            "temperature": 3.0,
            "clim_temperature": -0.5,
            "latitude": 79.5,
            "sea_ice": 79.0,
        },
        {
            "obs_type": DRIFTER,
            "platform": "south",
            "temperature": -1.8,
            "clim_temperature": -1.8,
            "latitude": -65.0,
            "sea_ice": 98.0,
        },
    ]
    sea_ice = _sea_ice(rows)
    checked, counts = _check(rows, sea_ice=sea_ice)
    assert checked["qc_reason"].tolist() == ["climatology_anomaly", "warm_under_sea_ice", "", "", "", ""]
    assert checked["qc_keep"].tolist() == [0, 0, 1, 1, 1, 1]
    assert counts["warm_under_sea_ice"] == 1
    assert counts["drifter_temperatures_above_sea_ice_limit"] == 4
    assert counts["drifter_temperatures_above_sea_ice_limit_on_sea_ice_grid"] == 4
    assert counts["sea_ice_unavailable"] == 0
    assert sea_ice.calls == [4]


def test_missing_sea_ice_field_keeps_the_rows_and_is_counted():
    rows = [
        {"obs_type": DRIFTER, "platform": "4701548", "temperature": 4.2, "clim_temperature": -1.5, "latitude": 84.8}
    ]
    checked, counts = _check(rows, sea_ice=lambda date, latitude, longitude: None)
    assert checked["qc_keep"].tolist() == [1]
    assert counts["sea_ice_unavailable"] == 1
    assert counts["warm_under_sea_ice"] == 0


def _sea_ice_dataset(day: str) -> xarray.Dataset:
    latitude = numpy.arange(60.0, 90.1, 0.2)
    longitude = numpy.arange(-180.0, 180.0, 0.2)
    concentration = numpy.where(latitude[:, None] >= 80.0, 95.0, numpy.nan) * numpy.ones(len(longitude))
    return xarray.Dataset(
        {"ice_conc": (("time", "latitude", "longitude"), concentration[None])},
        coords={"time": [numpy.datetime64(f"{day}T12:00", "ns")], "latitude": latitude, "longitude": longitude},
    )


def test_sea_ice_lookup_takes_the_nearest_cell_of_the_day(monkeypatch):
    monkeypatch.setattr(copernicusmarine, "open_dataset", lambda **kwargs: _sea_ice_dataset(f"{DAY}"))
    concentration = builder._sea_ice_concentration(
        DAY, numpy.array([84.8, 70.0, 10.0]), numpy.array([179.95, -20.0, 0.0]), ("north",)
    )
    assert concentration[0] == 95.0
    assert numpy.isnan(concentration[1:]).all()


def test_sea_ice_lookup_combines_the_northern_and_southern_products(monkeypatch):
    southern = _sea_ice_dataset(f"{DAY}").assign_coords(latitude=lambda dataset: -dataset["latitude"])
    datasets = {"north": _sea_ice_dataset(f"{DAY}"), "south": southern}
    monkeypatch.setattr(copernicusmarine, "open_dataset", lambda **kwargs: datasets[kwargs["dataset_id"]])
    concentration = builder._sea_ice_concentration(
        DAY, numpy.array([84.8, -84.8, 10.0]), numpy.array([0.0, 0.0, 0.0]), ("north", "south")
    )
    assert concentration[:2].tolist() == [95.0, 95.0]
    assert numpy.isnan(concentration[2])


def test_sea_ice_lookup_is_skipped_when_the_product_has_no_field_for_the_day(monkeypatch):
    monkeypatch.setattr(copernicusmarine, "open_dataset", lambda **kwargs: _sea_ice_dataset("2024-09-05"))
    assert builder._sea_ice_concentration(DAY, numpy.array([84.8]), numpy.array([0.0]), ("north",)) is None


def test_sea_ice_lookup_is_skipped_for_a_day_after_the_end_of_the_product(monkeypatch):
    def open_dataset(**kwargs):
        raise copernicusmarine.CoordinatesOutOfDatasetBounds("2026-12-16 exceeds the dataset coordinates")

    monkeypatch.setattr(copernicusmarine, "open_dataset", open_dataset)
    rows = [{"obs_type": DRIFTER, "temperature": 4.2, "clim_temperature": -1.5, "latitude": 84.8}]
    checked, counts = _check(rows, sea_ice=builder._sea_ice_concentration, date=datetime.date(2026, 12, 16))
    assert checked["qc_keep"].tolist() == [1]
    assert counts["sea_ice_unavailable"] == 1


def _profile(platform: str, time: str, depths, salinity, clim_salinity, temperature=None, latitude=46.82):
    return [
        {
            "obs_type": PROFILE,
            "platform": platform,
            "time": time,
            "depth": depth,
            "salinity": value,
            "clim_salinity": clim,
            "temperature": 12.0 if temperature is None else temperature,
            "latitude": latitude,
        }
        for depth, value, clim in zip(depths, salinity, clim_salinity)
    ]


def test_profile_temperature_far_from_climatology_is_not_checked():
    rows = _profile("profile", f"{DAY}T12:00", [1.0, 2.0], [35.0, 35.0], [35.0, 35.0], temperature=24.0)
    for row in rows:
        row["clim_temperature"] = 12.0
    checked, counts = _check(rows)
    assert checked[builder.VAR_TEMP].tolist() == [24.0, 24.0]
    assert counts["drifter_temperatures_checked"] == 0


def test_reject_list_blanks_listed_platforms_inside_their_window_only():
    reject_list = pandas.DataFrame(
        {
            "platform_code": ["6202639"],
            "obs_type": [DRIFTER],
            "variable": [builder.VAR_TEMP],
            "first_day": [datetime.date(2024, 1, 1)],
            "last_day": [datetime.date(2024, 4, 30)],
            "reason": ["stuck at 15.52 degC"],
        }
    )
    rows = [
        {"obs_type": DRIFTER, "platform": "6202639", "temperature": 15.52, "clim_temperature": 20.0},
        {"obs_type": DRIFTER, "platform": "other", "temperature": 15.52, "clim_temperature": 20.0},
    ]
    inside, counts = _check(rows, reject_list, date=datetime.date(2024, 3, 1))
    assert inside["qc_reason"].tolist() == ["reject_list", ""]
    assert inside["qc_keep"].tolist() == [0, 1]
    assert counts["reject_list"] == 1
    outside, counts = _check(rows, reject_list, date=datetime.date(2024, 5, 1))
    assert outside["qc_reason"].tolist() == ["", ""]
    assert counts["reject_list"] == 0


def test_reject_list_blanks_the_listed_salinity_and_keeps_the_temperature():
    reject_list = pandas.DataFrame(
        {
            "platform_code": ["6902866"],
            "obs_type": [PROFILE],
            "variable": [builder.VAR_SAL],
            "first_day": [datetime.date(2024, 2, 1)],
            "last_day": [datetime.date(2024, 2, 9)],
            "reason": ["salinity 25.00 at every level"],
        }
    )
    rows = _profile("6902866", "2024-02-03T12:06", [1.5, 2.5], [25.0, 25.0], [35.34, 35.34])
    checked, counts = _check(rows, reject_list, date=datetime.date(2024, 2, 3))
    assert checked[builder.VAR_SAL].isna().all()
    assert checked[builder.VAR_TEMP].tolist() == [12.0, 12.0]
    assert checked["qc_keep"].tolist() == [1, 1]
    assert checked["qc_reason"].tolist() == ["reject_list", "reject_list"]
    assert counts["reject_list"] == 2


def test_an_earlier_reason_is_not_overwritten():
    rows = [{"obs_type": DRIFTER, "temperature": 40.0, "clim_temperature": 20.0}]
    frame = _frame(rows).assign(qc_reason=["temp_qc"])
    checked, counts = builder.apply_quality_checks(
        frame, DAY, builder.POLICY, _climatology(rows), _sea_ice(rows), EMPTY_REJECT_LIST
    )
    assert checked["qc_reason"].tolist() == ["temp_qc"]
    assert checked["qc_keep"].tolist() == [0]
    assert counts["climatology_anomaly"] == 1


def _climatology_dataset() -> xarray.Dataset:
    latitude = numpy.arange(-80.0, 90.1, 1.0)
    longitude = numpy.arange(-180.0, 180.0, 1.0)
    land = numpy.where(latitude[:, None] > 85.0, numpy.nan, 1.0) * numpy.ones(len(longitude))
    months = numpy.arange(1, 13, dtype=float)
    return xarray.Dataset(
        {"thetao": (("time", "depth", "latitude", "longitude"), months[:, None, None, None] * land[None, None])},
        coords={
            "time": numpy.array([f"2004-{month:02d}-01" for month in range(1, 13)], dtype="datetime64[ns]"),
            "depth": [0.494],
            "latitude": latitude,
            "longitude": longitude,
        },
    )


def test_surface_climatology_is_interpolated_between_month_middles(monkeypatch):
    monkeypatch.setattr(copernicusmarine, "open_dataset", lambda **kwargs: _climatology_dataset())
    builder._surface_temperature_climatology.cache_clear()
    climatology = builder._surface_temperature_climatology_at(
        numpy.array(
            ["2024-01-16T12:00", "2024-01-01T00:00", "2024-07-16T12:00", "2024-07-16T12:00"], dtype="datetime64[ns]"
        ),
        numpy.array([10.0, 10.0, -45.0, 88.0]),
        numpy.array([-40.0, 179.9, 0.0, 0.0]),
    )
    builder._surface_temperature_climatology.cache_clear()
    assert climatology[:3].tolist() == [1.0, 6.5, 7.0]
    assert numpy.isnan(climatology[3])


def test_rows_failing_the_source_flags_are_not_checked_again():
    rows = [{"obs_type": DRIFTER, "platform": "a", "temperature": 40.0, "clim_temperature": 20.0, "qc_keep": 0}]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["position_qc"]
    assert counts["drifter_temperatures_checked"] == 0
    assert counts["climatology_anomaly"] == 0


def test_repository_reject_list_is_well_formed():
    reject_list = builder._read_reject_list()
    assert len(reject_list) > 0
    assert reject_list["platform_code"].str.fullmatch(r"\w+").all()
    assert reject_list["variable"].isin([builder.VAR_TEMP, builder.VAR_SAL]).all()
    assert reject_list["obs_type"].isin([PROFILE, DRIFTER]).all()
    assert (reject_list["first_day"] <= reject_list["last_day"]).all()
    assert (reject_list["reason"].str.len() > 20).all()
    assert not reject_list.duplicated(["platform_code", "variable"]).any()
