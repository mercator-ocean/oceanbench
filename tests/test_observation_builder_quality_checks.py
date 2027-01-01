# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import datetime
import importlib.util
from pathlib import Path

import copernicusmarine
import numpy
import pandas
import pytest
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
CURRENT = builder.OBS_TYPE_DRIFTER_CURRENT
DAY = datetime.date(2024, 9, 6)


def _reject_list(**entry) -> pandas.DataFrame:
    whole_day = {"first_time": pandas.Timestamp(f"{DAY}T00:00"), "last_time": pandas.Timestamp(f"{DAY}T23:59")}
    no_limits = dict.fromkeys(["depth_from", "depth_to", "latitude", "longitude"], numpy.nan)
    return pandas.DataFrame([whole_day | no_limits | entry])


def _argo_flags(**level) -> pandas.DataFrame:
    default_level = {
        "platform": "6902866",
        "time": pandas.Timestamp(f"{DAY}T12:00"),
        "depth_cm": 50,
        "temperature_raw_milli": 12000,
        "salinity_raw_milli": 35000,
        "temperature_flag": 1,
        "salinity_flag": 1,
        "salinity_corrected_minus_raw_1e4": 0,
    }
    return pandas.DataFrame([default_level | level])


EMPTY_REJECT_LIST = _reject_list(platform_code="", obs_type=0, variable="").iloc[:0]
EMPTY_ARGO_FLAGS = _argo_flags().iloc[:0]


def _frame(rows: list[dict]) -> pandas.DataFrame:
    """Rows of the deduplicated frame with the given values. Each row gets its own latitude by default."""
    count = len(rows)
    return pandas.DataFrame(
        {
            "obs_type": numpy.array([row["obs_type"] for row in rows], dtype=numpy.int8),
            "platform_code": [row.get("platform", "") for row in rows],
            "platform_source": [row.get("source", "") for row in rows],
            builder.VAR_TEMP: [row.get("temperature", numpy.nan) for row in rows],
            "temp_raw": [row.get("temperature", numpy.nan) for row in rows],
            builder.VAR_SAL: [row.get("salinity", numpy.nan) for row in rows],
            "qc_keep": numpy.array([row.get("qc_keep", 1) for row in rows], dtype=numpy.int8),
            "qc_reason": ["" if row.get("qc_keep", 1) == 1 else "position_qc" for row in rows],
            builder.VAR_ZOS: numpy.full(count, numpy.nan),
            builder.VAR_UO: [row.get("eastward", numpy.nan) for row in rows],
            builder.VAR_VO: [row.get("northward", numpy.nan) for row in rows],
            "time_ns": numpy.array([f"{DAY}T{row.get('time', '12:00')}" for row in rows], dtype="datetime64[ns]"),
            builder.VAR_DEPTH: [row.get("depth", 0.5) for row in rows],
            builder.VAR_LAT: [row.get("latitude", 10.0 + 0.01 * index) for index, row in enumerate(rows)],
            builder.VAR_LON: numpy.full(count, -40.0),
            "repeated_sampling": [row.get("repeated", False) for row in rows],
        }
    )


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


def _woa23(rows: list[dict]):
    """WOA23 lookup that returns the woa23_mean of each row, NaN where the row has none, and a deviation of 1."""
    mean = {
        row.get("latitude", 10.0 + 0.01 * index): row.get("woa23_mean", numpy.nan) for index, row in enumerate(rows)
    }

    def woa23(time_ns, latitude, longitude):
        return numpy.array([mean[value] for value in latitude]), numpy.full(len(latitude), 1.0)

    return woa23


def _check(
    rows: list[dict],
    reject_list: pandas.DataFrame = EMPTY_REJECT_LIST,
    sea_ice=None,
    woa23=None,
    argo_flags: pandas.DataFrame = EMPTY_ARGO_FLAGS,
):
    return builder.apply_quality_checks(
        _frame(rows), DAY, builder.POLICY, woa23 or _woa23(rows), sea_ice or _sea_ice(rows), reject_list, argo_flags
    )


def test_policy_thresholds_and_reasons():
    assert builder.POLICY["sea_ice_concentration_min_percent"] == 50.0
    assert builder.POLICY["drifter_temperature_woa23_max_standard_deviations"] == 5.0
    assert all(len(reason) <= builder.STR_WIDTHS["qc_reason"] for reason in builder.QUALITY_CHECK_REASONS)


def test_every_drifter_temperature_under_sea_ice_is_flagged_and_open_water_is_kept():
    rows = [
        {"obs_type": DRIFTER, "temperature": 4.2, "latitude": 84.8, "sea_ice": 92.0},
        {"obs_type": DRIFTER, "temperature": -1.2, "latitude": 84.81, "sea_ice": 50.0},
        {"obs_type": DRIFTER, "temperature": -1.2, "latitude": 79.0, "sea_ice": 49.0},
        {"obs_type": DRIFTER, "temperature": -1.8, "latitude": -65.0, "sea_ice": 98.0},
        {"obs_type": DRIFTER, "temperature": 20.0},
        {"obs_type": PROFILE, "temperature": -1.8, "latitude": -65.1, "sea_ice": 98.0},
    ]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["under_sea_ice", "under_sea_ice", "", "under_sea_ice", "", ""]
    assert checked["qc_keep"].tolist() == [0, 0, 1, 0, 1, 1]
    assert counts["under_sea_ice"] == 3
    assert counts["drifter_temperatures_on_sea_ice_grid"] == 4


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


def test_a_day_without_sea_ice_field_is_not_built(monkeypatch):
    monkeypatch.setattr(copernicusmarine, "open_dataset", lambda **kwargs: _sea_ice_dataset("2024-09-05"))
    with pytest.raises(builder.GateFailure, match="2024-09-06: no north field"):
        builder._sea_ice_concentration(DAY, numpy.array([84.8]), numpy.array([0.0]), ("north",))


def test_reject_list_blanks_listed_platforms_to_the_last_minute_of_their_window():
    reject_list = _reject_list(
        platform_code="6202639",
        obs_type=DRIFTER,
        variable=builder.VAR_TEMP,
        first_time=pandas.Timestamp(f"{DAY}T09:00"),
        last_time=pandas.Timestamp(f"{DAY}T10:59"),
    )
    rows = [
        {"obs_type": DRIFTER, "platform": "6202639", "temperature": 15.52, "time": "08:59:59"},
        {"obs_type": DRIFTER, "platform": "6202639", "temperature": 15.52, "time": "09:00:00"},
        {"obs_type": DRIFTER, "platform": "6202639", "temperature": 15.52, "time": "10:59:59"},
        {"obs_type": DRIFTER, "platform": "6202639", "temperature": 15.52, "time": "11:00:00"},
        {"obs_type": DRIFTER, "platform": "other", "temperature": 15.52, "time": "10:00:00"},
    ]
    checked, counts = _check(rows, reject_list)
    assert checked["qc_reason"].tolist() == ["", "reject_list", "reject_list", "", ""]
    assert checked["qc_keep"].tolist() == [1, 0, 0, 1, 1]
    assert counts["reject_list"] == 2


def test_reject_list_blanks_the_listed_salinity_at_the_listed_depths_and_keeps_the_temperature():
    reject_list = _reject_list(
        platform_code="6902866", obs_type=PROFILE, variable=builder.VAR_SAL, depth_from=-0.5, depth_to=1.0
    )
    surface = {"obs_type": PROFILE, "platform": "6902866", "salinity": 25.0, "temperature": 12.0}
    checked, counts = _check([surface, surface | {"depth": 1.1}], reject_list)
    assert checked[builder.VAR_SAL].isna().tolist() == [True, False]
    assert checked[builder.VAR_TEMP].tolist() == [12.0, 12.0]
    assert checked["qc_keep"].tolist() == [1, 1]
    assert checked["qc_reason"].tolist() == ["reject_list", ""]
    assert counts["reject_list"] == 1


def test_reject_list_blanks_a_drifter_at_the_listed_place_only():
    reject_list = _reject_list(
        platform_code="7801582", obs_type=DRIFTER, variable=builder.VAR_TEMP, latitude=-31.923, longitude=-40.0
    )
    drifter = {"obs_type": DRIFTER, "platform": "7801582", "temperature": 20.0}
    checked, _ = _check([drifter | {"latitude": -31.92}, drifter | {"latitude": -31.90}], reject_list)
    assert checked["qc_reason"].tolist() == ["reject_list", ""]


def _current_reject_list(platform: str) -> pandas.DataFrame:
    return _reject_list(platform_code=platform, obs_type=CURRENT, variable=builder.VAR_UO)


CURRENT_ROWS = [
    {"obs_type": CURRENT, "platform": "1801685", "eastward": 3.6, "northward": 0.1},
    {"obs_type": CURRENT, "platform": "other", "eastward": 0.2, "northward": 0.1},
    {"obs_type": CURRENT, "platform": "other", "eastward": 0.2, "northward": 0.1, "qc_keep": 0},
    {"obs_type": DRIFTER, "platform": "1801685", "temperature": 12.0},
]


def test_reject_list_blanks_both_components_of_a_listed_current_only():
    checked, counts = _check(CURRENT_ROWS, _current_reject_list("1801685"))
    assert checked["qc_reason"].tolist() == ["reject_list", "", "position_qc", ""]
    assert checked["qc_keep"].tolist() == [0, 1, 0, 1]
    assert checked[builder.VAR_UO].isna().tolist() == [True, False, False, True]
    assert checked[builder.VAR_VO].isna().tolist() == [True, False, False, True]
    assert checked[builder.VAR_TEMP].tolist()[3] == 12.0
    assert counts["reject_list"] == 1


def test_reject_list_can_name_every_platform_of_a_day():
    checked, counts = _check(CURRENT_ROWS, _current_reject_list(builder.EVERY_PLATFORM))
    assert checked["qc_reason"].tolist() == ["reject_list", "reject_list", "position_qc", ""]
    assert checked["qc_keep"].tolist() == [0, 0, 0, 1]
    assert checked[builder.VAR_TEMP].tolist()[3] == 12.0
    assert counts["reject_list"] == 2


FLOAT_ROW = {"obs_type": PROFILE, "platform": "6902866", "temperature": 12.0, "salinity": 35.0}


@pytest.mark.parametrize("bad_flag", [0, 3, 4, 5, 8])
def test_values_with_a_bad_argo_flag_are_blanked(bad_flag):
    checked, counts = _check([FLOAT_ROW], argo_flags=_argo_flags(salinity_flag=bad_flag))
    assert checked[builder.VAR_TEMP].tolist() == [12.0]
    assert checked[builder.VAR_SAL].isna().all()
    assert checked["qc_reason"].tolist() == ["argo_flags"]
    assert checked["qc_keep"].tolist() == [1]
    assert counts["argo_flags"] == 1


def test_the_argo_correction_is_added_to_the_scored_salinity():
    correction = {"salinity_flag": 2, "salinity_corrected_minus_raw_1e4": -125}
    checked, counts = _check([FLOAT_ROW], argo_flags=_argo_flags(**correction))
    numpy.testing.assert_allclose(checked[builder.VAR_SAL], 34.9875)
    assert checked["qc_reason"].tolist() == [""]
    assert counts["argo_salinities_corrected"] == 1


@pytest.mark.parametrize(
    "level", [{"salinity_flag": -1, "salinity_corrected_minus_raw_1e4": 100}, {"depth_cm": 60, "salinity_flag": 4}]
)
def test_a_level_without_argo_flag_stays_as_delivered(level):
    checked, counts = _check([FLOAT_ROW], argo_flags=_argo_flags(**level))
    assert checked[builder.VAR_SAL].tolist() == [35.0]
    assert checked["qc_reason"].tolist() == [""]
    assert counts["argo_flags"] == counts["argo_salinities_corrected"] == 0


def test_argo_flags_are_found_for_a_level_without_salinity():
    level = _argo_flags(salinity_raw_milli=numpy.nan, salinity_flag=-1, temperature_flag=4)
    checked, _ = _check([FLOAT_ROW | {"salinity": numpy.nan}], argo_flags=level)
    assert checked["qc_reason"].tolist() == ["argo_flags"]
    assert checked["qc_keep"].tolist() == [0]


def _lost_drogue_reasons(wind_slippage: list[float], hours: list[int]) -> list[str]:
    count = len(hours)
    lost_drogues = pandas.DataFrame(
        {
            "platform_code": ["1301744"],
            "drogue_lost": [pandas.Timestamp(f"{DAY}T10:00")],
            "last_time": [pandas.Timestamp(f"{DAY}T20:00")],
        }
    )
    frame = pandas.DataFrame(builder._base_frame(count, CURRENT)).assign(
        platform_code="1301744",
        time_ns=numpy.datetime64(f"{DAY}", "ns") + numpy.array(hours, dtype="timedelta64[h]"),
        uo_ws=wind_slippage,
        vo_ws=wind_slippage,
        **{name: numpy.int8(1) for name in ("position_qc", "time_qc", "uo_qc", "vo_qc")},
        **{builder.VAR_UO: 0.2, builder.VAR_VO: 0.1},
    )
    return builder.apply_policy(frame, DAY, builder.POLICY, lost_drogues)["qc_reason"].tolist()


def test_currents_of_a_lost_drogue_without_wind_slippage_are_flagged():
    reasons = _lost_drogue_reasons([numpy.nan, numpy.nan, numpy.nan, numpy.nan, 0.1, 0.0], [9, 10, 20, 21, 12, 13])
    lost = "lost_drogue_without_wind_slippage"
    assert reasons == ["", lost, lost, "", "", ""]


def test_a_zero_wind_slippage_counts_as_missing_on_a_day_without_estimates():
    assert _lost_drogue_reasons([0.0, 0.0], [9, 12]) == ["", "lost_drogue_without_wind_slippage"]


def test_rows_failing_the_source_flags_are_not_checked_again():
    rows = [{"obs_type": DRIFTER, "temperature": 40.0, "woa23_mean": 20.0, "qc_keep": 0}]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["position_qc"]
    assert counts["woa23_temperatures_checked"] == 0
    assert counts["woa23_anomaly"] == 0


def test_drifter_temperatures_far_from_woa23_are_flagged():
    rows = [
        {"obs_type": DRIFTER, "temperature": 15.1, "woa23_mean": 10.0},
        {"obs_type": DRIFTER, "temperature": 4.9, "woa23_mean": 10.0},
        {"obs_type": DRIFTER, "temperature": 14.9, "woa23_mean": 10.0},
        {"obs_type": DRIFTER, "temperature": 30.0},
    ]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["woa23_anomaly", "woa23_anomaly", "", ""]
    assert checked["qc_keep"].tolist() == [0, 0, 1, 1]
    assert checked[builder.VAR_TEMP].isna().tolist() == [True, True, False, False]
    assert counts["woa23_temperatures_checked"] == 4
    assert counts["woa23_temperatures_without_climatology"] == 1
    assert counts["woa23_anomaly"] == 2


def test_woa23_check_uses_the_minimum_deviation():
    rows = [
        {"obs_type": DRIFTER, "temperature": 11.6},
        {"obs_type": DRIFTER, "temperature": 11.4},
    ]
    checked, _ = _check(rows, woa23=lambda time_ns, latitude, longitude: (numpy.full(2, 10.0), numpy.full(2, 0.1)))
    assert checked["qc_reason"].tolist() == ["woa23_anomaly", ""]


def test_woa23_check_skips_profiles_ice_buoys_and_the_arctic():
    rows = [
        {"obs_type": PROFILE, "temperature": 25.0, "salinity": 35.0, "woa23_mean": 10.0},
        {"obs_type": DRIFTER, "source": "drifting ice buoy", "temperature": 1.0, "woa23_mean": -6.0},
        {"obs_type": DRIFTER, "source": "drifting surface float", "temperature": 1.0, "woa23_mean": -6.0},
        {"obs_type": DRIFTER, "temperature": 1.9, "woa23_mean": -6.0, "latitude": 66.1},
    ]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["", "", "woa23_anomaly", ""]
    assert counts["woa23_temperatures_checked"] == 1


def test_a_value_caught_by_an_earlier_check_is_not_counted_twice():
    rows = [{"obs_type": DRIFTER, "temperature": 8.75, "woa23_mean": -1.7, "latitude": -65.0, "sea_ice": 95.0}]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["under_sea_ice"]
    assert counts["under_sea_ice"] == 1
    assert counts["woa23_anomaly"] == 0


PRIMARY = "Primary sampling: averaged [10 sec sampling, 1 dbar average from 100 dbar to 2.0 dbar]"
NEAR_SURFACE = "Near-surface sampling: averaged, unpumped [10 sec sampling, 1 dbar average from 2.0 dbar to surface]"
SECONDARY = "Secondary sampling: discrete [data sampled at 0.5Hz from the same SBE41CP]"

FLOAT_1902575_PRIMARY = {
    "platform": "1902575",
    "time": "2024-01-01T11:24:30",
    "sampling_scheme": PRIMARY,
    "depth": [3.018, 4.226, 5.031],
    "temperature": [9.920, 9.914, 9.908],
    "salinity": [17.964, 17.964, 17.976],
}
FLOAT_1902575_NEAR_SURFACE = FLOAT_1902575_PRIMARY | {
    "sampling_scheme": NEAR_SURFACE,
    "depth": [0.403, 0.906, 2.013],
    "temperature": [9.934, 9.930, 9.923],
    "salinity": [17.960, 17.960, 17.961],
}
FLOAT_7900685_PRIMARY = {
    "platform": "7900685",
    "time": "2024-01-30T17:42:09",
    "sampling_scheme": PRIMARY,
    "depth": [18.073, 19.816, 21.798],
    "temperature": [-0.945, -0.945, -0.946],
    "salinity": [33.530, 33.530, 33.531],
}
FLOAT_7900685_SECONDARY = FLOAT_7900685_PRIMARY | {
    "sampling_scheme": SECONDARY,
    "depth": [17.557, 17.677, 17.874],
    "temperature": [-0.946, -0.944, -0.944],
    "salinity": [33.531, 33.530, 33.530],
}
FLOAT_7900685_TWO_MINUTES_LATER = FLOAT_7900685_PRIMARY | {
    "time": "2024-01-30T17:44:26",
    "depth": [18.068, 19.811, 21.792],
    "salinity": [numpy.nan, numpy.nan, numpy.nan],
}


def _repeated_profiles(tmp_path: Path, profiles: list[dict], with_sampling_scheme: bool = True) -> list[bool]:
    """Write the profiles in the layout of the source files and return which ones the builder marks as repeated."""
    count = len(profiles)
    levels = ("N_PROF", "N_LEVELS")
    good_levels = numpy.full((count, 3), b"1")
    variables = {
        "PLATFORM_CODE": ("N_PROF", [profile["platform"] for profile in profiles]),
        "JULD": ("N_PROF", numpy.array([profile["time"] for profile in profiles], dtype="datetime64[ns]")),
        "LATITUDE": ("N_PROF", 40.0 + numpy.arange(count)),
        "LONGITUDE": ("N_PROF", numpy.zeros(count)),
        "DEPH": (levels, [profile["depth"] for profile in profiles]),
        "TEMP": (levels, [profile["temperature"] for profile in profiles]),
        "PSAL": (levels, [profile["salinity"] for profile in profiles]),
        "TEMP_QC": (levels, good_levels),
        "PSAL_QC": (levels, good_levels),
    }
    sampling_scheme = {builder.SAMPLING_SCHEME: ("N_PROF", [profile["sampling_scheme"] for profile in profiles])}
    path = tmp_path / "profiles.nc"
    xarray.Dataset(variables | (sampling_scheme if with_sampling_scheme else {})).to_netcdf(path)
    frame = builder.extract_profiles(path)
    repeated = frame.groupby(builder.VAR_LAT)["repeated_sampling"].agg(["min", "max"])
    assert (repeated["min"] == repeated["max"]).all()
    return [bool(repeated["max"].get(40.0 + index, False)) for index in range(count)]


def test_only_the_primary_sampling_of_a_dive_is_kept_whatever_the_order(tmp_path):
    profiles = [FLOAT_1902575_NEAR_SURFACE, FLOAT_1902575_PRIMARY, FLOAT_7900685_PRIMARY, FLOAT_7900685_SECONDARY]
    assert _repeated_profiles(tmp_path, profiles) == [True, False, False, True]


def test_two_dives_close_in_time_are_both_kept(tmp_path):
    profiles = [FLOAT_7900685_TWO_MINUTES_LATER, FLOAT_7900685_PRIMARY, FLOAT_7900685_SECONDARY]
    assert _repeated_profiles(tmp_path, profiles) == [False, False, True]


def test_nothing_is_repeated_in_a_file_that_does_not_name_the_samplings(tmp_path):
    profiles = [
        FLOAT_1902575_PRIMARY,
        FLOAT_1902575_PRIMARY | {"time": "2024-02-01T02:44:30"},
        FLOAT_1902575_NEAR_SURFACE,
    ]
    assert _repeated_profiles(tmp_path, profiles, with_sampling_scheme=False) == [False, False, False]


def test_the_first_measured_sampling_is_kept_when_the_primary_is_empty_or_missing(tmp_path):
    empty = {name: [numpy.nan] * 3 for name in ("depth", "temperature", "salinity")}
    empty_primary = [FLOAT_1902575_PRIMARY | empty, FLOAT_1902575_NEAR_SURFACE]
    missing_primary = [FLOAT_7900685_SECONDARY, FLOAT_7900685_SECONDARY | {"sampling_scheme": ""}]
    assert _repeated_profiles(tmp_path, empty_primary + missing_primary) == [False, False, False, True]


def test_a_primary_sampling_stored_twice_is_kept_once(tmp_path):
    assert _repeated_profiles(tmp_path, [FLOAT_1902575_PRIMARY, FLOAT_1902575_PRIMARY]) == [False, True]


def test_repeated_samplings_are_blanked_with_their_reason():
    rows = [
        {"obs_type": PROFILE, "temperature": 9.920, "salinity": 17.964},
        {"obs_type": PROFILE, "temperature": 9.934, "salinity": 17.960, "repeated": True},
        {"obs_type": PROFILE, "temperature": 9.930, "repeated": True},
        {"obs_type": PROFILE, "repeated": True, "qc_keep": 0},
    ]
    checked, counts = _check(rows)
    assert checked["qc_reason"].tolist() == ["", "repeated_sampling", "repeated_sampling", "position_qc"]
    assert checked["qc_keep"].tolist() == [1, 0, 0, 0]
    assert checked[builder.VAR_TEMP].isna().tolist() == [False, True, True, True]
    assert checked[builder.VAR_SAL].isna().tolist() == [False, True, True, True]
    assert counts["repeated_sampling"] == 3


def _write_woa23_file(directory: Path, field_name: str, month: int, fields: dict[str, float]) -> None:
    path = directory / builder.WOA23_FILES[field_name].format(month=month)
    path.parent.mkdir(parents=True, exist_ok=True)
    latitude = numpy.arange(-87.5, 90.0, 5.0)
    longitude = numpy.arange(-177.5, 180.0, 5.0)
    shape = (1, 2, len(latitude), len(longitude))
    xarray.Dataset(
        {
            name: (("time", "depth", "lat", "lon"), numpy.full(shape, value, dtype=float))
            for name, value in fields.items()
        },
        coords={"time": [0.0], "depth": [0.0, 5.0], "lat": latitude, "lon": longitude},
    ).to_netcdf(path)


def test_woa23_lookup_interpolates_in_time_and_falls_back_to_the_other_deviation(tmp_path):
    for month, observations_count in ((6, 2), (7, 2), (8, 1)):
        _write_woa23_file(tmp_path, "t_an", month, {"t_an": month})
        _write_woa23_file(tmp_path, "t_sd", month, {"t_sd": 0.4, "t_dd": observations_count})
        _write_woa23_file(tmp_path, "t_sdo", month, {"t_sdo": 0.9})
    times = numpy.array(["2024-07-01T00:00", "2024-06-16T00:00", "2024-08-10T00:00"], dtype="datetime64[ns]")
    mean, deviation = builder._woa23_surface_temperature(
        tmp_path, times, numpy.full(3, 10.0), numpy.array([179.9, 0.0, 0.0])
    )
    assert 6.0 < mean[0] < 7.0
    assert mean[1] == 6.0
    assert 7.0 < mean[2] < 8.0
    numpy.testing.assert_allclose(deviation, [0.4, 0.4, 0.9])


def test_year_names_the_target_and_the_basis_version():
    default_arguments = builder.parse_arguments(["--argo-flags-dir", "flags"])
    assert default_arguments.target == "s3://oceanbench-bucket/dev/observations2024-v5"
    assert default_arguments.obs_basis_version == "2024-v5.0.0"
    arguments = builder.parse_arguments(["--argo-flags-dir", "flags", "--year", "2025", "--target", "store"])
    assert arguments.target == "store"
    assert arguments.obs_basis_version == "2025-v5.0.0"


def test_repository_reject_list_is_well_formed():
    reject_list = builder._read_reject_list()
    assert len(reject_list) > 0
    assert reject_list["platform_code"].str.fullmatch(r"\w+|\*").all()
    assert reject_list["variable"].isin([builder.VAR_TEMP, builder.VAR_SAL, builder.VAR_UO]).all()
    assert reject_list["obs_type"].isin([PROFILE, DRIFTER, CURRENT]).all()
    assert ((reject_list["obs_type"] == CURRENT) == (reject_list["variable"] == builder.VAR_UO)).all()
    assert (reject_list["first_time"] <= reject_list["last_time"]).all()
    assert (reject_list["reason"].str.len() > 20).all()
    by_start = reject_list.sort_values(["platform_code", "variable", "first_time"])
    previous_last_time = by_start.groupby(["platform_code", "variable"])["last_time"].shift()
    has_previous = previous_last_time.notna()
    assert (by_start["first_time"][has_previous] > previous_last_time[has_previous]).all()


def test_repository_lost_drogues_are_well_formed():
    lost_drogues = builder._read_lost_drogues()
    assert len(lost_drogues) > 0
    assert lost_drogues["platform_code"].is_unique
    assert (lost_drogues["drogue_lost"] <= lost_drogues["last_time"]).all()
