# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import pytest

from oceanbench.core.challenger_datasets import _resolved_first_day_datetimes
from oceanbench.core.evaluate import _derive_output_notebook_file_name
from oceanbench.core.evaluation_year import (
    evaluation_year_first_day_datetimes,
    validate_evaluation_year,
)
from oceanbench.core.challenger_datasets import _langya_dataset_path
from oceanbench.core.references.glo12 import _glo12_1_4_path
from oceanbench.core.references.glorys import _glorys_1_4_path, _glorys_1_degree_path
from oceanbench.core.references.observations import observation_path
from oceanbench.core.start_date_selection import StartDateSelection, selecting_start_dates
from oceanbench.core.runtime_configuration import RuntimeConfiguration
import oceanbench.core.runtime_configuration as runtime_configuration


def test_evaluation_year_first_day_datetimes_use_wednesdays_in_supported_year() -> None:
    first_day_datetimes_2024 = evaluation_year_first_day_datetimes(2024)
    first_day_datetimes_2025 = evaluation_year_first_day_datetimes(2025)

    assert first_day_datetimes_2024[0].strftime("%Y-%m-%d") == "2024-01-03"
    assert first_day_datetimes_2024[-1].strftime("%Y-%m-%d") == "2024-12-25"
    assert len(first_day_datetimes_2024) == 52
    assert first_day_datetimes_2025[0].strftime("%Y-%m-%d") == "2025-01-01"
    assert first_day_datetimes_2025[-1].strftime("%Y-%m-%d") == "2025-12-31"
    assert len(first_day_datetimes_2025) == 53


def test_challenger_year_follows_runtime_and_preserves_shard_selection(monkeypatch) -> None:
    monkeypatch.setenv("OCEANBENCH_EVALUATION_YEAR", "2025")
    selected_dates = evaluation_year_first_day_datetimes(2025)[10:24]

    with selecting_start_dates(StartDateSelection(dates=tuple(value.date() for value in selected_dates))):
        resolved_dates = _resolved_first_day_datetimes(None)

    assert resolved_dates == selected_dates


def test_challenger_year_uses_current_runtime_configuration(monkeypatch) -> None:
    monkeypatch.delenv("OCEANBENCH_EVALUATION_YEAR", raising=False)
    monkeypatch.setattr(runtime_configuration, "_runtime_configuration", RuntimeConfiguration(evaluation_year=2025))

    resolved_dates = _resolved_first_day_datetimes(None)

    assert resolved_dates[0].strftime("%Y-%m-%d") == "2025-01-01"


def test_validate_evaluation_year_rejects_unsupported_year() -> None:
    with pytest.raises(ValueError, match="evaluation_year"):
        validate_evaluation_year(2023)


def test_evaluation_report_output_names_include_the_evaluation_year() -> None:
    assert _derive_output_notebook_file_name("glonet.py", "global", 2024) == ("glonet.2024.global.report.ipynb")
    assert _derive_output_notebook_file_name("glonet.py", "ibi", 2025) == ("glonet.2025.ibi.report.ipynb")


def test_ml_forecast_output_paths_use_year_appropriate_langya_stores() -> None:
    first_day_datetimes_2024 = evaluation_year_first_day_datetimes(2024)
    first_day_datetimes_2025 = evaluation_year_first_day_datetimes(2025)

    assert _langya_dataset_path(first_day_datetimes_2024[-1]) == (
        "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/ml-forecast-outputs/langya/v2/20241225.zarr"
    )
    assert _langya_dataset_path(first_day_datetimes_2025[-1]) == (
        "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/ml-forecast-outputs/langya/20251231.zarr"
    )


def test_observation_path_uses_evaluation_year_bucket() -> None:
    assert observation_path("2025-01-04", 2025) == "s3://oceanbench-bucket/public/observations2025/20250104.zarr"
    assert observation_path("2024-01-04", 2024).endswith("/observations2024-v4/20240104.zarr")


def test_reference_paths_use_cloudferro_for_supported_evaluations() -> None:
    assert _glo12_1_4_path("2025-12-31") == ("s3://oceanbench-bucket/public/references/glo14_2025_v2/20251231.zarr")
    assert _glorys_1_4_path("2025-12-31") == ("s3://oceanbench-bucket/public/references/glorys14_2025_v2/20251231.zarr")
    assert _glorys_1_degree_path("2024-01-03") == (
        "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/glorys_1degree_2024_V2/20240103.zarr"
    )
