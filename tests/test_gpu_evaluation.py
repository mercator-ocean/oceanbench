# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from contextlib import nullcontext

import pandas
import pytest

import oceanbench.core.metrics as core_metrics
from oceanbench.core import gpu_evaluation
from oceanbench.core.evaluate import evaluate_metrics
from oceanbench.core.gpu_reading import reading_on_gpu
from oceanbench.core.regions import resolve_region
from oceanbench.core.scores import METRIC_FUNCTION_NAMES
from tests import synthetic_class4, synthetic_sharding


@pytest.fixture
def synthetic_references(monkeypatch):
    monkeypatch.setattr(core_metrics, "glorys_reanalysis_dataset", synthetic_sharding.reference_dataset)
    monkeypatch.setattr(core_metrics, "glo12_analysis_dataset", synthetic_sharding.reference_dataset)
    monkeypatch.setattr(core_metrics, "observations_by_start", synthetic_sharding.observations_by_start)
    monkeypatch.setattr(core_metrics, "_CLASS4_VARIABLES", synthetic_class4.VARIABLES)
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_sharding.ocean_mask)


@pytest.mark.parametrize("is_on_gpu", [False, True])
def test_the_gpu_evaluation_gives_the_scores_of_the_usual_evaluation(
    is_on_gpu: bool, synthetic_references, monkeypatch
) -> None:
    if is_on_gpu and not pytest.importorskip("cupy").is_available():
        pytest.skip("no GPU")
    if not is_on_gpu:
        monkeypatch.setattr(gpu_evaluation, "on_gpu", lambda data: data)
    region = resolve_region("global")
    challenger = synthetic_sharding.challenger_dataset()

    expected_tables = evaluate_metrics(challenger, region, {}).tables
    with reading_on_gpu() if is_on_gpu else nullcontext():
        tables = gpu_evaluation.metric_tables_on_gpu(challenger, region)

    assert list(tables) == METRIC_FUNCTION_NAMES
    for name, expected_table in expected_tables.items():
        pandas.testing.assert_frame_equal(tables[name], expected_table, rtol=1e-6, atol=1e-6)
