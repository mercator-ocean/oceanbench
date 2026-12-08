# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import importlib.util
import logging
import sys
from pathlib import Path

import pytest
from dask.callbacks import Callback

from oceanbench.core import evaluate, mixed_layer_depth_cache

_PROCESS_DIRECTORY = Path(__file__).resolve().parents[1] / "edito" / "process"
sys.path.insert(0, str(_PROCESS_DIRECTORY))

from step_markers import StepMarkers  # noqa: E402


@pytest.fixture(scope="module")
def shards():
    specification = importlib.util.spec_from_file_location("edito_shards", _PROCESS_DIRECTORY / "shards.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_the_job_script_and_the_helper_offer_the_same_shard_modes(shards) -> None:
    commands = shards._parser()._subparsers._group_actions[0].choices
    assert set(commands) == {"evaluate-shard", "merge"}
    runner = (_PROCESS_DIRECTORY / "job_runner.py").read_text()
    for command in commands:
        assert f'"{command}"' in runner


def test_step_markers_exit_survives_a_lost_dask_callback(tmp_path):
    markers = StepMarkers(tmp_path / "markers.txt")
    with markers:
        # Concurrent computes in threads can swap Callback.active and restore a set without this callback.
        Callback.active = set()
    assert markers.callback._callback not in Callback.active


def test_step_markers_exit_unregisters(tmp_path):
    markers = StepMarkers(tmp_path / "markers.txt")
    with markers:
        assert markers.callback._callback in Callback.active
    assert markers.callback._callback not in Callback.active
    assert markers not in evaluate.STEP_LOGGER.handlers
    assert markers not in mixed_layer_depth_cache.logger.handlers


def test_step_markers_write_the_steps_and_the_mixed_layer_depth_store_use(tmp_path):
    markers_file = tmp_path / "markers.txt"
    with StepMarkers(markers_file):
        evaluate.STEP_LOGGER.info("begin", extra={"step": "rmsd", "event": "begin"})
        mixed_layer_depth_cache._log_store_use(40, 2)
        mixed_layer_depth_cache.logger.info("something else")
        evaluate.STEP_LOGGER.info("end", extra={"step": "rmsd", "event": "end"})
    lines = [line.split(" ", 1)[1] for line in markers_file.read_text().splitlines()]
    assert lines == ["begin rmsd 0 0", "mld store 40 hits 2 misses", "end rmsd 0 0"]
    logging.getLogger(mixed_layer_depth_cache.logger.name).setLevel(logging.NOTSET)
