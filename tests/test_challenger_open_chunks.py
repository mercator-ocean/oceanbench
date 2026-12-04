# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import re
from pathlib import Path

import numpy
import xarray

from oceanbench.core.dataset_utils import chunked_by_field, field_chunks

ROOT = Path(__file__).resolve().parent.parent
OPENING_MODULES = [
    "oceanbench/core/challenger_datasets.py",
    "oceanbench/core/input_datasets.py",
    "oceanbench/core/weekly_stage.py",
    "oceanbench/core/references/glorys.py",
    "oceanbench/core/references/glo12.py",
]


def _stored(tmp_path, chunks) -> xarray.Dataset:
    dataset = xarray.Dataset(
        {
            "thetao": (
                ("time", "depth", "latitude", "longitude"),
                numpy.random.rand(4, 6, 8, 10),
            )
        },
        coords={
            "time": range(4),
            "depth": range(6),
            "latitude": range(8),
            "longitude": range(10),
        },
    )
    path = tmp_path / "week.zarr"
    dataset.to_zarr(path, mode="w", encoding={"thetao": {"chunks": chunks}})
    return xarray.open_dataset(path, engine="zarr", chunks=None)


def test_a_field_is_one_chunk_per_time_and_depth(tmp_path):
    opened = chunked_by_field(_stored(tmp_path, (1, 1, 4, 5)))
    assert opened.thetao.chunks == ((1,) * 4, (1,) * 6, (8,), (10,))


def test_stored_chunks_over_several_steps_are_kept_whole(tmp_path):
    opened = _stored(tmp_path, (2, 3, 4, 5))
    assert field_chunks(opened.thetao) == {
        "time": 2,
        "depth": 3,
        "latitude": -1,
        "longitude": -1,
    }
    assert chunked_by_field(opened).thetao.chunks == ((2, 2), (3, 3), (8,), (10,))


def test_values_are_unchanged(tmp_path):
    opened = _stored(tmp_path, (2, 1, 4, 5))
    numpy.testing.assert_array_equal(
        chunked_by_field(opened).thetao.values, opened.thetao.values
    )


def test_no_challenger_or_reference_opening_sets_its_own_chunks():
    for module in OPENING_MODULES:
        text = (ROOT / module).read_text()
        assert not re.search(r"chunks=(?!None\b)", text), module
        assert "FIELD_CHUNKS" not in text, module


def test_a_chunk_above_the_bound_is_split_along_latitude_in_stored_tiles(
    tmp_path, monkeypatch
):
    import oceanbench.core.dataset_utils as dataset_utils

    opened = _stored(tmp_path, (1, 6, 2, 10))
    monkeypatch.setattr(dataset_utils, "MAXIMUM_CHUNK_BYTES", 6 * 4 * 10 * 8)
    assert field_chunks(opened.thetao) == {
        "time": 1,
        "depth": 6,
        "latitude": 4,
        "longitude": -1,
    }
    monkeypatch.setattr(dataset_utils, "MAXIMUM_CHUNK_BYTES", 1)
    assert field_chunks(opened.thetao)["latitude"] == 2


def test_point_observations_only_use_automatic_chunks():
    text = (ROOT / "oceanbench/core/references/observations.py").read_text()
    assert not re.search(r"chunks=(?!None\b|\"auto\")", text)
