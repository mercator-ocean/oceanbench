# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy
import xarray

from oceanbench.core.dataset_utils import Dimension

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edito" / "process"))

import mixed_layer_depth_store_build  # noqa: E402


def _dataset(depths: list[float]) -> xarray.Dataset:
    return xarray.Dataset(coords={Dimension.DEPTH.key(): depths})


def test_the_store_holds_the_reference_at_the_challenger_depth_levels(monkeypatch):
    stored_depths = []
    cache = SimpleNamespace(
        reference_mixed_layer_depth=lambda _key, reference, _compute: stored_depths.extend(
            reference[Dimension.DEPTH.key()].values
        ),
        has=lambda _kind, _key: True,
    )
    monkeypatch.setattr(
        mixed_layer_depth_store_build.mixed_layer_depth_cache,
        "evaluation_cache",
        lambda store_write: nullcontext(cache),
    )
    monkeypatch.setattr(mixed_layer_depth_store_build, "subset_dataset_to_region", lambda dataset, _region: dataset)

    mixed_layer_depth_store_build._store_batch(
        lambda _batch: _dataset([0.5, 5.0, 47.0, 92.0]), _dataset([0.5, 47.3]), ("build", 0, "glorys")
    )

    numpy.testing.assert_array_equal(stored_depths, [0.5, 47.0])
