# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import pytest

from oceanbench.core import challenger_datasets
from oceanbench.core.dataset_utils import FIELD_CHUNKS


@pytest.mark.parametrize(
    "path, chunks",
    [
        (challenger_datasets._langya_dataset_path, FIELD_CHUNKS),
        (challenger_datasets._wenhai_dataset_path, FIELD_CHUNKS),
        (challenger_datasets._xihe_dataset_path, FIELD_CHUNKS),
        (challenger_datasets._glo12_persistence_dataset_path, FIELD_CHUNKS),
        (challenger_datasets._glonet_dataset_path, None),
        (challenger_datasets._hclimrep_dataset_path, None),
        (challenger_datasets._njord_dataset_path, None),
        (challenger_datasets._glonet3_dataset_path, None),
    ],
)
def test_the_twelfth_degree_challengers_open_one_chunk_per_field(path, chunks):
    assert challenger_datasets._field_chunks(path) == chunks


def test_the_remote_open_passes_the_field_chunks(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        challenger_datasets, "open_remote_multizarr", lambda urls, **kwargs: seen.update(kwargs) or _Assignable()
    )
    challenger_datasets._remote_multizarr_forecasts_as_challenger_dataset(
        "langya", challenger_datasets._langya_dataset_path, []
    )
    assert seen["chunks"] == FIELD_CHUNKS


def test_the_remote_open_keeps_the_stored_chunks_of_the_other_challengers(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        challenger_datasets, "open_remote_multizarr", lambda urls, **kwargs: seen.update(kwargs) or _Assignable()
    )
    challenger_datasets._remote_multizarr_forecasts_as_challenger_dataset(
        "glonet", challenger_datasets._glonet_dataset_path, []
    )
    assert seen["chunks"] is None


class _Assignable:
    def assign(self, *_args, **_kwargs):
        return self
