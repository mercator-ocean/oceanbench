# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Run by hand: computes and uploads the reference mixed layer depths of every valid date of the challenger start dates,
for the GLORYS reanalysis and the GLO12 analysis, in batches of start dates, to the store of
``OCEANBENCH_MIXED_LAYER_DEPTH_STORE``. Dates already in the store are skipped. Usage, with the S3 variables of the
bucket set:
``OCEANBENCH_MIXED_LAYER_DEPTH_STORE=s3://bucket/prefix python edito/process/mixed_layer_depth_store_build.py <file>``,
where ``<file>`` is the challenger file.
"""

import logging
import sys
from time import perf_counter

from oceanbench.core import mixed_layer_depth_cache
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.derived_quantities import compute_mixed_layer_depth
from oceanbench.core.evaluate import open_challenger_dataset
from oceanbench.core.reference_depths import reference_at_challenger_depths
from oceanbench.core.references.glo12 import glo12_analysis_dataset
from oceanbench.core.references.glorys import glorys_reanalysis_dataset
from oceanbench.core.regions import GLOBAL_REGION_NAME, subset_dataset_to_region

_STARTS_PER_BATCH = 13

logger = logging.getLogger(__name__)


def _store_batch(reference_dataset_of, batch, key: tuple) -> None:
    with mixed_layer_depth_cache.evaluation_cache(store_write=True) as cache:
        if cache is None:
            raise RuntimeError(
                "mixed layer depth reuse is turned off (OCEANBENCH_MIXED_LAYER_DEPTH_REUSE), nothing stored"
            )
        cache.reference_mixed_layer_depth(
            key,
            reference_at_challenger_depths(
                subset_dataset_to_region(reference_dataset_of(batch), GLOBAL_REGION_NAME), batch
            ),
            compute_mixed_layer_depth,
        )
        if not cache.has("reference", key):
            raise RuntimeError("reference mixed layer depth was not split by valid date, nothing stored")


def build(challenger_python_code: str, starts_per_batch: int = _STARTS_PER_BATCH) -> None:
    challenger_dataset = subset_dataset_to_region(open_challenger_dataset(challenger_python_code), GLOBAL_REGION_NAME)
    start_count = challenger_dataset.sizes[Dimension.FIRST_DAY_DATETIME.key()]
    for reference_dataset_of in (glorys_reanalysis_dataset, glo12_analysis_dataset):
        name = reference_dataset_of.__name__
        for first in range(0, start_count, starts_per_batch):
            batch_start = perf_counter()
            batch = challenger_dataset.isel(
                {Dimension.FIRST_DAY_DATETIME.key(): slice(first, first + starts_per_batch)}
            )
            _store_batch(reference_dataset_of, batch, ("build", first, name))
            last = first + batch.sizes[Dimension.FIRST_DAY_DATETIME.key()] - 1
            logger.info("build %s starts %d..%d in %.1f s", name, first, last, perf_counter() - batch_start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with open(sys.argv[1], encoding="utf-8") as challenger_file:
        build(challenger_file.read())
