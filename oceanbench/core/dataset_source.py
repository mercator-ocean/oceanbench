# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from dataclasses import dataclass

import xarray

DATASET_SOURCE_KIND_ATTRIBUTE = "oceanbench_source_kind"
DATASET_SOURCE_NAME_ATTRIBUTE = "oceanbench_source_name"
DATASET_SOURCE_RESOLUTION_ATTRIBUTE = "oceanbench_source_resolution"
DATASET_SOURCE_VARIANT_ATTRIBUTE = "oceanbench_source_variant"
CONSTANT_LEAD_DAYS_ATTRIBUTE = "oceanbench_constant_lead_days"


@dataclass(frozen=True)
class DatasetSource:
    kind: str
    name: str
    resolution: str | None = None
    variant: str | None = None


def with_dataset_source(
    dataset: xarray.Dataset,
    *,
    kind: str,
    name: str,
    resolution: str | None = None,
    variant: str | None = None,
) -> xarray.Dataset:
    attrs = dict(dataset.attrs)
    attrs[DATASET_SOURCE_KIND_ATTRIBUTE] = kind
    attrs[DATASET_SOURCE_NAME_ATTRIBUTE] = name
    if resolution is None:
        attrs.pop(DATASET_SOURCE_RESOLUTION_ATTRIBUTE, None)
    else:
        attrs[DATASET_SOURCE_RESOLUTION_ATTRIBUTE] = resolution
    if variant is None:
        attrs.pop(DATASET_SOURCE_VARIANT_ATTRIBUTE, None)
    else:
        attrs[DATASET_SOURCE_VARIANT_ATTRIBUTE] = variant
    return dataset.assign_attrs(attrs)


def get_dataset_source(dataset: xarray.Dataset) -> DatasetSource | None:
    kind = dataset.attrs.get(DATASET_SOURCE_KIND_ATTRIBUTE)
    name = dataset.attrs.get(DATASET_SOURCE_NAME_ATTRIBUTE)
    if kind in (None, "") or name in (None, ""):
        return None
    resolution = dataset.attrs.get(DATASET_SOURCE_RESOLUTION_ATTRIBUTE)
    variant = dataset.attrs.get(DATASET_SOURCE_VARIANT_ATTRIBUTE)
    return DatasetSource(kind=kind, name=name, resolution=resolution, variant=variant)


def with_constant_lead_days(dataset: xarray.Dataset) -> xarray.Dataset:
    """Mark a challenger whose fields are the same at every lead day, such as a persistence baseline."""
    return dataset.assign_attrs({CONSTANT_LEAD_DAYS_ATTRIBUTE: 1})


def has_constant_lead_days(dataset: xarray.Dataset) -> bool:
    return CONSTANT_LEAD_DAYS_ATTRIBUTE in dataset.attrs
