# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import xarray
from oceanbench.core import challenger_datasets

challenger_dataset: xarray.Dataset = challenger_datasets.glo12_analysis()

challenger_dataset
