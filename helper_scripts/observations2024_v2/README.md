<!--
SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# observations2024-v5 builder

`build_observations.py` builds the Class IV observation store that
`oceanbench/core/references/observations.py` reads, one zarr per UTC day:

```
s3://oceanbench-bucket/public/observations2024-v5/<YYYYMMDD>.zarr
```

It is not part of the installed package.

## Policy

The choices are in the `POLICY` dictionary at the top of the script:

- only values that the source files flag as good are scored
- currents are the filtered ones of the source files, minus their wind slippage
  estimate where there is one
- currents of drifters that the source files flag as undrogued are left out
- temperatures are converted to potential temperature
- sea level anomalies above 2 metres in absolute value are left out
- rows outside the UTC day of the file are left out

No row is deleted. A row that is left out keeps its raw values and flags, with
`qc_keep=0`, blank scored columns and the reason in `qc_reason`.

## Quality checks

Some wrong values pass the source flags. The
[Evaluation methods](https://oceanbench.edito.eu/evaluation-methods/#evaluation-methods-observations)
page says which ones are left out and why. This section says where the checks
take their data.

`qc_reason` holds only the first reason found for a row. Counting the values of
one variable by reason can therefore give a number that is too low.

### Faulty instruments

[`reject_list.csv`](reject_list.csv) has one row per fault, with the platform
code, the variable, the first and last rejected minute and the reason. To add
one:

- `obs_type` is 1 for an Argo float, 2 for a drifter temperature and 3 for a
  drifter current
- the depth and position columns are optional and limit the row to that place
- for a current, list the eastward component, and both are left out
- the platform code `*` means every platform

### Drifter temperatures

They are compared with the
[World Ocean Atlas 2023](https://www.ncei.noaa.gov/products/world-ocean-atlas),
which the script downloads when it is missing. The sea ice check needs a sea ice
field, and a day without one is not built.

### Argo flags

Argo checks its profiles again after the source files are made. The builder
takes these later flags and salinity corrections from the Copernicus product
[013_001](https://doi.org/10.17882/46219). A level that is not in that product
stays as delivered.

`--argo-flags-dir` is the folder of these flags, one file of about 110 MB per
year. This command downloads them without a login:

```sh
curl --fail --create-dirs --output "argo_flags/argo_flags_#1.parquet" \
  "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/observations-argo-flags-v5/argo_flags_[2024-2025].parquet"
```

Their [README](https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/observations-argo-flags-v5/README.md)
describes the columns.

### Lost drogues

[`drogue_lost.csv`](drogue_lost.csv) says when each drifter lost its drogue, from
the Copernicus product
[013_044](https://data.marine.copernicus.eu/product/INSITU_GLO_PHY_UV_DISCRETE_MY_013_044).
`list_lost_drogues.py` writes it again. After that time, a current without a wind
slippage estimate is left out. On days where almost all estimates are missing or
zero, a zero counts as missing.

The Argo flag files and `drogue_lost.csv` are generated using E.U. Copernicus
Marine Service Information.

### Repeated Argo profiles

On 35 days of January and February 2024 the source files hold several samplings
of the same dive. Only the primary one is scored, or the first one with values
when the primary one is empty.

### Known limits

- north of 66° N, drifter temperatures are not compared with the atlas
- the atlas check also removes a little real water, about one removed value in
  eight, for example off Greenland
- a drifter with a moderate error can pass the atlas check
- the later Argo flags stop at 600 m and at the end of 2025
- the observations given to challengers as inputs are not cleaned

## Basis version

Each day store carries its version in the attribute `obs_basis_version`, and
OceanBench refuses a store with another version. `--year` sets the name and the
version of the store. The policy and the checks are the same for every year.

## Running it

Set `COPERNICUSMARINE_SERVICE_USERNAME` and `COPERNICUSMARINE_SERVICE_PASSWORD`
for the sea level and sea ice downloads, and `CF_KEY` and `CF_SECRET` (or
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`) for the target bucket. The
script also needs `s3fs` and `pyarrow`, which the package does not install.

```sh
python build_observations.py --start 2024-01-01 --end 2025-01-04 --argo-flags-dir argo_flags --workers 8
python build_observations.py --year 2025 --start 2025-01-01 --end 2026-01-10 --argo-flags-dir argo_flags --workers 8
```

A day appears in the store only once it is complete, with a
`<YYYYMMDD>.manifest.json` that gives the source files and the counts of each
check.
