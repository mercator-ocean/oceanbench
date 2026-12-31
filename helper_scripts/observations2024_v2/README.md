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

The `POLICY` dictionary at the top of the script holds the choices:

- only quality control flag 1 reaches the scored columns, with position flag 1,
  time flags 1 and 2 and depth flags 1, 2 and 7 accepted for the row itself
- drifter currents come from the Copernicus filtered basis (`EWCT_FILTR` and
  `NSCT_FILTR`, inertial band removed) rather than the raw components
- the wind slippage estimate shipped with the drifter files is subtracted from
  the velocities wherever it is finite
- undrogued drifters, `CURRENT_TEST` codes 11 and 211, are flagged out
- a drifter that lost its drogue according to the delayed Copernicus product
  013_044 is flagged out where it has no wind slippage estimate, see
  [Lost drogues](#lost-drogues)
- the scored temperature is potential temperature, see
  [Evaluation methods](https://oceanbench.edito.eu/evaluation-methods/#evaluation-methods-observations)
- sea level anomalies are bounded at 2 metres in absolute value
- rows falling outside the target UTC day are flagged
- every source row is kept: a row that fails the policy carries `qc_keep=0`, its
  raw values, its own flags and a `qc_reason`, and its scored measurement
  columns are blank

The nine scored variable names and dtypes are those read by
`oceanbench/core/references/observations.py`.

## Quality checks

An Argo float can store several samplings of one dive. The source files hold
all of them on 35 days (January 2024 and 20, 21, 25 and 26 February 2024) and
almost always one on the other days. On the 35 days only the sampling that
`VERTICAL_SAMPLING_SCHEME` names primary is scored. When the primary sampling
is absent or empty, the first one with values is scored. The other samplings
stay in the store with the reason `repeated_sampling`.

After deduplication, `apply_quality_checks` blanks the wrong values that the
source flags let through and corrects the Argo salinities, as described on the
Evaluation methods page linked above. Its thresholds are in `POLICY`. A row left
without a scored value gets `qc_keep=0`, and `qc_reason` holds the first check
that caught it: `reject_list`, `under_sea_ice`, `woa23_anomaly`,
`repeated_sampling` or `argo_flags`.

### Faulty instruments

[`reject_list.csv`](reject_list.csv) lists the faulty instruments of all years.
Each row gives the platform code, the instrument (`obs_type` 1 is an Argo float,
2 the temperature of a surface drifter, 3 its current), the variable, the first
and last rejected minute and the reason. Where they are filled, `depth_from`,
`depth_to`, `latitude` and `longitude` limit the row to these depths and to this
place, within 0.01 degree. A current is listed by its eastward component, and
both components are blanked. The platform code `*` stands for every platform: it
is used for two failures of the current files in 2025.

### Drifter temperatures

Surface drifter temperatures are compared with the surface temperature of the
[World Ocean Atlas 2023](https://www.ncei.noaa.gov/products/world-ocean-atlas).
The mean is the 1991-2020 monthly one at 0.25 degree. The standard deviation is
the 5 degree one over all decades, or the 1 degree one where that box has fewer
than 2 observations. The 36 files are read from `--woa23-dir` and downloaded
from NOAA when missing. This comparison is not applied north of 66° N.

The sea ice check covers both poles. A day without a sea ice field is not built.

### Argo flags

The source files hold the flags of the day they were made. Argo has since then
checked many profiles again. The builder takes the later flags and salinity
corrections of the Copernicus product [013_001](https://doi.org/10.17882/46219).
A temperature or salinity is kept with flag 1 or 2. A level that is not in that
product, or has no flag there, stays as delivered.

`--argo-flags-dir` holds a copy of these flags and corrections, one file of about
110 MB per year. The copy is public, and its
[README](https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/observations-argo-flags-v5/README.md)
describes the columns and how a level is found. This command fetches it into
`argo_flags`, without a login:

```sh
curl --fail --create-dirs --output "argo_flags/argo_flags_#1.parquet" \
  "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/observations-argo-flags-v5/argo_flags_[2024-2025].parquet"
```

### Lost drogues

[`drogue_lost.csv`](drogue_lost.csv) gives the time each drifter lost its drogue
and the last time of its record, from the file headers of the dataset
`cmems_obs-ins_glo_phy-cur_my_drifter_PT1H_202611` of the product
[013_044](https://data.marine.copernicus.eu/product/INSITU_GLO_PHY_UV_DISCRETE_MY_013_044).
`list_lost_drogues.py` writes it again. Between these two times a current without
a wind slippage estimate has the reason `lost_drogue_without_wind_slippage`. A
zero estimate counts as missing on the days where more than 90 % of the file has
no estimate or a zero one.

The Argo flag files and `drogue_lost.csv` are generated using E.U. Copernicus
Marine Service Information.

### Known limits

No check uses a model. The checks have known limits:

- north of 66° N, only the list and the sea ice check apply to drifters
- drifters with a moderate error can stay below 5 standard deviations
- a few values removed by the atlas check are probably real water, for example
  cold water off south-east Greenland
- the potential temperature is computed with the salinity before its correction
- the Argo flags end with 2025 and at 600 m, other levels stay as delivered
- positions are only checked by the source flags
- the observations given to challengers as inputs are not cleaned

## Basis version

Each day store carries the basis version in the root attribute
`obs_basis_version`, and the reader refuses any day store that does not declare
the expected one. `--year` names the store and its basis version, by default
`observations2024-v5` and `2024-v5.0.0`. The policy and the checks are the same
for every year.

## Running it

Environment variables: `COPERNICUSMARINE_SERVICE_USERNAME` and
`COPERNICUSMARINE_SERVICE_PASSWORD` for
the sea level anomaly downloads, and `CF_KEY` and `CF_SECRET` (or the standard
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`) for the target bucket. The
source bucket is read anonymously. The script also needs `s3fs` and `pyarrow`,
which are not dependencies of the package.

```sh
python build_observations.py --start 2024-01-01 --end 2025-01-04 --argo-flags-dir argo_flags --workers 8
python build_observations.py --year 2025 --start 2025-01-01 --end 2026-01-10 --argo-flags-dir argo_flags --workers 8
```

Each day writes to a temporary prefix and is renamed on success, alongside a
`<YYYYMMDD>.manifest.json` recording the policy, the source files, the row
counts before and after the policy, the quality check counts, and the package
versions used. The sea ice check reads its fields through the Copernicus
Marine login.

Each day store also records `builder_script_sha256`, the hash of the script as
it ran on the build machine.

## Climatology at the observations

The Taylor diagram needs the monthly GLORYS climatology at each observation.
Run this again after each new observation store, because its rows follow the
rows of the observations:

```sh
python build_climatology.py --start 2024-01-01 --end 2025-01-04 --output-directory <directory>
```

It needs a Copernicus Marine login and skips the days already written. It
writes one `<YYYYMMDD>.zarr` per day, to be copied to
`public/climatology-at-observations2024-v5/`. An evaluation without these
files gives the same scores and no Taylor diagram.
