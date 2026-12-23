<!--
SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# observations2024-v4 builder

`build_observations.py` builds the Class IV observation store that
`oceanbench/core/references/observations.py` reads, one zarr per UTC day:

```
s3://oceanbench-bucket/public/observations2024-v4/<YYYYMMDD>.zarr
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
source flags let through, as described on the Evaluation methods page linked
above. Its thresholds are in `POLICY`.

[`reject_list.csv`](reject_list.csv) lists the faulty instruments. Each row
gives the platform code, the instrument (`obs_type` 1 is an Argo float, 2 a
surface drifter), the variable, the first and last rejected day, the reason and
the source that shows the fault.

Surface drifter temperatures are compared with the surface temperature of the
[World Ocean Atlas 2023](https://www.ncei.noaa.gov/products/world-ocean-atlas).
The mean is the 1991-2020 monthly one at 0.25 degree. The standard deviation is
the 5 degree one over all decades, or the 1 degree one where that box has fewer
than 2 observations. The 36 files are read from `--woa23-dir` and downloaded
from NOAA when missing.

This comparison is not applied north of 66° N. The sea ice check covers that
area. It blanks drifter temperatures above 2 °C where satellite sea ice covers
at least 80 % of the ocean, since water under sea ice stays near freezing. In
2024 it blanks 1,144 values, all north of 66° N, and a limit of 5 standard
deviations would miss 250 of them.

No check uses a model, and all challengers are scored on the same values. The
checks have known limits:

- north of 66° N, only the list and the sea ice check apply to drifters
- drifters with a moderate error can stay below 5 standard deviations
- a few values removed by the atlas check are probably real water: of its 1,024
  values in 2024, 99 are within 1 °C of the ESA CCI satellite analysis, for
  example cold water off south-east Greenland
- positions are only checked by the source flags
- the observations given to challengers as inputs are not cleaned

## Basis version

Each day store carries the basis version in the root attribute
`obs_basis_version`, and the reader refuses any day store that does not declare
the expected one. The default basis version is `2024-v4.0.0`.

## Running it

Environment variables: `COPERNICUSMARINE_SERVICE_USERNAME` and
`COPERNICUSMARINE_SERVICE_PASSWORD` for
the sea level anomaly downloads, and `CF_KEY` and `CF_SECRET` (or the standard
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`) for the target bucket. The
source bucket is read anonymously.

```sh
python build_observations.py --start 2024-01-01 --end 2025-01-04 --workers 8
```

Each day writes to a temporary prefix and is renamed on success, alongside a
`<YYYYMMDD>.manifest.json` recording the policy, the source files, the row
counts before and after the policy, the quality check counts, and the package
versions used. The sea ice check reads its fields through the Copernicus
Marine login.

Each day store also records `builder_script_sha256`, the hash of the script as
it ran on the build machine.

## Days after 2024

The same script and `POLICY` build the days a live forecast is scored on:

```sh
python build_observations.py --start 2026-10-29 --end 2026-11-07 --workers 4 \
    --target s3://oceanbench-bucket/dev/observations-live \
    --obs-basis-version 2026-v4.0.0 --near-real-time-sla
```

`--near-real-time-sla` reads sea level from the near real time product, because
the reprocessed one stops earlier. The satellites are the same seven, with
Sentinel-6A in high resolution mode, the only one this product has.

The newest days are incomplete: drifter currents are published about 9 days
after the measurement, and most files are updated for 3 to 4 weeks. Pass
`--allow-missing-in-situ` and `--allow-missing-sla` to build them with what
exists. `reject_list.csv` only covers 2024, and the sea ice check is skipped
for a day whose sea ice fields are not published yet.
