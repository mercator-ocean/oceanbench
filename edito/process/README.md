<!--
SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# OceanBench evaluation as an EDITO process

`run-evaluation.sh` runs `oceanbench evaluate` (scores and, optionally, the viewer data) in the EDITO "generic process" job, then uploads the results to S3.
It installs OceanBench from the cloned branch itself, so the job evaluates exactly the code of that branch, then hands over to `job_runner.py`, which checks the inputs, runs the mode in stages, uploads the results and prints the summary (`memory_monitor.py` samples the memory).
The upload goes in order: data files, then zarr metadata, then the JSON files of subdirectories, then top-level files, and manifests and indexes last, so no index points at a file not yet uploaded. The eddy census files follow the same order; they are not a separate last step.

## Form values

In the EDITO datalab, launch the "Generic process" service (catalog "Processes") and fill in:

| Field | Value |
|---|---|
| Source | My code is based on a Python or Shell script |
| Git repository | `https://github.com/mercator-ocean/oceanbench.git` |
| Git branch | the branch to evaluate, for example `main` |
| Entrypoint path | `edito/process/run-evaluation.sh` |
| Environment path | `edito/process/environment.yaml` |
| Target | My process should execute on EDITO Cloud, no GPU |
| CPU request / limit | `7200m` / `7200m` |
| Memory request / limit | `28Gi` / `28Gi` |
| S3 | enabled (the uploads use the injected `AWS_*` variables) |
| Copernicus Marine | enabled (the references and observations need an account) |

The paths are relative to the root of the repository: the job runs the entry script from there.

## Process inputs

Each input is an environment variable of the job.
Only `CHALLENGER` is required; leave the others out to use their default.

| Name | Example | Meaning |
|---|---|---|
| `CHALLENGER` | `glonet` | A file name of `challenger_datasets` without `.py`, a path in the repository (`assets/glonet_sample.py`) or an `https` URL of a challenger file |
| `START_DATES` | `2024-01-03,2024-01-10` | Evaluate only these start dates (comma separated) |
| `START_COUNT` | `4` | Evaluate only the first N start dates (not with `START_DATES`) |
| `LAGRANGIAN_SEEDING_START_DATE` | `2024-01-03` | With `MODE=shard`, required: the first start date of the whole year, on which every shard seeds its Lagrangian particles |
| `LAST_START_DATE` | `2024-12-25` | With `MODE=shard`, required: the last start date of the whole year, up to whose forecast every shard reads the Class IV observations |
| `RUN_NAME` | `glonet` | Name of the scores file and of the viewer dataset, by default the challenger file name |
| `REGION` | `ibi` | Official region, `global` by default |
| `OUTPUT_BUCKET` | `oceanbench-bucket` | Bucket to upload to. Without it nothing touches S3 and the scores are printed to the log (see Logs) |
| `UPLOAD` | `true` | `false` ignores `OUTPUT_BUCKET`: no S3 check, no upload |
| `PRINT_SCORES` | `auto` | Print the scores to the log: `auto` (only without upload), `true` or `false` |
| `OUTPUT_PREFIX` | `dev/benchmark/glonet-2024` | Prefix to upload under, required with `OUTPUT_BUCKET` |
| `OVERWRITE` | `false` | The job stops before computing anything if the prefix already holds objects, unless this is `true` |
| `VIEWER` | `true` | Also build the viewer data (`--viewer-artifacts-dir`) |
| `VIEWER_ONLY` | `false` | Rebuild only the viewer data from an existing scores file |
| `SCORES_FILE` | `s3://oceanbench-bucket/dev/benchmark/glonet-2024/glonet.global.scores.json` | With `VIEWER_ONLY=true`: the scores file to read (`s3://`, `https://` or a path). By default the scores file under `OUTPUT_PREFIX` |
| `DASK_NUM_WORKERS` | `16` | Dask threads. By default twice the CPU limit, at most 32 (the threads mostly wait on remote reads) |
| `OMP_NUM_THREADS` | `1` | Also `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMBA_NUM_THREADS`. By default 1 with the Dask threads scheduler (the Dask threads already use every CPU), else the CPU limit |
| `MEMORY_ALERT_GB` | `20` | Every 5 s memory sample whose anonymous memory is above this is logged as a `[memory high]` line (the minute `[memory]` line also gives the maximum of the 5 s samples since the previous line) |
| `MODE` | `shard` | `evaluate` (default), `shard`, `merge`, `eddy`, `eddy-merge` or `mld-store`, see "Year in several jobs". `mld-store` computes the global reference mixed layer depths of the challenger start dates and writes them to `OCEANBENCH_MLD_STORE` (`s3://bucket/prefix`); it uploads nothing under `OUTPUT_PREFIX` and takes no `REGION` but `global` |
| `SHARD_PREFIXES` | `dev/x/glonet/shard-1,dev/x/glonet/shard-2` | With `MODE=merge` or `MODE=eddy-merge`: the `OUTPUT_PREFIX` of each shard job in `OUTPUT_BUCKET`, in start date order |
| `OCEANBENCH_PY_EDDY_TRACKER_SPEC` | `git+https://github.com/Murkyy/py-eddy-tracker@3753962e9553f0fb0fd47219afadd1a019bff30a` | A pip installable py-eddy-tracker, for the eddy census of grids finer than 0.3 degree. The example is a fork of the upstream master for numpy 2 and matplotlib 3.10 (Polygon3 builds from source with the gcc of the environment). The job fails if it does not import; without it the eddy census is skipped, with a log line saying so |
| `WAIT_FOR_SHARDS_HOURS` | `12` | With `MODE=merge` or `MODE=eddy-merge`: first wait up to this many hours until every shard of `SHARD_PREFIXES` holds its `_SHARD_DONE` marker; stop at a `_SHARD_FAILED` marker. A shard job with upload writes one of these markers when it ends |
| `MAX_RUNTIME_HOURS` | `12` | Stop the computing command when the job has run this many hours |
| `COMPARE_WITH_MAIN` | `false` | With `MODE=evaluate` or `MODE=merge`: compare the scores with the scores of the same challenger and region published by main (default version of `public/evaluation-reports/index.json`), log the table and upload it as `comparison-with-main.md` |

The other `OCEANBENCH_*` variables of OceanBench (for example `OCEANBENCH_EDDY_CENSUS_MAX_WORKERS`, `OCEANBENCH_STAGE_MAX_WORKERS`, `OCEANBENCH_REMOTE_RETRIES`) can be given as inputs too.
By default the number of eddy census workers is set by OceanBench from the memory left to the job.

## Outputs

Under `s3://OUTPUT_BUCKET/OUTPUT_PREFIX/`:

- `<name>.<region>.scores.json`, the scores file;
- `viewer/`, the viewer data, uploaded data first and the index and manifest files last, so that a reader never sees an index pointing to missing files.

The S3 variables EDITO injects are those of your EDITO storage: to write into another bucket, its credentials must be the ones in the `AWS_*` variables of the job.

## Modes

| `MODE` | What the job does | Uploads under `OUTPUT_PREFIX` |
|---|---|---|
| `evaluate` (default) | Scores the selected start dates (all by default) in one job, and builds the viewer data with `VIEWER=true` | scores file, `viewer/` |
| `shard` | Scores the `START_DATES` of one part of the year, for a later `merge` | scores file of the shard, `merge-inputs/`, the eddy census of its start dates, `monitor/memory.csv` |
| `merge` | Merges the shards of `SHARD_PREFIXES` into the scores and viewer data of the year | scores file, `viewer/` |
| `eddy` | Detects the eddies of its `START_DATES` (sea surface height only, no scores) | the eddy census of its start dates |
| `eddy-merge` | Gathers the eddy census of the `eddy` jobs of `SHARD_PREFIXES` | `viewer/insights/<challenger>/<region>/` eddy files |
| `mld-store` | Computes the global reference mixed layer depths of the start dates into `OCEANBENCH_MLD_STORE` | nothing |

## Year in several jobs

A year does not fit in one job's memory and time for most models, so it can be split by start dates: several `MODE=shard` jobs, then one `MODE=merge` job.
The job passes `START_DATES` and `START_COUNT` to OceanBench as `OCEANBENCH_START_DATES` and `OCEANBENCH_START_COUNT`; the challenger file is not changed, and the challengers of the library open only the selected start dates.

Rules for the shards:

- together they hold every start date of the year once, in order (`START_DATES` of each shard);
- every shard but the last holds an even number of start dates (for 52, for example 14, 14, 12 and 12): the geostrophic currents are computed by pairs of start dates;
- every shard gets the same `LAGRANGIAN_SEEDING_START_DATE`, the first start date of the year: one evaluation seeds the Lagrangian particles on the sea surface height of its first start date, so the shards seed the same particles;
- every shard gets the same `LAST_START_DATE`, the last start date of the year: one evaluation reads the Class IV observations up to the end of the forecast of its last start date, and the observations of the last day of a forecast are also in the next day file, so the last start date of a shard needs that file as in one evaluation.

Each shard uploads, under `merge-inputs/`, the gridded scores and missing fractions of each start date (Arrow and NetCDF), the Lagrangian deviations of each start date with a digest of the seeded particles, the Class IV match-ups and the seeding and last start dates it was given.

The merge job, with the same `CHALLENGER`, `VIEWER=true` and no `START_DATES` (or all the start dates of the shards), downloads the shards listed in `SHARD_PREFIXES` and:

- gridded scores: takes the mean over the start dates of the values of each start date with the same dtype and the same Dask chunks as one evaluation, so the same sums in the same order;
- Lagrangian deviation: takes the mean over the start dates of the deviation of each start date;
- Class IV: pools the match-ups of all the start dates again, read from the shard files in place;
- viewer data: builds it for the whole year, maps included, and copies the eddy census of the shards with the start index of each start date in the year.

The merged scores are then bit for bit those of one evaluation of all the start dates.
The merge refuses shards that miss or repeat a start date, an odd shard that is not the last, a metric known to some shards only, a different seeding start date or particle digest, or a different `LAST_START_DATE`.
The code is in `oceanbench/core/sharding.py`; `shards.py` is its command line.

To add the eddy census alone to viewer data built without it, the `MODE=eddy` jobs detect the eddies of their `START_DATES`, then one `MODE=eddy-merge` job with `SHARD_PREFIXES` writes the eddy files of the year with their start index under `viewer/insights/<challenger>/<region>/`. Nothing else of the viewer data is written: `insights.json` is not, its `eddies` entry is set when the files are added to the published viewer data. Both modes need `VIEWER=true` and py-eddy-tracker (`OCEANBENCH_PY_EDDY_TRACKER_SPEC`).

## Logs

The log gives, for each stage (install, evaluate, upload), its start and end time, its duration, the peak memory of the job in the stage and overall, and the free disk.
It starts with the CPU and memory limits seen by the job.
The job exits with a non-zero status when any stage fails, with a `FAILED in stage` line and, for a shard, its step markers.
The 5 s memory samples go to `WORK_DIR/monitor/memory.csv`, which is never printed (a shard uploads it); the log has the minute `[memory]` lines and the summary.
The boolean inputs take `true`, `false`, `1`, `0`, `yes`, `no`, `on` or `off` in any case; any other value stops the job.

A successful job ends with a block between `BEGIN JOB SUMMARY` and `END JOB SUMMARY`: the wall time of each stage, the total, the peak memory (anonymous, with page cache, and the cgroup peak) and the size of the viewer data.
Without upload, it then prints the scores file gzipped and base64-encoded between `BEGIN SCORES JSON GZIP BASE64` and `END SCORES JSON GZIP BASE64` (about 16 kB for two GLONET starts), or a mean per metric and reference between `BEGIN SCORES MEAN TABLE` and `END SCORES MEAN TABLE` when the encoded file is over 2 MB.
To get the file back from a saved log:

```bash
sed -n '/^BEGIN SCORES JSON/,/^END SCORES JSON/p' job.log | sed '1d;$d' | base64 -d | gunzip > scores.json
```

## Evaluate on EDITO button

The GitHub workflow "Evaluate on EDITO" (Actions tab, "Run workflow", choose the branch) launches these jobs for anyone with write access to the repository.
Inputs: the challenger (`all` runs every forecast and baseline, the reference rows at the end of the list run only one by one), the scope (`full year`, or `quick test` for the first 4 start dates) and the shards (`auto`: 4 for the 1/12 degree challengers, 1 for the others).
For each challenger, `launch.py` starts the shard jobs and a merge job at once; the merge waits for the shard markers, merges, and compares the scores with main.
A challenger in one shard runs as one `MODE=evaluate` job with the same comparison.
The results go to `s3://oceanbench-bucket/dev/benchmark/edito-button/<branch>/<run number>/<challenger>/merged/` (scores file, `viewer/`, `comparison-with-main.md`); the workflow never writes outside `dev/` and refuses a prefix that already holds objects.
The workflow returns once every job container has started. A pod on a node that the cluster just added can die in its git clone: such a job is launched again under the name `<name>-r1`, up to 3 tries, and the workflow fails if it still does not start (its name is in the run log; EDITO removes a finished job service by itself, so read its events within the hour); a shard that fails writes `_SHARD_FAILED`, which stops the merge.
When they are done, run it again with action `report` and the same output prefix: the comparisons with main appear in the run summary.
EDITO usually removes finished job services by itself; action `cleanup` with the same output prefix deletes any left that succeeded and keeps the failed ones.

## Size

GLONET (1/4 degree), two starts, scores and viewer data without eddies, 7.2 CPUs and 28 GB: 8 minutes in all (environment and install 1 minute, evaluation 6.5 minutes, upload 8 seconds), peak memory 5.7 GB.
One 1/12 degree start with the eddy census (8 workers), 8 CPUs and 32 GB: about 20 minutes, peak under 20 GB.
A full year (52 starts) of a 1/12 degree model is about 18 hours in one job.
