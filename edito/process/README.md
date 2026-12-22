<!--
SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# OceanBench evaluation as an EDITO process

## Overview

The "Evaluate on EDITO" workflow scores the challengers of a branch on EDITO and publishes them on a website of that branch.

1. Launch: `make evaluate-on-edito` (`launch.py button`) cuts each challenger into shards of start dates (`planning.py`). It starts the jobs that fit in the project quota (`job_launch.py`, `edito_client.py`).
2. Shards: each job runs `run-evaluation.sh`. It installs the launched commit with poetry and hands over to `job_runner.py`. The job scores its start dates and uploads its partial sums.
3. Watch: the `watch` job of the same workflow run (`watch.py`, `run_state.py`) checks the run every 10 minutes. It launches the jobs waiting for quota, relaunches dead ones and reports failures.
4. Merge: the last shard of a challenger to finish merges the shards into one scores file (`oceanbench.core.sharding`).
5. Publish: once a challenger is merged, the watch copies its scores to the reports of the branch and deploys the website of the branch (`publish.py`, `edito/deploy-website.sh`).

Each step is a `Makefile` target (`evaluate-on-edito`, `watch-edito-evaluation` and others). It can be run by hand in the test environment, with the inputs of the workflow as environment variables (`ACTION`, `CHALLENGER`, `OUTPUT_PREFIX`...) and its EDITO and S3 credentials.

## Evaluate on EDITO button

Add the challenger file to `challenger_datasets/` on a branch. In the Actions tab, choose "Evaluate on EDITO", then "Run workflow" on that branch. Type the file name without `.py`, for example `glonet`, and press "Run workflow".
The workflow runs from the branch it is pressed on, so a branch gets the current button code only once it is rebased on `main`.

| Field | Meaning |
|---|---|
| `challenger` | A file name of `challenger_datasets/` without `.py`, several separated by commas, or `all` |
| `scope` | `full year` (52 start dates), or `quick test` for the first 4, never published |
| `region` | `global` or `ibi` |
| `action` | What to do, see below |
| `run` | For the actions other than `launch`: empty for the latest launch of the branch, or a run number (`47`, `47-2` for an attempt) or run URL |
| `main_scores` | Also show the scores of `main` for the models the branch did not score. Tick it when the branch only adds or changes a model, not when it changes how scores are computed. Left off on a rerun, it removes the scores of `main` from the branch site |

Actions:

- `launch` starts the jobs of a new run. The `watch` job of the same workflow run then follows it to the end.
- `watch` follows an earlier run again, for example after the watch of its workflow run stopped.
- `report` lists the merged scores, the failures and the dead jobs of a run. It changes nothing.
- `resume` launches again every job of a run that did not succeed and is not running, then watches the run.
- `cleanup` deletes the EDITO services of the jobs of a run that succeeded and keeps the failed ones.

A full year takes a few hours. The scores then appear on the website of the branch, whose link ends the run summary. The run summary also gives the output prefix of the run in the development area of the bucket, with one `<challenger>/merged/<challenger>.<region>.scores.json` per challenger.

## Project quota

The pod quota of the project is shared with colleagues. A job makes up to 3 pods (`JOB_BACKOFF_LIMIT` is 2), and failed pods count until their job is deleted. A run counts its jobs from its own record, at most half of the `count/pods` quota (16 jobs for 100 pods), and launches only what the quota usage leaves below 80% of the pods and within the CPUs and memory. The service listing is not used for this count, because it can still show services that were deleted. When the quota cannot be read, a run keeps at most 4 jobs. When the pods of the project pass 80% of the quota, the watch launches nothing and deletes the jobs of its run that have no running pod and have not started computing.
A job that dies before computing (eviction, node trouble, clone failure on a new node) is deleted at once and relaunched 4, 8, 16, 32, then 60 minutes after its death, and the watch looks again every 3 minutes until then. A new EDITO node can fail the clone of the chart for a few minutes (the chart has no retry), and the relaunch waits for it to be ready. It is given up after 7 such attempts in a row, which do not count against the 4 relaunches of jobs that failed while computing.

## Run one job by hand

In the EDITO datalab, launch the "Generic process" service (catalog "Processes") with these values.

| Field | Value |
|---|---|
| Source | My code is based on a Python or Shell script |
| Git repository | `https://github.com/mercator-ocean/oceanbench.git` |
| Git branch | the branch to evaluate |
| Entrypoint path | `edito/process/run-evaluation.sh` |
| Environment path | `edito/process/environment.yaml` |
| Target | My process should execute on EDITO Cloud, no GPU |
| CPU request / limit | `7200m` / `7200m` |
| Memory request / limit | `28Gi` / `28Gi` |
| S3 | enabled |
| Copernicus Marine | enabled |

Then set the process inputs. Each one is an environment variable of the job. Only `CHALLENGER` is required.

| Name | Example | Meaning |
|---|---|---|
| `CHALLENGER` | `glonet` | A file name of `challenger_datasets` without `.py`, a path in the repository (`assets/glonet_sample.py`) or an `https` URL of a challenger file |
| `START_DATES` | `2024-01-03,2024-01-10` | Evaluate only these start dates |
| `START_COUNT` | `4` | Evaluate only the first N start dates |
| `REGION` | `ibi` | `global` by default |
| `OUTPUT_BUCKET` | `my-bucket` | Bucket to upload to. The job writes with the `AWS_*` variables that EDITO injects |
| `OUTPUT_PREFIX` | `dev/my-test` | Prefix to upload under, required with `OUTPUT_BUCKET` |
| `OVERWRITE` | `true` | Write into a prefix that already holds objects |
| `VIEWER_PARTS` | `maps,scores` | Also build these kinds of [viewer files](https://oceanbench.edito.eu/documentation/viewer-data/), or `all`, into the `viewer` folder of the output |

A full year in one job takes up to 14 hours for a 1/12 degree challenger. The button splits it into shards.
The other `OCEANBENCH_*` variables of OceanBench can be given as inputs too.

Without `OUTPUT_BUCKET`, the job prints the scores file in its log, gzipped and base64-encoded. To get it back from a saved log:

```bash
sed -n '/^BEGIN SCORES JSON/,/^END SCORES JSON/p' job.log | sed '1d;$d' | base64 -d | gunzip > scores.json
```

## Build the viewer data

`launch.py launch --viewer-parts all` also builds the viewer data: each shard writes its start dates and the merge joins them into `<challenger>/merged/viewer/`. Each kind of file is a step of its own, and the log gives its time. Any of them can be left out, for example `--viewer-parts maps,columns,scores`.

`--viewer-only true --viewer-parts maps` writes the maps alone, in one job for each challenger and without scoring. The output holds no scores file, and `merged/_SHARD_DONE` marks its end.

When only the observations changed, `--class4-only-from <output prefix of the earlier launch> --viewer-parts observations,errors,scores` scores the Class IV observations alone. The new output holds the updated scores file, match-ups, scores and index files. The `observations` are the same for every challenger, so one launch per region writes them and the others need `errors` only. The maps, water columns and eddies of the earlier launch stay valid and are not written again.

## When something fails

Look first at the summary of the GitHub run, or run action `report`. It reads the state of each job from the bucket. The EDITO interface can show "Failed" or "Container starting" for a job that is fine.
A failure report gives the challenger, the shard, the failing step and the end of its log. The traces of each job are under `diagnostics/<job name>/` in its output prefix: the Kubernetes events in `events.txt`, and `log-tail.txt`, `memory.csv` and `step_markers.txt` in one folder per pod.

- A Python error while computing is reported and not relaunched. Fix the challenger or the code on the branch, then launch again.
- "timeout: rerun with more shards": a shard ran past its time limit. Run `make evaluate-on-edito` by hand with a larger `SHARDS`, or a larger `MAX_RUNTIME_HOURS` for a quick test.
- "the job never started" or a setup failure (clone, install, wrong commit): check the events of the job. When EDITO was the cause, run action `resume`. When the branch was, fix it and launch again, since `resume` reruns the launched commit.
- The watch stopped before the run ended (it follows a run for about 16 hours, in three GitHub jobs): run action `watch` on the same run. Action `cleanup` deletes the services left once the run is over.

## Constraints of the scripts

- `run-evaluation.sh` and `edito/deploy-website.sh` never print their environment or the EDITO responses, which hold credentials: never add `set -x`.
- `oceanbench/core/s3_client.py` imports only boto3 and botocore, because `edito_job.py` loads it before OceanBench is installed.
- A job that fails before `job_runner.py` records the failure in its failed marker and ends with status 0, so that Kubernetes does not start a new pod. The watch reads the marker.
- The clone of the job belongs to root and the branch may have moved since the launch: `run-evaluation.sh` fetches the launched commit into its work directory and runs again from there.
- The website uses `static-pages` 1.2.1: on 2026-12-07 it was the newest catalog version that could create a site.
- Onyxia keeps the environment of a service on update, so a branch site that changes its scores prefix is deleted and created again. The main site is never deleted.
- `website/build-website.sh` ends each build by writing `built-at.txt`. `edito/deploy-website.sh` creates a site only when it does not exist, and counts a deploy as done only once that file changes, so the page of the previous build is never taken for a rebuilt site.
