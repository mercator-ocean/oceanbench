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

Each step is a `Makefile` target (`evaluate-on-edito`, `watch-edito-evaluation` and others). It can be run by hand in the test environment, with the inputs of the workflow as environment variables (`ACTION`, `CHALLENGER`, `OUTPUT_PREFIX`...) and its credentials: `EDITO_OFFLINE_TOKEN`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_S3_ENDPOINT`, `AWS_DEFAULT_REGION`, `COPERNICUSMARINE_SERVICE_USERNAME` and `COPERNICUSMARINE_SERVICE_PASSWORD`.
Push the branch first, because the jobs clone it from GitHub. For example, a quick test of `glonet` in one job:

```bash
export OUTPUT_PREFIX=dev/benchmark/my-test
make evaluate-on-edito ACTION=launch CHALLENGER=glonet SCOPE="quick test" SHARDS=1 RUN_ID=my-test \
    REPOSITORY=https://github.com/mercator-ocean/oceanbench.git BRANCH=my-branch COMMIT="$(git rev-parse HEAD)"
make watch-edito-evaluation
```

The jobs read the mixed layer depth of the references from a store in the bucket. Set `MIXED_LAYER_DEPTH_STORE` to an empty value to compute it in each job.

## Evaluate on EDITO button

Add the challenger file to `challenger_datasets/` on a branch. In the Actions tab, choose "Evaluate on EDITO", then "Run workflow" on that branch. Type the file name without `.py`, for example `glonet`, and press "Run workflow".
The workflow runs from the branch it is pressed on, so a branch gets the current button code only once it is rebased on `main`.

| Field | Meaning |
|---|---|
| `challenger` | A file name of `challenger_datasets/` without `.py`, several separated by commas, or `all` |
| `scope` | `full year` (52 start dates), or `quick test` for the first 4, never published |
| `region` | `global` or `ibi` |
| `action` | What to do, see below |
| `run` | For the actions other than `launch`: empty for the latest launch of the branch, or a run number (`47`, `47-2` for an attempt), a run URL or an output prefix (`dev/...`). For `update viewer data`, one or several separated by commas |
| `main_scores` | Also show the scores of `main` for the models the branch did not score. Tick it when the branch only adds or changes a model, not when it changes how scores are computed. Left off on a rerun, it removes the scores of `main` from the branch site |
| `viewer_parts` | Viewer files to write too: `all`, or some of `maps,observations,errors` |
| `viewer_only` | Write these files without scoring |
| `class4_only_from` | Output prefix of an earlier launch, to score only its observations again |

Actions:

- `launch` starts the jobs of a new run. The `watch` job of the same workflow run then follows it to the end.
- `watch` follows an earlier run again, for example after the watch of its workflow run stopped.
- `report` lists the merged scores, the failures and the dead jobs of a run. It changes nothing.
- `resume` launches again every job of a run that did not succeed and is not running, then watches the run. It is refused while a watch of the run is alive: wait for that watch to end first.
- `cleanup` deletes the EDITO services of the jobs of a run that succeeded and keeps the failed ones.

Cancelling a workflow run started with `launch` deletes all its EDITO jobs. Cancelling a `watch` or `resume` run leaves the jobs running.

A full year takes a few hours. The scores then appear on the website of the branch, whose link ends the run summary. The website rebuilds itself every 5 minutes, so new scores show without a new commit. The run summary also gives the output prefix of the run in the development area of the bucket, with one `<challenger>/merged/<challenger>.<region>.scores.json` per challenger.

## Project quota

The quota of the project (pods, CPUs and memory) is shared with colleagues, so a run launches only the jobs that fit and the watch launches the others later.

- A run uses at most half of the pod quota. A job can make 3 pods, so this is 16 jobs for 100 pods.
- When the project uses 80% of its pods, the watch launches nothing and deletes the jobs of its run that have not started computing.
- When the quota cannot be read, a run keeps at most 4 jobs.

EDITO can stop a job before it computes, for example when a new node is not ready. The watch relaunches it after 4 minutes, then waits longer each time, and gives up after 7 attempts in a row. A job that dies while computing is relaunched at most 4 times.

## Viewer files

With `viewer_parts`, a launch also writes the files of the ocean viewer, in `<challenger>/merged/viewer/`:

- `maps`: the forecast maps at the surface and at 15, 92, 222 and 318 m.
- `observations` and `errors`: the Class IV observations, and the error of the model at each of them.

With `viewer_only` as well, one job per challenger writes the maps without scoring. It leaves no scores file, and the marker `merged/_SHARD_DONE` shows that it ended.

When only the observations changed, give the output prefix of the earlier launch in `class4_only_from` and `observations,errors` in `viewer_parts`. The jobs then score Class IV alone and update the scores file. The maps of the earlier launch stay valid.

To show a new model, or a new version of a model, in the viewer:

1. Launch its full year with `all` in `viewer_parts`.
2. Run action `update viewer data` with the number of that launch in `run`. One job takes the models that the viewer shows now, adds or replaces those of the launch, and writes the new data in `viewer-data/merged/viewer/` of its own output prefix. The present data stays as it is.
3. Open the viewer on the new data. When it is right, put its folder in `VIEWER_DATA_PREFIX` of `update_viewer_data.py` and in `YEARLY_ROOT` of the viewer page.

The maps of the errors leave out an observation where one of the models has no value, so a model with many missing values costs all others. The job stops before it uploads anything when its scores are not those of the scores files, or when a new model loses more observations than any present one. In the second case a person decides, and accepts the loss with `accepted_lost_observations` in `website/helpers/challenger_metadata.py`.

After a new version of the observations, first score all models again with `class4_only_from`, then give all these launches in `run`.

## Run one job by hand

Open the "Generic process" service of the EDITO datalab with its values already filled in:

[![Link to open resource in EDITO](https://dive.edito.eu/badges/Open-in-EDITO.svg)](https://datalab.dive.edito.eu/launcher/core-processes/generic?name=oceanbench-evaluation&configuration.git.repository=«https%3A%2F%2Fgithub.com%2Fmercator-ocean%2Foceanbench.git»&configuration.git.branch=«main»&configuration.script.entrypointPath=«edito%2Fprocess%2Frun-evaluation.sh»&configuration.script.environmentPath=«edito%2Fprocess%2Fenvironment.yaml»&target.edito.requests.cpu=«7200m»&target.edito.requests.memory=«28Gi»&target.edito.limits.cpu=«7200m»&target.edito.limits.memory=«28Gi»&processInputs%5B0%5D.name=«CHALLENGER»&processInputs%5B0%5D.value=«glonet»)

Change the Git branch to the one to evaluate, and set the process inputs. Each one is an environment variable of the job. Only `CHALLENGER` is required.

| Name | Example | Meaning |
|---|---|---|
| `CHALLENGER` | `glonet` | A file name of `challenger_datasets` without `.py`, a path in the repository (`assets/glonet_sample.py`) or an `https` URL of a challenger file |
| `START_DATES` | `2024-01-03,2024-01-10` | Evaluate only these start dates |
| `START_COUNT` | `4` | Evaluate only the first N start dates |
| `REGION` | `ibi` | `global` by default |
| `OUTPUT_BUCKET` | `my-bucket` | Bucket to upload to. The job writes with the `AWS_*` variables that EDITO injects |
| `OUTPUT_PREFIX` | `dev/my-test` | Prefix to upload under, required with `OUTPUT_BUCKET` |
| `OVERWRITE` | `true` | Write into a prefix that already holds objects |
| `VIEWER_PARTS` | `maps,errors` | Viewer files to write too |
| `VIEWER_RUNS` | `dev/benchmark/edito-button/main/47-1` | With `VIEWER_ONLY`: bring the viewer data up to date with the models of these runs |

A full year in one job takes about 16 hours for a 1/12 degree challenger. The button splits it into shards.
The other `OCEANBENCH_*` variables of OceanBench can be given as inputs too.

Without `OUTPUT_BUCKET`, the job prints the scores file in its log, gzipped and base64-encoded. To get it back from a saved log:

```bash
sed -n '/^BEGIN SCORES JSON/,/^END SCORES JSON/p' job.log | sed '1d;$d' | base64 -d | gunzip > scores.json
```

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
- The website uses `static-pages` 1.3.3: the image of 1.2.1 can no longer be downloaded.
- Onyxia keeps the environment of a service on update, so a branch site that changes its scores prefix is deleted and created again. The main site is never deleted.
- `website/build-website.sh` writes the built commit to `commit.txt` and the scores prefix to `reports-prefix.txt`. `edito/deploy-website.sh` creates a site only when it does not exist, then waits until it serves the latest commit of the branch.
