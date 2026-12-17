<!--
SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# OceanBench evaluation as an EDITO process

## Overview

The "Evaluate on EDITO" workflow scores the challengers of a branch on EDITO and publishes them on a website of that branch:

1. Launch: `make evaluate-on-edito` (`launch.py launch`) plans each challenger in shards of start dates (`planning.py`), records the plan under the output prefix of the run and starts the jobs that fit in the project quota (`job_launch.py`, `edito_client.py`).
2. Shards: each job runs `run-evaluation.sh`, which installs the launched commit with poetry and hands over to `job_runner.py`. The job scores its start dates and uploads its partial sums with a done or failed marker.
3. Watch: the `watch` job of the same workflow run (`make watch-edito-evaluation`, `watch.py`, `run_state.py`) checks the run every 10 minutes. It launches the jobs waiting for quota, relaunches dead ones within a budget and reports failures.
4. Merge: the last shard of a challenger to finish merges the shards into one scores file (`oceanbench.core.sharding`). A merge stopped by the time limit of its shard is run again as a merge job.
5. Publish: once a challenger is merged, the watch copies its scores to the reports of the branch and deploys the website of the branch (`publish.py`, `edito/deploy-website.sh`).

The actions `report`, `resume` and `cleanup` act on an earlier launch (see "Evaluate on EDITO button"). Each step of the workflow is a target of the `Makefile`, which can also be run by hand in the test environment with the same environment variables (see "Run the workflow steps by hand").

## The job

`run-evaluation.sh` runs `oceanbench evaluate` in the EDITO "generic process" job, then uploads the results to S3.
It installs OceanBench from the cloned branch itself, so the job evaluates exactly the code of that branch, then hands over to `job_runner.py`, which checks the inputs, runs the mode in stages, uploads the results and prints the summary (`memory_monitor.py` samples the memory).
The install is `poetry install`, which gives the versions of `poetry.lock`, as in the CI. It writes nothing into the clone, which belongs to root and which the job user cannot write: poetry installs into the job environment and keeps its cache in the work directory.
The job environment (`environment.yaml`) has the Python and poetry of the CI test environment (`conda_environment_test.yaml`), `gcc` for the Parcels kernels that the Lagrangian metric compiles, and `git` to fetch the launched commit when the branch moved since the launch.
The upload sends the files in parallel, in no set order. A shard writes its done marker only after its upload ends.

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
Only `CHALLENGER` is required. Leave the others out to use their default.

| Name | Example | Meaning |
|---|---|---|
| `CHALLENGER` | `glonet` | A file name of `challenger_datasets` without `.py`, a path in the repository (`assets/glonet_sample.py`) or an `https` URL of a challenger file |
| `START_DATES` | `2024-01-03,2024-01-10` | Evaluate only these start dates (comma separated) |
| `START_COUNT` | `4` | Evaluate only the first N start dates (not with `START_DATES`) |
| `LAGRANGIAN_SEEDING_START_DATE` | `2024-01-03` | With `MODE=shard`, required: the first start date of the whole year, on which every shard seeds its Lagrangian particles |
| `LAST_START_DATE` | `2024-12-25` | With `MODE=shard`, required: the last start date of the whole year, up to whose forecast every shard reads the Class IV observations |
| `REGION` | `ibi` | Official region, `global` by default |
| `OUTPUT_BUCKET` | `oceanbench-bucket` | Bucket to upload to. Without it nothing touches S3 and the scores are printed to the log (see Logs) |
| `UPLOAD` | `true` | `false` ignores `OUTPUT_BUCKET`: no S3 check, no upload |
| `OUTPUT_PREFIX` | `dev/benchmark/glonet-2024` | Prefix to upload under, required with `OUTPUT_BUCKET` |
| `OVERWRITE` | `false` | The job stops before computing anything if the prefix already holds objects, unless this is `true`. Its `diagnostics/` folder, which holds only traces such as the events the watch saved while the job waited, does not count |
| `DASK_NUM_WORKERS` | `16` | Dask threads. By default twice the CPU limit, at most 32 (the threads mostly wait on remote reads) |
| `OMP_NUM_THREADS` | `1` | Also `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `NUMBA_NUM_THREADS`. By default 1 with the Dask threads scheduler (the Dask threads already use every CPU), else the CPU limit |
| `MEMORY_ALERT_GB` | 80% of the pod memory limit (20 GB when none is exposed) | Every 5 s memory sample whose anonymous memory is above this is logged as a `[memory high]` line (the minute `[memory]` line also gives the maximum of the 5 s samples since the previous line) |
| `MODE` | `shard` | `evaluate` (default), `shard` or `merge`, see "Year in several jobs" |
| `SHARD_PREFIXES` | `dev/x/glonet/shard-1,dev/x/glonet/shard-2` | With `MODE=merge`: the `OUTPUT_PREFIX` of each shard job in `OUTPUT_BUCKET`, in start date order. With `MODE=shard` (and `MERGE_OUTPUT_PREFIX`): the same list, which holds the job's own `OUTPUT_PREFIX`. The shard that finds every sibling done merges them, see "Year in several jobs" |
| `MERGE_OUTPUT_PREFIX` | `dev/x/glonet/merged` | With `MODE=shard` and `SHARD_PREFIXES`: the `OUTPUT_PREFIX` of the merge run by the last shard |
| `MERGE_START_COUNT` | `4` | With `MODE=shard` and `SHARD_PREFIXES`: the `START_COUNT` of that merge (a quick test) |
| `MAX_RUNTIME_HOURS` | `12` | Stop the computing command when the job has run this many hours |
| `COMMIT` | `3f2c1a9` | Check out this commit after the clone and refuse to run on any other. The button sets it to the commit it was dispatched on. The shard markers record it and the merge refuses shards of different commits |
| `OCEANBENCH_MIXED_LAYER_DEPTH_STORE` | `s3://oceanbench-bucket/public/benchmark/mld-store` | Read the global reference mixed layer depths from this store (read only, built by hand with `mixed_layer_depth_store_build.py`). An entry whose `gsw_version` or MLD code hash differs from the job's is computed instead. `OCEANBENCH_MIXED_LAYER_DEPTH_STORE_VERIFY=N` recomputes the first N entries read and turns the store off for the job if one differs. The button sets the store to `s3://oceanbench-bucket/public/benchmark/mld-store` (`MIXED_LAYER_DEPTH_STORE` of the `evaluate-on-edito` target in the `Makefile`) and the check to 1. `launch.py --mixed-layer-depth-store ""` computes every entry in the job. |

The other `OCEANBENCH_*` variables of OceanBench (for example `OCEANBENCH_STAGE_MAX_WORKERS`, `OCEANBENCH_REMOTE_RETRIES`) can be given as inputs too. `OCEANBENCH_STAGE=challenger` is not set by default on EDITO: it copies every start of a shard to local disk before the evaluation, and a 1/12 degree shard of langya, wenhai or xihe (7 to 15 GB per start, 6 to 8 starts) does not fit the about 118 GB of node disk that the pods of a node share.

## Outputs

Under `s3://OUTPUT_BUCKET/OUTPUT_PREFIX/`:

- `<name>.<region>.scores.json`, the scores file.

The S3 variables EDITO injects are those of your EDITO storage: to write into another bucket, its credentials must be the ones in the `AWS_*` variables of the job.

## Modes

| `MODE` | What the job does | Uploads under `OUTPUT_PREFIX` |
|---|---|---|
| `evaluate` (default) | Scores the selected start dates (all by default) in one job | scores file |
| `shard` | Scores the `START_DATES` of one part of the year, for a later `merge` | scores file of the shard, `merge-inputs/`, `memory.csv`, `step_markers.txt` |
| `merge` | Merges the shards of `SHARD_PREFIXES` into the scores of the year | scores file |

## Year in several jobs

A year does not fit in one job's memory and time for most models, so it can be split by start dates: several `MODE=shard` jobs, then one merge, run by the last shard or by hand as a `MODE=merge` job.
The job passes `START_DATES` and `START_COUNT` to OceanBench as `OCEANBENCH_START_DATES` and `OCEANBENCH_START_COUNT`. The challenger file is not changed, and the challengers of the library open only the selected start dates.

Rules for the shards:

- Together they hold every start date of the year once, in order (`START_DATES` of each shard).
- Every shard but the last holds an even number of start dates (for 52, for example 14, 14, 12 and 12): the geostrophic currents are computed by pairs of start dates.
- Every shard gets the same `LAGRANGIAN_SEEDING_START_DATE`, the first start date of the year: one evaluation seeds the Lagrangian particles on the sea surface height of its first start date, so the shards seed the same particles.
- Every shard gets the same `LAST_START_DATE`, the last start date of the year: one evaluation reads the Class IV observations up to the end of the forecast of its last start date, and the observations of the last day of a forecast are also in the next day file, so the last start date of a shard needs that file as in one evaluation.

Each shard uploads, under `merge-inputs/`, the gridded scores and missing fractions of each start date (JSON and NetCDF), the Lagrangian deviations of each start date with a digest of the seeded particles, the Class IV sums of each start date (sum of squared differences and counts by variable, depth bin and lead day) and the seeding and last start dates it was given.

The merge, with the same `CHALLENGER` and no `START_DATES` (or all the start dates of the shards), downloads the shards listed in `SHARD_PREFIXES` and:

- gridded scores: takes the mean over the start dates of the values of each start date with the same dtype and the same Dask chunks as one evaluation, so the same sums in the same order.
- Lagrangian deviation: takes the mean over the start dates of the deviation of each start date.
- Class IV: adds up the sums of each start date in start date order, as one evaluation does, and takes the root of the mean.

The merged scores are then equal to those of one evaluation of all the start dates within the CI tolerance of 1e-6, observed at rounding level.
The merge refuses shards that miss or repeat a start date, an odd shard that is not the last, a metric known to some shards only, a different seeding start date or particle digest, or a different `LAST_START_DATE`.
The code is in `oceanbench/core/sharding.py`. `shards.py` is its command line.

Each shard job with upload writes `_SHARD_DONE` or `_SHARD_FAILED` when it ends, and a `_SHARD_HEARTBEAT` every 5 minutes while it computes. With each heartbeat it also rewrites, under the shard's `diagnostics/<job name>/<pod name>/` folder, its `memory.csv`, `step_markers.txt`, the last 500 lines of its log (`log-tail.txt`) and `heartbeat.txt`, one line per beat with the time, job name, stage, last step and peak memory so far. A job killed mid-run thus leaves a trace. The merge skips this folder, and clearing a shard for a relaunch keeps it, so the traces of earlier attempts and earlier pods remain. The watch and `report` show, for each dead shard, the last step and peak memory of its latest attempt.
With `SHARD_PREFIXES` and `MERGE_OUTPUT_PREFIX`, a shard that has written `_SHARD_DONE` reads the markers of its siblings: if every one is done, it claims `_MERGE_CLAIM` in the parent of `MERGE_OUTPUT_PREFIX` with a conditional put (`If-None-Match: *`), and the winner merges into `MERGE_OUTPUT_PREFIX` in the same job.
The last shard to finish always sees every sibling done, and of two shards that finish together only one wins the claim.
A failed merge writes `_MERGE_FAILED` next to the claim. The shard itself stays done, and a `MODE=merge` job by hand can redo the merge.

## Logs

The log gives, for each stage (install, evaluate, upload), its start and end time, its duration, the peak memory of the job in the stage and overall, and the free disk.
It starts with the CPU and memory limits seen by the job.
The job exits with a non-zero status when any stage fails, with a `FAILED in stage` line and, for a shard, its step markers.
The 5 s memory samples go to `WORK_DIR/monitor/memory.csv`, which is never printed (a shard uploads it, with `step_markers.txt`, to `<OUTPUT_PREFIX>/memory.csv` and `<OUTPUT_PREFIX>/step_markers.txt`). The log has the minute `[memory]` lines, which also give the CPU cores used and the network bytes received per second since the previous line (cgroup `cpu.stat` and `/proc/net/dev`), and the summary.
The boolean inputs take `true`, `false`, `1`, `0`, `yes`, `no`, `on` or `off` in any case. Any other value stops the job.

A successful job ends with a block between `BEGIN JOB SUMMARY` and `END JOB SUMMARY`: the wall time of each stage, the total, the peak memory (anonymous, with page cache, and the cgroup peak).
Without upload, it then prints the scores file gzipped and base64-encoded between `BEGIN SCORES JSON GZIP BASE64` and `END SCORES JSON GZIP BASE64` (about 16 kB for two GLONET starts), or a mean per metric and reference between `BEGIN SCORES MEAN TABLE` and `END SCORES MEAN TABLE` when the encoded file is over 2 MB.
To get the file back from a saved log:

```bash
sed -n '/^BEGIN SCORES JSON/,/^END SCORES JSON/p' job.log | sed '1d;$d' | base64 -d | gunzip > scores.json
```

## Evaluate on EDITO button

To evaluate a model: add its challenger file to `challenger_datasets/` on a branch, open the Actions tab, choose "Evaluate on EDITO", "Run workflow" on that branch, type the file name without `.py` (for example `glonet`) and press "Run workflow".
A few hours later the scores are on the website of the branch, `https://oceanbench-<branch>.lab.dive.edito.eu`, whose link ends the run summary.
Nothing else needs typing: the output prefix comes from the branch and the run.

The GitHub workflow "Evaluate on EDITO" launches these jobs for anyone with write access to the repository.
It runs the workflow and `launch.py` from the branch it is pressed on, not from `main`: a branch made before the current button code only gets the current watch, relaunches and reports once it is rebased on `main`.
The form has seven fields:

| Field | Meaning |
|---|---|
| `challenger` | A file name of `challenger_datasets/` on the branch without `.py` (`glonet` by default), several separated by commas, or `all`. An unknown name is refused with the list of the branch |
| `scope` | `full year` (the 52 start dates of 2024, `START_DATES` in `planning.py`, 2025 is being added), or `quick test` for the first 4, never published |
| `region` | `global` or `ibi` |
| `action` | `launch`, or `watch`, `report`, `resume` or `cleanup` on an earlier launch |
| `run` | For the actions other than `launch`: empty for the latest launch of the branch, or the run number (`47`, `47-2` for an attempt) or URL of a launch |
| `main_scores` | Also show main's scores for the other models (off by default) |
| `job_prefix` | Leave `ob-`. Other values are for tests only |

Tick `main_scores` when your branch only adds or changes a model. Leave it off when it changes how scores are computed. When it is on, each publish copies, for every challenger the branch has not scored itself, the scores files of the latest version of `main` under `public/evaluation-reports/` (read only) into the version folder of the branch. The website tags those challengers "from main" and the others "this branch". Each copy carries the version of `main` it came from in its S3 metadata (`oceanbench-from-main`), so a copy is known as such even after an error mid-copy or when two runs of the branch publish together. A copy never replaces a file scored by the branch, a later run of the branch on that challenger replaces the copy, and a publish with the box off removes the copies. The summary lists every challenger shown from `main`.

The shards (`auto`, see "Size"), the time limit of a job (12 hours), the deadline of the watch (48 hours) and the mixed layer depth store (`s3://oceanbench-bucket/public/benchmark/mld-store`) keep their defaults, set in the `Makefile` targets the workflow calls. `launch.py` still takes them on its command line.
For each challenger, `launch.py` starts the shard jobs. The last one to finish merges them into the scores file of the challenger.
A challenger in one shard runs as one `MODE=evaluate` job.
The results go to `s3://oceanbench-bucket/dev/benchmark/edito-button/<branch>/<run number>-<run attempt>/<challenger>/merged/` (`<challenger>.<region>.scores.json`). The workflow never writes outside `dev/` and refuses a prefix that already holds objects.
The launch job returns once it has created the jobs that fit in the quota. It does not wait for them to start. A pod on a node that the cluster just added can die in its git clone: the watch launches such a job again under the name `<name>-r1`, `-r2`, and so on (EDITO removes a finished job service by itself, so read its events within the hour, or in `events.txt`). A shard that fails writes `_SHARD_FAILED`, and a shard killed without a marker stops writing its heartbeat. A merge needs every shard done.

The project quota (128 CPU, 512 GiB and 100 pods, shared with everyone in the project) paces the launch.
Before launching, `launch.py` reads the quota and its usage (`/my-lab/quota`, other people's pods count) and starts only the jobs that fit in the room free now. The others are recorded in `_services.json` as "waiting for room", and the watch launches them on its passes as room frees, under their first name.
A job waiting for room is not an attempt: it is never counted as dead and uses no relaunch budget.
A pass launches its dead jobs first, then merges, then the waiting jobs, never more than the free room. A relaunch left out for lack of room costs nothing and waits for the next pass.
A run with jobs waiting writes itself on a board (`dev/benchmark/edito-waiting/`), so concurrent runs split the quota evenly: each launches at most its share of the whole quota minus its live jobs, and a run with nothing live always gets one job when one fits, so none starves.
`launch.py` refuses only a job larger than the whole quota (7.2 CPU and 28 GiB each), which could never start.
A job whose pod Kubernetes cannot create for the quota (a `FailedCreate` event with `exceeded quota`) is shown as "queued (waiting for quota)" in the run summary and does not fail the workflow: the Job controller creates its pod once quota frees.
A launch that Onyxia itself refuses for the quota is recorded in `_services.json` as not launched and does not fail the workflow either. The watch launches it later.
Neither case has been tested live on EDITO yet.

A pod can die before its process starts, and Kubernetes then starts a new pod, up to 20 times, before the Job dies: the repository clone failed at start (DNS could not resolve github.com, usually a node that just joined), that is the `clone-user-repository` init container ending with `Could not resolve host: github.com` (exit 128), the pod in `Init:Error` and the Job at `BackoffLimitExceeded`. A `FailedMount` of `kube-root-ca.crt` ("not registered") often shows in the same events. It is a harmless warning, not the cause. The events of each such death are saved to its `events.txt`. The launch does not check or relaunch anything: the watch does (below). Each dispatch of the workflow, and each re-run of it, has its own output prefix. `launch.py` skips a prefix that already holds files, and before launching it writes a `_LAUNCH_CLAIM` object there with a conditional put (`If-None-Match: *`), so of two launches racing on the same prefix only one starts jobs.
When they are done, run it again with action `report` (the `run` field empty for the latest launch): the merged scores files appear in the run summary, with the failed shards and quick tests, the failed merges and the dead shards (no marker, and a heartbeat older than 30 minutes or none 3 hours after the launch).

The jobs run on chart generic 1.4.2, whose Job starts a new pod, with a new clone, for a pod that failed (`backoffLimit: 20`, `JOB_BACKOFF_LIMIT` in `planning.py`, `restartPolicy: Never`). Generic 1.2.1 and 1.3.1 had `backoffLimit: 0`. The limit is high because the clone fails on a node that just joined for about its first 5 minutes and Kubernetes puts the new pods of a Job on the same node every 13 to 15 s, with no growing delay: 20 lasts about 5 minutes there, while 3 were spent in under a minute. It cannot be much higher: the watch sees a Job give up from its `BackoffLimitExceeded` event, and Kubernetes drops it after too many events of the same Job (one per pod created). Tested on EDITO, the event came with 21 pods and never with 41, and that Job was never seen dead. Each failed pod also counts on the project quota of 100 pods (`count/pods`) until the watch deletes its service. A pod that died while computing with nothing recorded (out of memory, eviction, node loss) would run again as often, so once 4 pods of a Job started computing (`MAX_COMPUTING_PODS` in `job_runner.py`, counted from their `heartbeat.txt` in `diagnostics/<job>/`), the next pod writes a failed marker naming that stage (`check earlier pods of this job`) and computes nothing: the watch reports it as failed in the evaluation. A job that records its failure (its failed marker, or its done marker before a failed merge) ends with status 0, so Kubernetes runs again only a pod that ended with nothing recorded, such as a failed clone. These retries belong to the same attempt and use no relaunch. The heartbeat marker names its owner, job and pod: a new pod of the same Job that finds the shard left by an earlier pod of its Job takes it over at once (it claims the heartbeat, clears the partial outputs while keeping the diagnostics, and computes again), while a pod of another job is still refused as long as that job's heartbeat is fresh, unless it is a relaunch of it (`-rN`). A pod still alive that finds another pod named in the heartbeat (Kubernetes or the watch took it for dead) stops beating, uploads nothing more and writes no marker. It checks the owner at each beat, before each upload and before the done marker, so only the gap of one S3 round trip between a check and its write remains. A merge or evaluate job whose pod died after uploading part of its output is still refused by its new pod (its output folder is not empty). The watch relaunches it. Tested on EDITO: a pod that failed after its install with nothing recorded was followed by a new pod. A pod that wrote its failed marker was not run again. A clone that always fails got 4 pods per Job (then `backoffLimit: 3`), then `BackoffLimitExceeded`, and the watch relaunched it and gave it up as never started. Also tested on EDITO, with pods killed by `SIGKILL` from inside: a pod killed while computing and a pod killed halfway through its upload were each followed, about 80 s later, by a new pod of the same Job that took the shard over and finished it, with no relaunch by the watch, the diagnostics of the killed pods kept and the same scores. A pod that found another pod named in the heartbeat before its upload stopped with no marker, and the next pod took the shard over. A first pod whose shard already held an events file in `diagnostics/` (written before its Job was created, as the watch does while a pod waits for the quota) passed the destination check and finished. Real eviction, node loss and out-of-memory kills have not been tested (a `SIGKILL` from inside the pod stood in for them), nor an earlier attempt still alive when its relaunch (`-rN`) takes the shard over (unit tests only).
After the launch, the `watch` job of the same workflow run takes over, so one click runs the evaluation to its end. The launch only creates the jobs that fit in the quota. The watch launches the others, relaunches the dead ones and deletes the services of the run. Every 10 minutes it runs a `resume` pass (below) on the output prefix, and 3 minutes after a pass that launched anything it runs another, to see whether those jobs started.

| Case | What the watch does | Limit |
|---|---|---|
| Job died before computing (clone failed on DNS, `OutOfcpu` on a new node, no pod for 45 minutes, no heartbeat) | relaunches it, free of budget | 2 in a row (`MAX_START_DEATHS` in `run_state.py`), then the job is given up: "the job never started" with its last events. With up to 21 pods per Job, a job that can never start costs at most 3 Jobs and 63 pods |
| Job died after it started computing (it wrote a heartbeat), or wrote a failed marker | relaunches it | 4 relaunches per job (`MAX_RELAUNCHES` in `run_state.py`) |
| Setup failure (marker message starting `setup: `: clone, install or setup) | relaunches it, counted as above | stops at once when the same setup message comes twice (wrong commit, pip conflict) |
| `_SHARD_FAILED` or `_MERGE_FAILED` during the evaluation (a Python error while computing), from a shard, a merge or the evaluate job of a quick test | reports it, no relaunch | |
| Timeout (marker message starting `timeout: `) | reports "timeout: rerun with more shards". For an evaluate job (a quick test, or a run in one job) "timeout: rerun with a larger max_runtime_hours, or split it with the shards input" | |
| Merge run by the last shard stopped at the shard's time limit (`_MERGE_FAILED` message starting `out of shard time: `) | launches a `MODE=merge` job, which gets its own time limit | once |
| Job not launched (quota refused, launch failed, waiting for room) | launches it when room frees | the run deadline |

Rules:

- The deadline is 48 hours (`--deadline-hours`) plus 1 hour after the first launch, separate from the time limit of each job (`--max-runtime-hours`, 12 hours). A GitHub job stops after 6 hours, so the watch runs in up to 3 parts of 320 minutes, about 16 hours in all, each part within a 355 minute job timeout that leaves room for the setup. A part that finds the run ended stops at once. Past the third part, action `watch` on the same run continues until the deadline.
- A relaunch counts only once its launch is accepted. A job is given up when its budget is spent and its last attempt is no longer live. The message says "after 4 relaunches". Once a shard of a challenger failed for good, its shards still waiting for room are not launched.
- Before a relaunch the watch deletes the old service. When the delete fails, it relaunches only a service whose pod ended, or an unreadable one whose heartbeats went stale for 30 minutes, so two pods never write one prefix. A merge is judged from its own objects (`_MERGE_CLAIM`, `merged-heartbeat/`, `_MERGE_FAILED`).
- A transient EDITO or S3 error (HTTP 5xx, a network or S3 error) skips one pass with its traceback. Any other error stops the watch red with its traceback.
- EDITO access tokens live a few minutes, so the client takes a new one after 4 minutes and on any 401. A read (GET) that fails with a server error or a connection error is tried again after 5, 10, 20 and 40 s. A pass reads the state of each service once, and after the first service that cannot be read it stops retrying reads, so a pass where EDITO answers many 500s stays short. A service that cannot be read counts as live unless its shard shows it dead.
- Onyxia lists no pod (`tasks` empty in the app GET) for most running jobs too, so the heartbeat of the current attempt is what tells that a job computes.
- A pass deletes the service of a finished job 3 minutes after its success object (`_SERVICE_DELETE_GRACE_MINUTES` in `watch.py`), so the last upload of its diagnostics, which follows the results, is not cut. Kubernetes counts a finished pod in the quota until its service is deleted.
- A pass starts only while 15 minutes (`_PASS_MINUTES` in `watch.py`) are left of the watch part.
- A name that EDITO refused (quota or another error) never existed, so it is launched again under the same name. A PUT that raised may still have created the service, so the job then keeps the new name.
- The lease is written with `If-Match` on the version read (`If-None-Match: *` when there is none), so of two watchers racing on an expired lease only one writes it. On a store without conditional puts the watch puts the lease, reads it again 2 seconds later (`_LEASE_SETTLE_SECONDS`) and holds it only if it still names this watcher. The parts of one GitHub run share their run id, so a later part takes the lease of an earlier one over at once. Each renewal covers the wait to the next pass, the pass and 30 minutes (`DEPLOY_TIMEOUT_SECONDS` in `publish.py`): `edito/deploy-website.sh` waits up to 20 minutes for a site to serve and up to 6 minutes for a site it deletes to go, so the next pass never redoes a deploy still running.
- The conditional puts of the launch and merge claims (`If-None-Match: *`) rely on the CloudFerro S3 answering 412 to the second writer. A listing before the put covers a store that would ignore the condition.
- A launch refused with a message that mentions the quota (`_is_quota_refusal` in `job_launch.py`) counts as a quota refusal, and the watch launches it again. That wording is Kubernetes' and was not seen live.
- Jobs are launched with `share` so every member of the project sees them in the Datalab, whoever launched them. In Onyxia, `share` only lifts the owner filter of the service listing for the members of the same group project, and only the OceanBench team is in that project, so the S3 and Copernicus Marine options stay inside it. The `catalogType: Process` option is what makes EDITO list a job under "My processes" rather than "My applications".
- Each pass appends the new Kubernetes events of every watched job to `events.txt` in its `diagnostics/<job name>/` folder, since Kubernetes drops them after about an hour. Lines that may hold a secret (an environment assignment, or words such as token, password, secret or key) are replaced by a notice there and in the failure reports, which give the challenger, the shard, the failing step and the last 20 lines of its latest `log-tail.txt`. Their headline, and the error line the watch prints once when it first finds a failure (the pass that ends the run included), give the job name and the exception line of that log tail. The evaluate job of a quick test is handled as a shard: when it fails while computing it writes `_SHARD_FAILED` in `<output prefix>-heartbeat/`, next to its `diagnostics/`, and is reported this way and not relaunched. One whose pod was lost (node failure, eviction, no marker) is relaunched as any dead job.
- A job given up after its pod went says what the events and its heartbeat show: "its process started, then its pod ended without success (<event reasons>)" once its process container started or it wrote its heartbeat. "its repository clone or another init container failed, its process never started (<event reasons>)" when its repository clone started but not its process (a failed marker is checked first), "its pod was scheduled, but nothing shows its process starting (<event reasons>)" when only its scheduling shows, and otherwise "no event read shows a pod of it starting". When several pods of its Job wrote a heartbeat history, it says "its process started in N pods, each ended without success". The event reasons are those outside the normal steps of a pod and its waits for a node (`FailedScheduling`, `TriggeredScaleUp`, `NotTriggerScaleUp`), which delay a pod but never end it, without the harmless `FailedMount` of `kube-root-ca.crt`, which the last events of a given up job leave out too. "no pod left N min after its launch" only says that EDITO lists no pod now, since Kubernetes drops events after about an hour.
- A warning or verdict found again on each pass (a timeout, a failed marker, a given-up job, a service not deleted, another watcher holding the lease, a service EDITO cannot read) is printed once per job and cause, and again only when its text changes. The same holds for the state of each live job ("computing", "waiting for room in the project quota", "not started yet"), the project quota line and the count of launches left for a later pass. A failed marker written by an earlier attempt of a job that was relaunched since is not reported again: only a new failure of the relaunched job is. The run summary lists failed evaluate jobs (a quick test, or a run in one job) apart from failed shards.
- The summary names every service whose delete failed (for example an Onyxia answer `success: false`, a failed `helm uninstall`) even when EDITO no longer lists it, since Kubernetes objects of it may remain, which the workflow cannot see or delete. It says "Every service of this run is deleted" only when no delete failed.
- Launches and relaunches go out in waves of 10 with a 45-second pause (`--wave-size`, `--wave-pause-seconds`), so nodes the cluster adds take their pods a few at a time. `_services.json` is saved after each launch.
- Only one watch or resume acts on a prefix at a time (lease object `_WATCH_LEASE`, renewed each pass for the pass plus a website deploy). A launch refused because its prefix is taken does not start a watch. The launch records its challengers in `_planned.json`, so one that never got a manifest shows red as not launched.
- When the run ends (merged, given up or past its deadline), the watch deletes every service of the run whose pod no longer runs, after saving its events. It is green only when every challenger is merged. It is red for an empty prefix, a given-up job, or a run past its deadline. Its summary gives each challenger's state and result path (`s3://oceanbench-bucket/<output prefix>/<challenger>/merged/`).
- The watch publishes the scores of each challenger as soon as it merges, on the pass that finds it merged, so a challenger stuck in an `all` run does not hold back the others. The website deploy gets only `PATH`, `HOME`, the EDITO tokens and `GITHUB_ACTIONS` from the watch (`_ENVIRONMENT_PASSED_TO_SITE_DEPLOY` in `publish.py`), so it never sees the bucket or Copernicus Marine credentials. It copies the merged scores file to `s3://oceanbench-bucket/dev/benchmark/<branch>/evaluation-reports/<oceanbench version>/`, replacing the scores of the same challenger and region from an earlier run, and keeps the other challengers of the branch. It alone writes `index.json` there, from a listing of the prefix. It lists again 5 seconds later and rewrites it if the listing changed, so of two runs of the same branch publishing together the last index holds the challengers of both. `<branch>` is the branch name as `edito/deploy-website.sh` names its service (lowercase, other characters as `-`, 40 characters with `oceanbench-`. A longer name is cut and ends with 6 characters of a hash of the whole branch name, so two long branches never share a site). It then runs `edito/deploy-website.sh` with `REPORTS_PREFIX` set to that prefix, which creates the website `https://oceanbench-<branch>.lab.dive.edito.eu` or rebuilds it if it exists (a site reading another prefix, the production one included, is deleted and created again. The script refuses a prefix on the main site and never deletes it), and the summary ends with its link. Before putting the files it records in `_REPLACING` in the output prefix whether each one replaces scores the branch had ("replacing the earlier scores") or not ("first scores for this branch"), so a retry after a failed put or website update says the same. A file published by an earlier part or watch of the same output prefix, and not put again, is listed as "unchanged: published earlier from this output prefix". It then records the published files in `_PUBLISHED` in the output prefix, so later passes and parts of the watch do not publish them again. Challengers that did not merge are listed as not published. Their earlier scores stay. Nothing is published for a quick test (`START_COUNT` set: its scores would replace the full-year scores of the branch. The summary gives the paths of its merged scores), for `main` (its scores come with a release), for a run of several branches, or for a branch whose folder is used by something else (`edito-button` and `edito-waiting`, where this workflow writes its launches and its waiting board, and `rebuild-preview`, written by hand). Nothing is ever written under `public/`.
- The website writes the prefix it reads to `reports-prefix.txt`. When an existing website of the branch reads another prefix (for instance one created by "Update website" without a reports prefix, which reads `public/evaluation-reports/`, or one built before this file existed), the script deletes it, waits until it stops answering, and creates it again with the prefix of the branch, since Onyxia keeps the environment of a service on update. A deploy may take up to 30 minutes.
- Actions other than `launch` act on the output prefix of a launch of the branch: the latest one when `run` is empty, else the one of the run number or URL given (a URL of another branch's run takes that branch. A URL is looked up in the bucket like its run number, so the attempt that launched is found, and a URL of another repository is refused). A `dev/` prefix is still taken as is. A placeholder such as `<run>` is refused. Action `watch` watches an earlier run the same way.

Action `resume` on the same run launches again every job of `_services.json` that has no `_SHARD_DONE` (or success object), no live service (one that exists, did not fail, and is queued or, for a shard, still beats or is within 3 hours of its launch), with its original inputs and `OVERWRITE=true`, under the name `<name>-r<N>` recorded in `_services.json`. It deletes nothing. Unlike the watch, a manual `resume` also relaunches a shard or an evaluate job that wrote `_SHARD_FAILED`, except a timed-out one. For a merge or an evaluate job it first deletes the stale failed marker. It prints one line per job it relaunches, with the earlier failure in one line ("relaunched by resume. Its last attempt failed in step <step>: <exception>", or how it ended when it wrote no marker), and does not report that earlier failure again as an error. The `watch` job of the same workflow run then takes over, as after a launch, so the relaunched jobs are watched, merged and published. A resume refused because another watch holds the lease starts no watch. A failed marker counts only for the attempt that wrote it: a relaunched shard clears its folder once its pod starts, and until then the marker of an earlier attempt is ignored, so an attempt that dies before starting is relaunched as a start death. Onyxia keeps listing a Job that died as deployed, with no pod, and Kubernetes drops its events after about an hour. So a shard whose Kubernetes Job gave up (a `BackoffLimitExceeded` or `DeadlineExceeded` event) counts as dead at once and is relaunched on the next pass, and a shard with no such verdict counts as dead once its service started more than 45 minutes ago (`_NO_POD_DEAD_MINUTES`), with no heartbeat in the last 30 minutes and no quota or start event. A shard queued for the quota keeps its quota events and is left alone, and so is every job when the events cannot be read. A merge or evaluate job counts the same way: it writes its heartbeat to `<output prefix>-heartbeat`, and any object written under its output counts too. When EDITO cannot read a service (an error on the app GET), the same rule applies from the launch time of the attempt recorded in `_services.json`: no heartbeat from any attempt in the last 30 minutes, no object written under the shard's output for 30 minutes, and a launch more than 45 minutes ago mean dead. The watch then tries to delete the service and relaunches the shard under the next name even if the delete fails. A pod still alive behind an unreadable service would write twice, which the 30 silent minutes make unlikely.
A failed merge (`_MERGE_FAILED`) is rerun by `resume`, or by hand with a `MODE=merge` job, and a merge that stalled (every shard done, no merged scores, no live job) is relaunched by `resume` as a `MODE=merge` job.
EDITO does not always remove finished job services by itself (the watch deletes those of its run). Action `cleanup` on the same run deletes any left that succeeded and keeps the failed ones. When a launch run is cancelled, its last job `cleanup-on-cancel` deletes every service launched by that run (`--run-id`, the run number and attempt that are part of each service name), running or not, on the output prefix the launch used, so none is left counting on the project quota. Services of other runs on the same prefix are kept, the run is taken off the waiting board, and a delete that fails (including an Onyxia answer `success: false`, a failed `helm uninstall`) turns the job red. Its manifests stay, so `watch` on the prefix can resume it. Deleting a service runs `helm uninstall` through Onyxia. The Kubernetes Job itself cannot be seen or deleted from the workflow.
The status to trust is the summary of the GitHub run (or action `report`): it reads the markers in the bucket. The EDITO UI can show "Container starting" or "Failed" for a process that is fine, for instance a finished Job whose pod Kubernetes has already removed.

## Run the workflow steps by hand

The workflow only calls `make` targets, in the test environment (`make create-test-environment`, then `make install-package`). Each reads the inputs from environment variables, as in the workflow, and needs the EDITO and S3 credentials of the workflow for anything but `edito-output-prefix` with action `launch`:

| Target | Variables |
|---|---|
| `edito-output-prefix` | `ACTION`, `BRANCH`, `RUN_ID` (run number and attempt, `47-1`), `RUN`. Prints the output prefix |
| `evaluate-on-edito` | `ACTION`, `OUTPUT_PREFIX`, and for a launch `CHALLENGER`, `SCOPE`, `REGION`, `MAIN_SCORES`, `RUN_ID`, `REPOSITORY`, `BRANCH`, `COMMIT`, optionally `JOB_PREFIX`, `SHARDS`, `MAX_RUNTIME_HOURS`, `MIXED_LAYER_DEPTH_STORE` |
| `watch-edito-evaluation` | `OUTPUT_PREFIX`, `PART` (1 to 3), optionally `DEADLINE_HOURS` |
| `delete-cancelled-edito-evaluation` | `OUTPUT_PREFIX`, `RUN_ID` |

For example `ACTION=report OUTPUT_PREFIX=dev/benchmark/edito-button/<branch>/<run> make evaluate-on-edito`.

## Size

GLONET (1/4 degree), two starts, 7.2 CPUs and 28 GB: 8 minutes in all (environment and install 1 minute, evaluation 6.5 minutes, upload 8 seconds), peak memory 5.7 GB.
A full year (52 starts) in one job takes about 5 hours for glo12 with the mixed layer depth store, 13 hours without it, and about 14 hours for langya, wenhai or xihe (values below).

`shards=auto` cuts a challenger into shards of about one hour of evaluation, a whole number of start date pairs each, from the minutes per start date of `MINUTES_PER_START` in `planning.py`.
These are the largest values measured on finished shards with one shared field chunking, plus about 10%, global region, read from S3 without staging, 7.2 CPUs. glo12 assumes the mixed layer depth store hits (about 15.5 minutes per start when it misses). Not measured: wenhai, xihe and langya at more than 2 starts per shard or with store hits, every challenger but glo12 with store hits, and every IBI challenger but glonet. IBI takes the global values, an upper bound for its smaller region. A challenger missing from `MINUTES_PER_START`, one new on a branch for example, needs no change there: it is planned at `DEFAULT_MINUTES_PER_START`, 15 minutes per start date (13 shards of 4 start dates, about an hour each for a 1/4 degree model), and the run summary warns about it. Nodes differ by up to 1.5 times in speed, so a shard planned at one hour can take about 85 minutes on a slow pod.
The fixed setup of a job (pod start, clone and install) is 1.5 to 3 minutes.

| Challenger | min per start | Shards for 52 starts | Start dates per shard | Evaluation per shard |
|---|---|---|---|---|
| glo12 | 7 | 7 | 8 (last two 6) | about 56 min |
| glo12_persistence | 14.5 | 13 | 4 | about 58 min |
| langya, wenhai, xihe | 16, 17, 18 | 13 | 4 | about 64 to 72 min |
| glonet | 2.5 | 3 | 18, 18, 16 | about 45 min |
| hclimrep | 2 | 2 | 26 | about 52 min |
| glo12_1_degree | 5 | 5 | 12, then 10 | about 60 min |
| glo12_persistence_1_degree | 6.5 | 6 | 10, 10, then 8 | about 65 min |
| wenhai_1_degree | 10 | 9 | 6 (last 4) | about 60 min |
| xihe_1_degree, langya_1_degree | 8.5, 7.5 | 7 | 8 (last two 6) | about 60 to 68 min |
| glonet_1_degree, hclimrep_1_degree | 2.5, 2 | 3, 2 | 18, 18, 16 for the first, 26 for the second | about 45 to 52 min |

A quick test (4 starts) is one job for every challenger.
An explicit number of shards still works with `launch.py --shards`. It refuses one whose largest shard would pass `--max-runtime-hours` (12 hours when empty).

The 1/12 degree datasets (the GLO12 forecast, LangYa, WenHai, XiHe, GLO12 persistence and the 1/12 degree references) are opened with one dask chunk per horizontal field (`FIELD_CHUNKS` in `oceanbench/core/dataset_utils.py`). The other challengers and references keep their stored or automatic chunks, as in 0.7.0.
