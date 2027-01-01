<!--
SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# Changelog

All notable changes to OceanBench are documented in this file.

**How to read this file.** Versions follow [semantic versioning](https://semver.org/) of the software:
a **major** version (X.0.0) makes incompatible changes, a **minor** version (0.X.0) adds functionality or,
while the major version is 0, makes incompatible changes, and a **patch** version (0.0.X) fixes bugs only.
Each version begins with a one-line **Scores** summary stating whether scores are comparable with the previous version.
When they are not, every challenger is re-evaluated.

A challenger added or a challenger's forecasts refreshed does not bump the version. It is
recorded as a dated bullet under a **Challengers** heading in the current version's section,
and the affected reports are re-published (never silently overwritten).

## Unreleased

**Scores:** the comparison to observations gains a high resolution sea level anomaly (SWOT) column; every other score is unchanged vs 0.8.0.

### Added

- **High resolution sea level anomaly (SWOT)** column in the comparison to observations: the Class IV RMSD of the sea level anomaly against SWOT L3 KaRIn wide-swath altimetry, with the same ocean mask and the same challenger sea level anomaly as along-track altimetry. The observations are daily stores built by `helper_scripts/swot_zarr/convert_swot_passes_to_daily_zarr.py`: one observation out of ten, with sea level anomalies bounded at 2 m as for along-track altimetry ([#404](https://github.com/mercator-ocean/oceanbench/pull/404)).
- `oceanbench stage` also downloads the SWOT observations, with the other observations ([#404](https://github.com/mercator-ocean/oceanbench/pull/404)).

### Added

- [Inputs of 2024 for the end-to-end models](https://oceanbench.edito.eu/documentation/input-observations/), which start from observations, with `oceanbench.datasets.input.end_to_end_inputs` ([#416](https://github.com/mercator-ocean/oceanbench/pull/416)).

### Changed
- Merge inputs are now format version 2: SWOT Class IV sums are always written and read (`class4-swot-sums.json`) ([#404](https://github.com/mercator-ocean/oceanbench/pull/404)).
- Class IV SWOT observations are streamed one start date at a time and staged locally; a region or period without SWOT no longer removes the other scores ([#404](https://github.com/mercator-ocean/oceanbench/pull/404)).

- Opening the input datasets is faster: the groups of a package are opened eight at a time. A lost connection is tried again ([#416](https://github.com/mercator-ocean/oceanbench/pull/416)).
- Evaluations are faster: `oceanbench evaluate` computes several scores at once, each in its own process, as many as the memory allows. It can therefore run the challenger file several times ([#417](https://github.com/mercator-ocean/oceanbench/pull/417)).

### Fixed

- 2026-12-31: the wind stress `ewss` and `nsss` of `ifs_forcings` was replaced for 2023, 2024 and 2025. The earlier values had no negative stress. No score uses them ([#419](https://github.com/mercator-ocean/oceanbench/pull/419)).

## 0.8.0 - 2026-12-29

**Scores:** Class IV temperature and salinity, and mixed layer depth, change for every challenger (see Fixed). Do not compare these scores with those of earlier versions. All other scores are comparable with 0.6.0 and 0.7.0.

### Challengers

- 2026-12-05: HClimRep forecasts are read from a new version of its files, and its 0.6.0 scores were computed again from them ([#381](https://github.com/mercator-ocean/oceanbench/pull/381)).
- 2026-12-22: Njord added (`njord` and `njord_1_degree`), the mean of a 20-member machine-learning ensemble from the University of Helsinki and Linköping University ([#409](https://github.com/mercator-ocean/oceanbench/pull/409)).

### Added

- `ifs_nowcasts` input function, which opens the weekly IFS nowcasts of 2024 ([#328](https://github.com/mercator-ocean/oceanbench/pull/328)).
- `OCEANBENCH_START_DATES` and `OCEANBENCH_START_COUNT` evaluate only some start dates. Set only one of the two. The scores file then lists them in `selected_start_dates` ([#399](https://github.com/mercator-ocean/oceanbench/pull/399)).
- For maintainers: the Evaluate on EDITO workflow evaluates the challengers of a branch and shows their scores on a test website ([#396](https://github.com/mercator-ocean/oceanbench/pull/396), [#399](https://github.com/mercator-ocean/oceanbench/pull/399)).
- [Data catalog](https://oceanbench.edito.eu/documentation/data-catalog/) of the public datasets on EDITO ([#384](https://github.com/mercator-ocean/oceanbench/pull/384)).

### Changed

- Evaluations are faster and need less memory. `oceanbench evaluate` keeps the mixed layer depths of the challenger in the temporary directory until it ends. Set `OCEANBENCH_MIXED_LAYER_DEPTH_REUSE=0` to turn this off ([#398](https://github.com/mercator-ocean/oceanbench/pull/398)).
- The mixed layer depth of the references is read from small public files instead of being computed in each evaluation ([#411](https://github.com/mercator-ocean/oceanbench/pull/411)).
- Use a new stage directory (`--stage-dir`) for 0.8.0. A directory made with 0.7.0 does not have the new observations and mixed layer depth files, and can hold the old HClimRep forecasts ([#381](https://github.com/mercator-ocean/oceanbench/pull/381), [#405](https://github.com/mercator-ocean/oceanbench/pull/405), [#411](https://github.com/mercator-ocean/oceanbench/pull/411)).
- Data that arrives damaged is downloaded again ([#398](https://github.com/mercator-ocean/oceanbench/pull/398)).
- Requires `pandas<3` and `boto3>=1.35` ([#398](https://github.com/mercator-ocean/oceanbench/pull/398)).

### Fixed

- Class IV leaves out faulty and repeated observations, with the new `observations2024-v4` store ([#405](https://github.com/mercator-ocean/oceanbench/pull/405)).
- Class IV compares potential temperature with potential temperature. Before, the observations were in situ temperature ([#400](https://github.com/mercator-ocean/oceanbench/pull/400)).
- Mixed layer depth uses the TEOS-10 potential density, and the reference is read at the depth levels of the challenger on every grid ([#356](https://github.com/mercator-ocean/oceanbench/pull/356)). Compare this score only between models with the same depth levels.
- A challenger with several depth levels nearest to the same reference level no longer stops the evaluation ([#411](https://github.com/mercator-ocean/oceanbench/pull/411)).
- Scoring several challengers in one Python session no longer mixes their references ([#406](https://github.com/mercator-ocean/oceanbench/pull/406)).

### Reports

- Official reports: `public/evaluation-reports/0.8.0/`

## 0.7.0 - 2026-11-18

**Scores:** unchanged vs 0.6.2. Incompatible change: the evaluation output changes from a report notebook to a scores file.

### Changed

- **Incompatible:** `oceanbench evaluate` and `oceanbench.evaluate_challenger` no longer generate and execute a notebook. They run the challenger file in process, print each score table and step timing, and write `{challenger}.{region}.scores.json`, one row per score. `--output-bucket` uploads that file, not a notebook. The Python and command line signatures are unchanged.
- The sample references in `assets/` are scores files converted from the 0.6.0 report notebooks. The example notebook is a tutorial on the GLONET 1 degree sample, which needs no credentials. It is also the website's [Get started evaluating your system](https://oceanbench.edito.eu/documentation/get-started/) page, rendered without executing it.
- The website only reads scores files. The report notebooks of versions 0.1.0 to 0.6.0 are converted to scores files, published next to them (`make convert-report-notebooks`), and are no longer rendered as pages, so their scores are unchanged. Every challenger links to its scores file, not to a report notebook. The notebooks stay in the bucket. The `/reports/<challenger>.<region>/` redirect pages are removed.

### Removed

- **Incompatible:** the `jupyter` and `papermill` dependencies. Install `jupyter` yourself to run the example notebook.

### Added

- The `boto3` and `jsonschema` dependencies, now required by every install.
- The scores file carries a `schema_version` (currently 1), and `oceanbench evaluate` validates it against a JSON Schema bundled with the library.
- **Your scores** row on the Scores page, which shows a local or public scores file next to the published scores, in the browser only. A file of a version without published scores is compared with the latest published scores that the changelog states unchanged in it, or with the version chosen in **Compare with**.
- **Lead days** selector on the Scores page: the key lead days, or all of them.

## 0.6.2 - 2026-10-29

**Scores:** unchanged vs 0.6.1. Data access, packaging and documentation only.
Not published on its own, its changes ship in 0.7.0.

### Changed

- Documentation is hosted on the OceanBench website, including the input-data conventions and
  offline-evaluation pages.

### Added

- `oceanbench.datasets.training` opens the GLORYS reanalysis from 1993 to 2019, at 1/12 degree and 1 degree ([#363](https://github.com/mercator-ocean/oceanbench/pull/363)).

### Reports

- Official reports: `public/evaluation-reports/0.6.0/` (unchanged)

## 0.6.1 - 2026-10-16

**Scores:** unchanged vs 0.6.0. Fixes, offline staging and documentation only.

### Changed

- `--stage-dir` or `OCEANBENCH_STAGE_DIR` on its own stages every dataset. `--stage` and `OCEANBENCH_STAGE` still select only some ([#361](https://github.com/mercator-ocean/oceanbench/pull/361)).
- OceanBench never deletes a stage folder given with `--stage-dir` or `OCEANBENCH_STAGE_DIR`. It only deletes its default temporary folder, after a successful `oceanbench evaluate` without `--keep-stage` ([#361](https://github.com/mercator-ocean/oceanbench/pull/361)).
- With staging on, `oceanbench evaluate` also copies the ocean mask into the stage directory ([#355](https://github.com/mercator-ocean/oceanbench/pull/355)).

### Fixed

- Class IV scoring against observations crashed with a `KeyError` on NumPy older than 2.2 ([#354](https://github.com/mercator-ocean/oceanbench/pull/354)).
- With `--stage` or `OCEANBENCH_STAGE` set, `--stage-dir ""` made a successful `oceanbench evaluate` without `--keep-stage` delete everything in the current directory. An empty `--stage-dir` now counts as unset ([#361](https://github.com/mercator-ocean/oceanbench/pull/361)).
- Staged observations are keyed by every forecast start date. In 0.6.0, two challengers with the same first and last start dates and lead days but different weeks in between shared one staged entry, so the second one was scored in Class IV against the observations of the first one's weeks. Observations staged with 0.6.0 are downloaded again once ([#361](https://github.com/mercator-ocean/oceanbench/pull/361)).
- `oceanbench.datasets.input.glo12_nowcasts()` and `ifs_forcings()` failed on a clean install because they needed s3fs. They now read the same stores over https ([#364](https://github.com/mercator-ocean/oceanbench/pull/364)).

### Added

- `oceanbench stage` command, which downloads the data a challenger evaluation needs, ocean mask included, without computing any score. It runs the challenger file like `oceanbench evaluate`, as `__main__` with the current directory importable. For a local challenger file, a later `oceanbench evaluate` with the same stage directory then needs no network ([#355](https://github.com/mercator-ocean/oceanbench/pull/355), [#361](https://github.com/mercator-ocean/oceanbench/pull/361)).
- [Run OceanBench offline](https://oceanbench.edito.eu/documentation/run-offline/) documentation page, for HPC compute nodes without internet access ([#355](https://github.com/mercator-ocean/oceanbench/pull/355)).
- [Units and time conventions of the input data](https://oceanbench.edito.eu/documentation/input-data-conventions/) documentation page for the IFS and GLO12 input datasets ([#357](https://github.com/mercator-ocean/oceanbench/pull/357)).
- Each evaluation prints how long each step takes ([#358](https://github.com/mercator-ocean/oceanbench/pull/358)).
- A run that waits more than 10 minutes for a stage lock logs a warning, once per lock, with the host and process ID that hold it ([#361](https://github.com/mercator-ocean/oceanbench/pull/361)).

### Reports

- Official reports: `public/evaluation-reports/0.6.0/` (unchanged)

## 0.6.0 - 2026-10-05

**Scores:** every table changes for every challenger (see Changed and Fixed).

### Challengers

- 2026-10-05: GLO12 persistence added: a baseline that repeats the GLO12 nowcast for every lead day ([#297](https://github.com/mercator-ocean/oceanbench/pull/297)).
- 2026-10-05: LangYa forecasts are read from corrected stores. In the old ones, every row north of 5°N sat one grid row too far south ([#339](https://github.com/mercator-ocean/oceanbench/pull/339)).

### Changed

- Class IV uses the rebuilt `observations2024-v2` store ([#316](https://github.com/mercator-ocean/oceanbench/pull/316)).
- Class IV scores the same observations for every challenger ([#329](https://github.com/mercator-ocean/oceanbench/pull/329)).
- Gridded scores use the same ocean mask for every challenger ([#333](https://github.com/mercator-ocean/oceanbench/pull/333)).

### Fixed

- Class IV, Lagrangian and geostrophic currents handle the dateline on global grids ([#332](https://github.com/mercator-ocean/oceanbench/pull/332)).
- LangYa sea level anomalies used only part of its grid ([#332](https://github.com/mercator-ocean/oceanbench/pull/332)).
- Class IV salinity is interpolated linearly between the two model levels around each observation, like the other variables, so observations in shallow water are no longer dropped ([#321](https://github.com/mercator-ocean/oceanbench/pull/321)).
- Class IV tables show missing challenger values instead of dropping them ([#329](https://github.com/mercator-ocean/oceanbench/pull/329)).
- Geostrophic currents exclude 5 degrees around the equator instead of 0.5 ([#334](https://github.com/mercator-ocean/oceanbench/pull/334)).
- Lagrangian deviation scores the last lead day ([#334](https://github.com/mercator-ocean/oceanbench/pull/334)).
- A failed remote download raises an error instead of returning missing values ([#318](https://github.com/mercator-ocean/oceanbench/pull/318)).
- Remote reads retry each failed request ([#335](https://github.com/mercator-ocean/oceanbench/pull/335)).

### Added

- `Observations` and `Missing` columns in the Class IV tables and a `Missing fraction` column in the gridded tables ([#321](https://github.com/mercator-ocean/oceanbench/pull/321), [#329](https://github.com/mercator-ocean/oceanbench/pull/329), [#333](https://github.com/mercator-ocean/oceanbench/pull/333)).
- Challenger functions take an optional list of first forecast days, to open only some weeks ([#303](https://github.com/mercator-ocean/oceanbench/pull/303)).
- `hclimrep` and `glo12_persistence` challenger functions, each with a 1 degree version ([#297](https://github.com/mercator-ocean/oceanbench/pull/297), [#319](https://github.com/mercator-ocean/oceanbench/pull/319)).

### Reports

- Official reports: `public/evaluation-reports/0.6.0/`

## 0.5.1 - 2026-09-07

**Scores:** unchanged vs 0.5.0. Data paths only.

### Challengers

- 2026-09-15: HClimRep added: a machine-learning model from AWI (WeatherGenerator fine-tuned on
  GLORYS) producing 10-day global ocean forecasts initialized from GLO12 nowcasts and ERA5 atmospheric fields. The `hclimrep` function ships in 0.6.0 ([#319](https://github.com/mercator-ocean/oceanbench/pull/319)).
- 2026-10-05: LangYa 0.5.0 reports re-published from the corrected stores, which the package reads from 0.6.0 ([#339](https://github.com/mercator-ocean/oceanbench/pull/339)).

### Changed

- Package, documentation, website and metadata now read OceanBench public datasets and report assets from the CloudFerro `oceanbench-bucket` instead of the previous EDITO MinIO project buckets ([#311](https://github.com/mercator-ocean/oceanbench/issues/311), [#313](https://github.com/mercator-ocean/oceanbench/pull/313)).

### Reports

- Official reports: `public/evaluation-reports/0.5.0/` (unchanged)

## 0.5.0 - 2026-08-13

**Scores:** grid-averaged scores change for the challengers whose grids do not land exactly on
the reference grid (GLO36v1, LangYa, WenHai, XiHe) vs 0.4.0. The reference grid is now snapped
onto the challenger grid before the difference is taken, so points that were previously
misaligned by a fraction of a grid cell are compared like for like. Challengers already on the
reference grid (GLONET, GLONET 1 degree) are unchanged, and the observation-based Class IV
scores (temperature, salinity, sea level anomaly and currents vs observations) are unchanged for
every challenger. See the
[evaluation methods documentation](https://oceanbench.readthedocs.io/en/latest/evaluation-methods.html).

### Changed

- Reference latitude and longitude coordinates are snapped to the challenger grid with a 1e-4 degree nearest-neighbour tolerance before grid-averaged RMSD is computed, instead of relying on exact coordinate equality ([#308](https://github.com/mercator-ocean/oceanbench/issues/308), [#305](https://github.com/mercator-ocean/oceanbench/issues/305)).
- Spatial alignment now raises an explicit error when it is ambiguous, or when fewer than 99.9% of the challenger grid points can be matched, instead of silently producing a misaligned comparison.
- Class IV vertical interpolation supports up to 128 depth levels instead of 64. The depth level count is no longer encoded in a fixed-width integer ([#307](https://github.com/mercator-ocean/oceanbench/issues/307)).

### Reports

- Official reports: `public/evaluation-reports/0.5.0/`

## 0.4.0 - 2026-07-07

**Scores:** every score computed against the gridded GLORYS/GLO12 reference changes for every
challenger vs 0.3.0. Grid-averaged RMSD (variables, mixed-layer depth, geostrophic currents)
now uses cos(latitude) area weighting, and Lagrangian trajectory seeds are drawn with the same
cos-latitude weighting, so scores reflect skill per unit ocean area rather than per grid cell.
The observation-based Class IV scores (temperature, salinity, sea level anomaly and currents vs
observations) are unchanged. See the
[evaluation methods documentation](https://oceanbench.readthedocs.io/en/latest/evaluation-methods.html).

### Changed

- Grid-averaged RMSD (variables, mixed-layer depth and geostrophic currents, against both GLORYS and GLO12) now uses cos-latitude area weighting instead of an unweighted lat/lon mean.
- Lagrangian trajectory seed points are drawn with cos-latitude area probabilities.

### Reports

- Official reports: `public/evaluation-reports/0.4.0/`

## 0.3.0 - 2026-07-07

**Scores:** global sea-level-anomaly scores change for every challenger vs 0.2.1. Global SSH
is now converted to SLA using the GLO12 mean dynamic topography instead of the GLORYS MDT,
matching the GLO12 datum the global challengers are initialised on and correcting the
overestimated SLA reported in [#293](https://github.com/mercator-ocean/oceanbench/issues/293).
IBI SLA and all other scores are unchanged.

### Changed

- Global SSH to SLA conversion now uses the GLO12 mean dynamic topography (GLO-MFC_001_024) paired with the GLO12 datum shift, replacing the GLORYS MDT ([#295](https://github.com/mercator-ocean/oceanbench/issues/295)).

### Reports

- Official reports: `public/evaluation-reports/0.3.0/`

## 0.2.1 - 2026-06-16

**Scores:** GLO12, GLONET, XiHe and WenHai change vs 0.2.0. The GLONET, XiHe and WenHai
forecasts were recomputed with updated GLO12 nowcast initial conditions and IFS atmospheric
forcings (WenHai substantially, correcting the surface forcing in #269, and GLONET and XiHe
slightly). GLO12 now uses the full GLO12 operational forecast (50 depth levels). Methodology
is unchanged from 0.2.0.

### Challengers

- 2026-06-30: WenHai forecasts recomputed to mask initial-condition land as NaN, fixing the spurious minimum-value points from the land-sea mask mismatch ([#294](https://github.com/mercator-ocean/oceanbench/issues/294)).
- 2026-06-23: LangYa added: a machine-learning model from IOCAS producing 7-day global ocean forecasts initialized from GLO12 nowcasts and IFS atmospheric forcings.
- 2026-06-16: GLONET, XiHe and WenHai forecasts recomputed with updated GLO12 nowcasts and IFS atmospheric forcings. For WenHai this resolves the surface-forcing issue reported in [#269](https://github.com/mercator-ocean/oceanbench/issues/269): the model is now forced with net shortwave radiation, replacing the previously corrupted shortwave input that had inflated its error.
- 2026-06-16: GLO12 now reads the full GLO12 operational forecast (50 depth levels), replacing the previous reduced-depth product.

### Changed

- Updated the GLO12, GLONET, XiHe and WenHai challenger dataset sources to the new forecasts.

### Reports

- Official reports: `public/evaluation-reports/0.2.1/`

## 0.2.0 - 2026-06-15

**Scores:** change vs 0.1.4. The 600 m mixed-layer-depth cap and the one-day Class IV
observation realignment change computed scores. 1-degree challenger scores added.

### Added

- 1-degree evaluation track with 1-degree challenger and reference datasets (`glo12_1_degree`, `glonet_1_degree`, `wenhai_1_degree`, `xihe_1_degree`).
- Weekly GLO12 nowcast and IFS forcing input datasets covering 2023-2025, exposed via `oceanbench.datasets.input`. See the [input datasets documentation](https://oceanbench.readthedocs.io/en/latest/input-datasets-for-oceanbench-challenger-evaluation.html).
- Historical version selector on the scores website, with report discovery driven by a published version index.

### Changed

- Optimized Class IV model interpolation by materializing each forecast first-day block once, with an opt-in fast path enabled by `OCEANBENCH_CLASS4_FAST_INTERPOLATION`.

### Fixed

- Aligned Class IV observations with forecast lead days, correcting a one-day offset in observation-to-lead-day matching.
- Capped native-grid mixed layer depth at 600 m and added a fallback to the deepest valid level when the density threshold is never crossed (previously the surface depth was returned).

### Reports

- Official reports: `public/evaluation-reports/0.2.0/`

## 0.1.4 - 2026-05-20

**Scores:** Class IV scores change vs 0.1.3. Observations in overlapping forecast windows
are now preserved for every matching forecast. Other scores unchanged.

### Fixed

- Fixed Class IV observation staging so observations in overlapping forecast windows are preserved for each matching forecast.
- Prevented Class IV observation evaluations from reusing overlap-unsafe staged cache.
- Fixed website report discovery tests so expected report URLs use the shared report version configuration.

### Reports

- Official reports: `public/evaluation-reports/0.1.4/`

## 0.1.3 - 2026-05-13

**Scores:** unchanged. Local lagrangian staging correctness fix.

### Fixed

- Fixed lagrangian local staging so cached surface-current inputs are keyed by the evaluated horizontal domain.
- Prevented global and regional lagrangian evaluations from reusing each other's staged cache.

### Reports

- Official reports: `public/evaluation-reports/0.1.3/`

## 0.1.2 - 2026-05-12

**Scores:** unchanged. Local reference staging correctness fix.

### Fixed

- Fixed local staging of 1/12-degree GLORYS and GLO12 references so cached reference datasets are keyed by challenger depth grid.
- Prevented derived lagrangian reference caches from mixing reference cache variants.

### Reports

- Official reports: `public/evaluation-reports/0.1.2/`

## 0.1.1 - 2026-05-06

**Scores:** IBI regional scores added. Global scores unchanged.

### Added

- Regional evaluation support.
- IBI benchmark region support.
- Region-aware report generation and website display.
- Official global and IBI benchmark report storage under `public/evaluation-reports/0.1.1/`.

### Changed

- Evaluation report filenames now include the evaluated region: `{challenger}.{region}.report.ipynb`.

### Reports

- Official reports: `public/evaluation-reports/0.1.1/`

## 0.1.0 - 2026-05-06

**Scores:** initial global benchmark.

### Added

- Interactive OceanBench website based on generated evaluation notebooks.
- Class IV observation validation support.
- Local staging and remote retry support for large evaluations.
- Official global benchmark report storage under `public/evaluation-reports/0.1.0/`.

### Changed

- Evaluation reports are generated as notebooks and parsed by the website to populate benchmark score tables.

### Reports

- Official reports: `public/evaluation-reports/0.1.0/`
