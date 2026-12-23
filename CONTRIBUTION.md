<!--
SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# Report an issue or propose an evolution

Feel free to open an issue to discuss a particular change or evolution; however, please be advised that we may not be able to respond to your request or may decline it.

# Contribute

All submissions, including submissions by project members, require review.

## REUSE and licensing

This repository follows the [REUSE software](https://reuse.software) recommendations.
By contributing, you acknowledge that Mercator Ocean International is the copyright holder of all files, and that files are published under the [EUPL-1.2](https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12) license.

## Developer Certificate of Origin and sign off agreement

This repository uses the [Developer Certificate of Origin from the Linux Foundation](https://developercertificate.org/).
Commit signoff is required.
Before signing off on a commit, you should ensure that your commit is in compliance with the rules and licensing governing the repository.
For commits made via the Git command line interface, you must sign off on the commit using the `--signoff` option. For more information, see the [Git documentation](https://git-scm.com/docs/git-commit).

## Git workflow

This repository relies on a git workflow using rebase on the `main` branch, to keep a linear commit history.
Please rebase your branches on `main` and squash your commit into a single one.
Always review the code yourself before opening pull requests, and check they are compliant with the [development guidelines](#development-guidelines-and-conventions).

More info:

- [A Git Workflow Using Rebase](https://medium.com/singlestone/a-git-workflow-using-rebase-1b1210de83e5)
- [Merging vs. rebasing](https://www.atlassian.com/git/tutorials/merging-vs-rebasing)
- [Official Git rebase documentation](https://git-scm.com/book/en/v2/Git-Branching-Rebasing)

## Reproducibility and automation

We use the Micromamba virtual environment manager.
We aim to automate as much as possible.
Check out the [Makefile](Makefile) and CI/Actions to discover what is done automatically and what you can do manually in this project.

## Library life cycle

The main objective of the library is to evaluate challengers with `oceanbench evaluate`, which writes one scores file per challenger and region.
On each new version release, the participating models are re-evaluated.
The OceanBench maintainers store the versioned evaluation results of all participating models on [EDITO](https://datalab.dive.edito.eu/my-files/oceanbench-bucket/public/evaluation-reports/).

The library source code is under the `oceanbench` directory:

```sh
└── oceanbench/
    ├── core
    │   ├── ...
    │   ├── metrics.py
    │   ├── mixed_layer_depth.py
    │   ├── references
    │   │   └── ...
    │   ├── rmsd.py
    │   └── version.py
    ├── cli.py # CLI API
    ├── datasets
    │   ├── ...
    │   ├── challenger.py # Python API to open challenger datasets
    │   ├── input.py # Python API to open input datasets
    │   └── reference.py # Python API to open reference datasets
    ├── __init__.py # Python main API
    └── metrics.py # Python metrics API
```

All core/domain related code is in the `core` subdirectory, while all API/interface related code is outside it, starting at the root for the main CLI and Python APIs.

### Version management

We are using semantic versioning X.Y.Z → MAJOR.MINOR.PATCH → for example 1.0.2. We follow the SEMVER principles:

>Given a version number MAJOR.MINOR.PATCH, increment the:
>
>- MAJOR version when you make incompatible API changes
>- MINOR version when you add functionality in a backward compatible manner
>- PATCH version when you make backward compatible bug fixes
>
>Additional labels for pre-release and build metadata are available as extensions to the MAJOR.MINOR.PATCH format.

Using this version management, it is possible to publish a new release with one of the following command:
```sh
make release-major
make release-minor
make release-patch
```

## Website life cycle

The website source code is under the `website` directory.
The `main` branch is automatically deployed to the OceanBench website.
The website pulls its branch and rebuilds every 5 minutes, so a merge shows within about 7 minutes.
The "Update website" workflow fails when the website does not serve the latest commit, whose hash is in `/commit.txt`.
To deploy or update a branch on EDITO, run the "Update website" GitHub workflow on it, or `make deploy-website-on-edito` (creating a service needs `EDITO_ACCESS_TOKEN` or `EDITO_OFFLINE_TOKEN`).
The website displays the scores files of each version stored on [EDITO](https://datalab.dive.edito.eu/my-files/oceanbench-bucket/public/evaluation-reports/), Versions 0.1.0 to 0.6.0 were published as report notebooks and were converted to scores files with `make convert-report-notebooks OUTPUT_DIRECTORY=<directory> CONVERT_ARGUMENTS=--upload`, which needs the S3 variables of the bucket.

### Ocean viewer

The page is in `website/viewer`. It is plain JavaScript without a build step, and `website/viewer/vendor` holds fixed copies of the libraries.
It reads four kinds of files: the match-ups (observations and forecast errors, for one date), the forecast maps (for one date), the yearly files, and the position files.
The forecast maps are those of the surface. `DEEP_MODELS` in `website/viewer/variables.js` lists the models that also have temperature and salinity maps at one model level in each layer down to 600 m, and `DEEP_MAPS` gives these levels.
The yearly files and the position files are built from the match-ups, from the `website` directory:

```sh
python build_viewer_data.py <match-ups directory> <output directory>
```

When the observations get a new version, the same command makes the match-ups again, without a new evaluation, and compares the result with the new scores files:

```sh
python build_viewer_data.py <match-ups directory> <output directory> --observations <address of the daily stores> --scores <scores files directory>
```

A year needs less than 18 GB of memory with the default of two processes. More processes are faster and need more.

It writes the new match-ups in the `matchups` folder of the output, lists each score that differs, and ends with an error if there is one.

For each variable, depth layer, forecast day, 5 degree cell and start date, the yearly files hold the number of observations, the sum of the errors and the sum of the squared errors.
Each model is scored on all the observations where it has a value, as in the published scores, and two models are compared on the observations they share.
`catalog.json` holds the areas of the page and the version of the observations, copied from the match-ups.
The areas are in `website/helpers/ocean_areas.py`. Every ocean cell belongs to exactly one of them.
`website/viewer/statistics.js` computes from these sums everything the page shows over one year or a part of it in whole weeks.
The position files, in the `positions` folder of the output, hold the place, the instrument and the errors of each observation, sorted by 5 degree cell and start date. The page reads from them only the cells under the edge of a drawn area, and takes the cells inside from the yearly files.
`instruments.bin`, beside them, lists the instruments in each cell at each start date, to count the floats and drifters behind a number. An average of currents without a known drifter is not counted.
`website/viewer/read.js` reads and unpacks the files in a worker, so that the page keeps answering meanwhile.
`website/viewer/score-links.js` gives the score table its links to the viewer. A score gets a link only when the viewer shows the same number.

## Development guidelines and conventions

The development has no hard-defined code style, but we aims at following some principles, whoever/whatever produces the code:

1. Name files, variables, constants, modules, functions, etc. with complete human-readable words.
Do not use acronyms, abbreviations, or abstract names if it can be avoided.
2. Keep the code functional (like in functional programming) as much as Python allows you. It starts by never mutating variables, writing functions, and splitting big functions into well named smaller functions.
3. Only use docstrings to document API functions.
Other inline comments that restate the code should be useless if you name everything well, and will be outdated soon anyway.
4. No need to abuse of architecture paradigms such as generic classes and heritage.
Just write functions that make sense to the maintainers and for the future developers.
5. For Python code, prefix with `_` the name of the functions only used in the file.
6. For Python code related to metrics computation, delegate everything (as much as possible) to `xarray` (that will distribute computation over `dask` automatically under the hood).
That starts by favoring dataset/matrix computations over using conditions, loops and mappings. If you use `if` and `for` statements for example, that is symptomatic and can have huge performance consequences.

## Development environment

Create a conda environment:

```sh
make create-environment
```

After any implementation:

- add tests/documentation for new functionality if relevant

- add necessary modules to "pyproject.toml" in the [tool.poetry.dependencies] section

- run pre-commit before committing:

``` sh
pre-commit run --all-files
```

or

```sh
make check-format
```

- run tests

## Tests

### Run tests on Linux

Create a test conda environment:

```sh
make create-test-environment
```

Then activate this test environment:

```sh
conda activate oceanbench_test
```

Export credentials to local variables (if you don't use `moi`, simply put your own credentials):

```sh
export COPERNICUSMARINE_SERVICE_USERNAME=$(moi read-secret --name COPERNICUSMARINE_SERVICE_USERNAME)
export COPERNICUSMARINE_SERVICE_PASSWORD=$(moi read-secret --name COPERNICUSMARINE_SERVICE_PASSWORD)
```

Finally, run the tests:

```sh
make run-tests
```

It evaluates and compares every sample, then runs the unit tests and the dataset doctests.
To evaluate and compare a single sample, as the CI does:

```sh
make evaluate-sample SAMPLE=assets/glonet_sample.py
make compare-sample SAMPLE=assets/glonet_sample.py
```

The unit tests alone run with `pytest tests -n 8`.
