# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

PROJECT_NAME = oceanbench

ENVIRONMENT_NAME = ${PROJECT_NAME}
ENVIRONMENT_FILE_NAME = conda_environment.yaml
TEST_ENVIRONMENT_NAME ?= ${PROJECT_NAME}_test
TEST_ENVIRONMENT_FILE_NAME = conda_environment_test.yaml
.ONESHELL:
.SHELLFLAGS = -ec
SHELL := /bin/bash

MICROMAMBA_ACTIVATE=eval "$$(micromamba shell hook --shell=bash)" && micromamba activate
ACTIVATE_ENVIRONMENT=${MICROMAMBA_ACTIVATE} ${SELECTED_ENVIRONMENT_NAME}

_create-update-environment:
	export CONDARC=.condarc
	export PIP_CONFIG_FILE=pip.conf
	(micromamba env update --file ${SELECTED_ENVIRONMENT_FILE_NAME} --name ${SELECTED_ENVIRONMENT_NAME} \
		|| micromamba update --file ${SELECTED_ENVIRONMENT_FILE_NAME} --name ${SELECTED_ENVIRONMENT_NAME} \
		|| micromamba env create --file ${SELECTED_ENVIRONMENT_FILE_NAME} --name ${SELECTED_ENVIRONMENT_NAME})

create-environment: SELECTED_ENVIRONMENT_NAME = ${ENVIRONMENT_NAME}
create-environment: SELECTED_ENVIRONMENT_FILE_NAME = ${ENVIRONMENT_FILE_NAME}
create-environment: _create-update-environment
	micromamba run --name ${ENVIRONMENT_NAME} poetry install
	./helper_scripts/install-quarto.sh

create-test-environment: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
create-test-environment: SELECTED_ENVIRONMENT_FILE_NAME = ${TEST_ENVIRONMENT_FILE_NAME}
create-test-environment: _create-update-environment

check-format: SELECTED_ENVIRONMENT_NAME = ${ENVIRONMENT_NAME}
check-format:
	${ACTIVATE_ENVIRONMENT}
	pre-commit install
	pre-commit run --all-files --show-diff-on-failure

reuse-annotate: SELECTED_ENVIRONMENT_NAME = ${ENVIRONMENT_NAME}
reuse-annotate:
	${ACTIVATE_ENVIRONMENT}
	reuse annotate --year 2025 --copyright "Mercator Ocean International <https://www.mercator-ocean.eu/>" --license EUPL-1.2 --recursive . --skip-unrecognised
	reuse download --all

install-package: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
install-package:
	${ACTIVATE_ENVIRONMENT}
	poetry install

SAMPLE_FILES := $(wildcard assets/*_sample.py)
IBI_SAMPLE_FILE := assets/glonet_sample.py
IBI_SCORES := glonet_sample.ibi.scores.json

evaluate-challenger: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
evaluate-challenger:
	${ACTIVATE_ENVIRONMENT}
	$(MAKE) install-package
	oceanbench evaluate $(CHALLENGER_PYTHON_FILE_PATH)

evaluate-sample: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
evaluate-sample:
	${ACTIVATE_ENVIRONMENT}
	oceanbench evaluate --max-workers 1 $(SAMPLE)

evaluate-ibi-region: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
evaluate-ibi-region:
	${ACTIVATE_ENVIRONMENT}
	oceanbench evaluate ${IBI_SAMPLE_FILE} --region ibi

compare-sample: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
compare-sample:
	${ACTIVATE_ENVIRONMENT}
	name=$$(basename $(SAMPLE) .py); \
	python tests/compare_scores.py assets/$$name.global.scores.json $$name.global.scores.json

compare-ibi: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
compare-ibi:
	${ACTIVATE_ENVIRONMENT}
	python tests/compare_scores.py assets/$(IBI_SCORES) $(IBI_SCORES)

doctest: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
doctest:
	${ACTIVATE_ENVIRONMENT}
	poetry run pytest --doctest-modules oceanbench/datasets/*

run-tests: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
run-tests:
	${ACTIVATE_ENVIRONMENT}
	$(MAKE) install-package
	for sample in $(SAMPLE_FILES); do
		$(MAKE) evaluate-sample SAMPLE=$$sample
		$(MAKE) compare-sample SAMPLE=$$sample
	done
	$(MAKE) evaluate-ibi-region
	$(MAKE) compare-ibi
	poetry run pytest tests -n 8
	$(MAKE) doctest

_release: SELECTED_ENVIRONMENT_NAME = ${ENVIRONMENT_NAME}
_release:
	${ACTIVATE_ENVIRONMENT}
	BUMP_TYPE=${BUMP_TYPE} ./release.sh

release-patch: BUMP_TYPE = patch
release-patch: _release

release-minor: BUMP_TYPE = minor
release-minor: _release

release-major: BUMP_TYPE = major
release-major: _release

convert-report-notebooks: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
convert-report-notebooks:
	${ACTIVATE_ENVIRONMENT}
	python helper_scripts/convert_report_notebooks.py --output-directory ${OUTPUT_DIRECTORY} ${CONVERT_ARGUMENTS}

execute-example-notebook: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
execute-example-notebook:
	${ACTIVATE_ENVIRONMENT}
	python helper_scripts/execute_example_notebook.py refresh

check-example-notebook: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
check-example-notebook:
	${ACTIVATE_ENVIRONMENT}
	python helper_scripts/execute_example_notebook.py check

deploy-website-locally:
	cd website && python download_scores.py && python generate_pages.py
	quarto preview website

deploy-website-on-edito:
	./edito/deploy-website.sh

NRT_WEBSITE_BRANCH := $(or $(NRT_WEBSITE_BRANCH),272-2-nrt-for-demo)
NRT_WEBSITE_SERVICE_NAME := oceanbench-nrt-demo
NRT_WEBSITE_MEMORY_LIMIT := 10Gi
NRT_WEBSITE_HEALTH_CHECK_ATTEMPTS := 240

deploy-nrt-website-on-edito:
	BRANCH=$(NRT_WEBSITE_BRANCH) \
	SERVICE_BRANCH=$${SERVICE_BRANCH:-$$(git branch --show-current)} \
	MAIN_SERVICE_NAME=$(NRT_WEBSITE_SERVICE_NAME) \
	MEMORY_LIMIT=$(NRT_WEBSITE_MEMORY_LIMIT) \
	HEALTH_CHECK_ATTEMPTS=$(NRT_WEBSITE_HEALTH_CHECK_ATTEMPTS) \
	$(MAKE) deploy-website-on-edito

update-edito-catalog: SELECTED_ENVIRONMENT_NAME = ${ENVIRONMENT_NAME}
update-edito-catalog:
	${ACTIVATE_ENVIRONMENT}
	python edito/catalog/update_catalog.py $(if ${CATALOG_OUTPUT_DIRECTORY},--output-directory ${CATALOG_OUTPUT_DIRECTORY},)

EDITO_LAUNCH = python edito/process/launch.py

edito-output-prefix: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
edito-output-prefix:
	${ACTIVATE_ENVIRONMENT}
	prefix=$$(${EDITO_LAUNCH} output-prefix --action "$$ACTION" --branch "$$BRANCH" --run-id "$$RUN_ID" --run "$$RUN")
	echo "Output prefix: $$prefix"
	echo "output_prefix=$$prefix" >> "$${GITHUB_OUTPUT:-/dev/null}"

evaluate-on-edito: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
evaluate-on-edito:
	${ACTIVATE_ENVIRONMENT}
	${EDITO_LAUNCH} button --action "$$ACTION" --output-prefix "$$OUTPUT_PREFIX" \
		--challengers "$$CHALLENGER" --shards "$${SHARDS:-auto}" --scope "$$SCOPE" \
		--evaluation-region "$${REGION:-global}" \
		--run-id "$$RUN_ID" \
		--max-runtime-hours "$$MAX_RUNTIME_HOURS" \
		$${MIXED_LAYER_DEPTH_STORE+--mixed-layer-depth-store "$$MIXED_LAYER_DEPTH_STORE"} \
		--repository "$$REPOSITORY" --branch "$$BRANCH" --commit "$$COMMIT" \
		--main-scores "$${MAIN_SCORES:-false}"

watch-edito-evaluation: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
watch-edito-evaluation:
	${ACTIVATE_ENVIRONMENT}
	${EDITO_LAUNCH} watch --output-prefix "$$OUTPUT_PREFIX" --for-minutes 320 --part "$${PART:-1}" --parts 3 \
		--deadline-hours "$$DEADLINE_HOURS"

delete-cancelled-edito-evaluation: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
delete-cancelled-edito-evaluation:
	${ACTIVATE_ENVIRONMENT}
	${EDITO_LAUNCH} cleanup --cancelled --output-prefix "$$OUTPUT_PREFIX" --run-id "$$RUN_ID"

OBSERVATIONS_ENVIRONMENT = /tmp/oceanbench-observations

score-live-forecasts: SELECTED_ENVIRONMENT_NAME = ${TEST_ENVIRONMENT_NAME}
score-live-forecasts:
	${ACTIVATE_ENVIRONMENT}
	LAST_OBSERVED_DAY="$$(printf '%s\n' "$$(date --date "$$FORECAST_DATE + 10 days" +%F)" "$$(date --date yesterday +%F)" | sort | head -1)"
	python -m venv --system-site-packages ${OBSERVATIONS_ENVIRONMENT}
	${OBSERVATIONS_ENVIRONMENT}/bin/pip install s3fs==2025.2.0
	${OBSERVATIONS_ENVIRONMENT}/bin/python helper_scripts/observations2024_v2/build_observations.py \
		--start "$$(date --date "$$FORECAST_DATE + 1 day" +%F)" --end "$$LAST_OBSERVED_DAY" \
		--target "s3://oceanbench-bucket/$$OUTPUT_PREFIX/runs/$$RUN_ID/observations" --workers 2 \
		--obs-basis-version "$${FORECAST_DATE%%-*}-v4.0.0" --near-real-time-sla --allow-missing-in-situ --allow-missing-sla
	python edito/process/live.py --forecast-date "$$FORECAST_DATE" --models "$$MODELS" --run-id "$$RUN_ID" \
		--observations-store "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/$$OUTPUT_PREFIX/runs/$$RUN_ID/observations" \
		--last-observed-day "$$LAST_OBSERVED_DAY" --output-prefix "$$OUTPUT_PREFIX" --repository "$$REPOSITORY" --branch "$$BRANCH" --commit "$$COMMIT"
