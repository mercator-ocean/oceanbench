#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

set -euo pipefail

readonly API_URL="https://datalab.dive.edito.eu/api"
readonly CATALOG_ID="data-visualization"
readonly PACKAGE_NAME="static-pages"
readonly PACKAGE_VERSION="1.3.3"
readonly BUILD_SCRIPT_PATH="website/build-website.sh"
readonly MAIN_BRANCH="main"
readonly MAIN_SERVICE_NAME="${MAIN_SERVICE_NAME:-oceanbench}"
readonly ONYXIA_PROJECT="${ONYXIA_PROJECT:-project-oceanbench}"
readonly ONYXIA_REGION="WAW3-1"
readonly TOKEN_URL="https://auth.dive.edito.eu/auth/realms/datalab/protocol/openid-connect/token"
readonly TOKEN_CLIENT_ID="edito"
readonly UPDATE_TIMEOUT_SECONDS=30
readonly CURL_TIMEOUT_EXIT_CODE=28
readonly HEALTH_CHECK_ATTEMPTS="${HEALTH_CHECK_ATTEMPTS:-60}"
readonly HEALTH_CHECK_INTERVAL_SECONDS=10
readonly SERVICE_NAME_MAXIMUM_LENGTH=40
readonly NAME_HASH_LENGTH=6
readonly DELETE_WAIT_ATTEMPTS=18

readonly BRANCH="${BRANCH:-$(git branch --show-current)}"
readonly SERVICE_BRANCH="${SERVICE_BRANCH:-${BRANCH}}"
readonly GIT_REPOSITORY="${GIT_REPOSITORY:-https://github.com/mercator-ocean/oceanbench.git}"
readonly GIT_TOKEN="${GIT_TOKEN:-}"
readonly EDITO_ACCESS_TOKEN="${EDITO_ACCESS_TOKEN:-}"
readonly EDITO_OFFLINE_TOKEN="${EDITO_OFFLINE_TOKEN:-}"
readonly EXPECTED_CONTENT="${EXPECTED_CONTENT:-OceanBench}"
readonly CPU_REQUEST="${CPU_REQUEST:-1000m}"
readonly MEMORY_REQUEST="${MEMORY_REQUEST:-1Gi}"
readonly CPU_LIMIT="${CPU_LIMIT:-8000m}"
readonly MEMORY_LIMIT="${MEMORY_LIMIT:-32Gi}"
readonly REPORTS_PREFIX="${REPORTS_PREFIX:-}"
readonly DEFAULT_REPORTS_PREFIX="public/evaluation-reports"
previous_build=""

branch_service_name() {
  local name hash
  name="$(echo "${MAIN_SERVICE_NAME}-${SERVICE_BRANCH}" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9\n' '-')"
  if [ "${#name}" -le "${SERVICE_NAME_MAXIMUM_LENGTH}" ]; then
    echo "${name}" | sed 's/-*$//'
    return
  fi
  hash="$(printf '%s' "${SERVICE_BRANCH}" | sha1sum | cut -c1-"${NAME_HASH_LENGTH}")"
  echo "$(echo "${name}" | cut -c1-"$((SERVICE_NAME_MAXIMUM_LENGTH - NAME_HASH_LENGTH - 1))" | sed 's/-*$//')-${hash}"
}

default_service_name() {
  case "${SERVICE_BRANCH}" in
  "${MAIN_BRANCH}") echo "${MAIN_SERVICE_NAME}" ;;
  *) branch_service_name ;;
  esac
}

readonly SERVICE_NAME="${SERVICE_NAME:-$(default_service_name)}"
readonly SERVICE_HOSTNAME="${SERVICE_NAME}.lab.dive.edito.eu"
readonly SERVICE_URL="https://${SERVICE_HOSTNAME}"

access_token_from_offline_token() {
  curl -fsS -X POST "${TOKEN_URL}" \
    -H "Content-Type: application/x-www-form-urlencoded" \
    -d "client_id=${TOKEN_CLIENT_ID}" \
    -d "grant_type=refresh_token" \
    --data-urlencode "refresh_token=${EDITO_OFFLINE_TOKEN}" \
    -d "scope=openid" |
    jq -r '.access_token'
}

mask() {
  if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
    echo "::add-mask::$1" >&2
  fi
}

access_token() {
  case "${EDITO_ACCESS_TOKEN}:${EDITO_OFFLINE_TOKEN}" in
  ":")
    echo "Service ${SERVICE_NAME} does not exist: set EDITO_ACCESS_TOKEN or EDITO_OFFLINE_TOKEN to create it" >&2
    return 1
    ;;
  ":"*) access_token_from_offline_token ;;
  *) echo "${EDITO_ACCESS_TOKEN}" ;;
  esac
}

onyxia_api() {
  local method="$1" path="$2" token="$3"
  shift 3
  curl --fail-with-body -sS -X "${method}" "${API_URL}${path}" \
    -H "Authorization: Bearer ${token}" \
    -H "ONYXIA-PROJECT: ${ONYXIA_PROJECT}" \
    -H "ONYXIA-REGION: ${ONYXIA_REGION}" \
    "$@"
}

launch_request_body() {
  jq -n \
    --arg catalogId "${CATALOG_ID}" \
    --arg packageName "${PACKAGE_NAME}" \
    --arg packageVersion "${PACKAGE_VERSION}" \
    --arg name "${SERVICE_NAME}" \
    --arg friendlyName "OceanBench ${BRANCH}" \
    --arg repository "${GIT_REPOSITORY}" \
    --arg branch "${BRANCH}" \
    --arg token "${GIT_TOKEN}" \
    --arg hostname "${SERVICE_HOSTNAME}" \
    --arg buildScriptPath "${BUILD_SCRIPT_PATH}" \
    --arg cpuRequest "${CPU_REQUEST}" \
    --arg memoryRequest "${MEMORY_REQUEST}" \
    --arg cpuLimit "${CPU_LIMIT}" \
    --arg memoryLimit "${MEMORY_LIMIT}" \
    --arg reportsPrefix "${REPORTS_PREFIX}" \
    '{
            catalogId: $catalogId,
            packageName: $packageName,
            packageVersion: $packageVersion,
            name: $name,
            friendlyName: $friendlyName,
            share: true,
            options: {
                resources: {requests: {cpu: $cpuRequest, memory: $memoryRequest}, limits: {cpu: $cpuLimit, memory: $memoryLimit}},
                git: {enabled: true, cache: "0", token: $token, repository: $repository, branch: $branch},
                website: {source: ""},
                automated_update: {enabled: true},
                ingress: {enabled: true, hostname: $hostname},
                environment_variables: (if $reportsPrefix == "" then [] else [{name: "OCEANBENCH_REPORTS_PREFIX", value: $reportsPrefix}] end),
                build: {scriptPath: $buildScriptPath, args: ""},
                catalogType: "Service"
            },
            dryRun: false
        }'
}

launch_service() {
  onyxia_api PUT /my-lab/app "$1" -H "Content-Type: application/json" -d "$(launch_request_body)" >/dev/null ||
    { echo "Creating ${SERVICE_NAME} failed" >&2 && return 1; }
}

edito_token() {
  local token
  token="$(access_token)"
  mask "${token}"
  echo "${token}"
}

create_service() {
  local token
  token="$(edito_token)"
  echo "Creating ${SERVICE_NAME} on branch ${BRANCH}"
  launch_service "${token}"
}

served_reports_prefix() {
  curl -fsS --max-time 10 "${SERVICE_URL}/reports-prefix.txt" 2>/dev/null || true
}

is_main_site() {
  [ "${SERVICE_NAME}" = "${MAIN_SERVICE_NAME}" ] || [ "${SERVICE_BRANCH}" = "${MAIN_BRANCH}" ] ||
    [ "${BRANCH}" = "${MAIN_BRANCH}" ]
}

refuse_a_reports_prefix_on_the_main_site() {
  if [ -n "${REPORTS_PREFIX}" ] && is_main_site; then
    echo "Refused: the main site ${SERVICE_NAME} reads the production scores, not ${REPORTS_PREFIX}" >&2
    exit 1
  fi
}

site_must_be_recreated() {
  if is_main_site; then
    return 1
  fi
  if [ -z "$1" ]; then
    [ -n "${REPORTS_PREFIX}" ]
    return
  fi
  [ "$1" != "${REPORTS_PREFIX:-${DEFAULT_REPORTS_PREFIX}}" ]
}

delete_service() {
  local token attempt
  token="$(edito_token)"
  echo "Deleting ${SERVICE_NAME}: it reads its scores from another prefix than ${REPORTS_PREFIX:-${DEFAULT_REPORTS_PREFIX}}"
  onyxia_api DELETE "/my-lab/app?path=${SERVICE_NAME}" "${token}" >/dev/null
  for attempt in $(seq 1 "${DELETE_WAIT_ATTEMPTS}"); do
    if ! curl -fsS --max-time 10 "${SERVICE_URL}/" >/dev/null 2>&1; then
      return 0
    fi
    echo "Attempt ${attempt}/${DELETE_WAIT_ATTEMPTS}: ${SERVICE_URL} still answers"
    sleep "${HEALTH_CHECK_INTERVAL_SECONDS}"
  done
  echo "${SERVICE_URL} still answers after its deletion" >&2
  return 1
}

update_service() {
  local exit_code=0 error_text
  error_text="$(curl -fsS --max-time "${UPDATE_TIMEOUT_SECONDS}" "${SERVICE_URL}/update" 2>&1 >/dev/null)" || exit_code=$?
  case "${exit_code}" in
  0) return 0 ;;
  "${CURL_TIMEOUT_EXIT_CODE}")
    echo "${SERVICE_URL}/update gave no answer within ${UPDATE_TIMEOUT_SECONDS} s, as usual while the site rebuilds"
    return 0
    ;;
  *)
    echo "${error_text}" >&2
    return 1
    ;;
  esac
}

served_build() {
  curl -fsS --max-time 10 "${SERVICE_URL}/built-at.txt" 2>/dev/null || true
}

service_exists() {
  local token
  serves_expected_content && return 0
  token="$(access_token 2>/dev/null)" || return 1
  mask "${token}"
  onyxia_api GET "/my-lab/app?serviceId=${SERVICE_NAME}" "${token}" >/dev/null 2>&1
}

create_or_update_service() {
  if serves_expected_content && site_must_be_recreated "$(served_reports_prefix)"; then
    delete_service
    create_service
    return
  fi
  if ! service_exists; then
    create_service
    return
  fi
  previous_build="$(served_build)"
  if update_service; then
    echo "Updated existing ${SERVICE_NAME}"
  elif [ -z "${previous_build}" ] && ! is_main_site; then
    echo "${SERVICE_NAME} exists but serves no build: installing it again"
    create_service
  else
    echo "The rebuild call of ${SERVICE_NAME} failed: the health check tells whether it rebuilt" >&2
  fi
}

serves_expected_content() {
  local page
  page="$(curl -fsS --max-time 10 "${SERVICE_URL}/" 2>/dev/null)" && grep -qF -- "${EXPECTED_CONTENT}" <<<"${page}"
}

serves_a_new_build() {
  local build
  build="$(served_build)"
  [ -n "${build}" ] && [ "${build}" != "${previous_build}" ] && serves_expected_content
}

wait_until_healthy() {
  local attempt
  for attempt in $(seq 1 "${HEALTH_CHECK_ATTEMPTS}"); do
    if serves_a_new_build; then
      echo "Healthy: ${SERVICE_URL} serves a new build of branch ${BRANCH}"
      return 0
    fi
    echo "Attempt ${attempt}/${HEALTH_CHECK_ATTEMPTS}: ${SERVICE_URL} does not serve a new build yet"
    sleep "${HEALTH_CHECK_INTERVAL_SECONDS}"
  done
  echo "Unhealthy: ${SERVICE_URL} never served a new build with the expected content" >&2
  return 1
}

refuse_a_reports_prefix_on_the_main_site
create_or_update_service
wait_until_healthy
