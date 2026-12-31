# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Publish the merged scores of a run to the reports prefix of its branch and update the dev website of the
branch, which reads its scores there."""

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import botocore.exceptions

from edito_client import without_secrets
from planning import BUCKET, LAUNCH_PREFIX_ROOT, REPOSITORY_DIRECTORY
from run_state import TRANSIENT_ERRORS, WAITING_BOARD_PREFIX, list_keys, merged_key, read_manifests

SCORES_SUFFIX = ".scores.json"
_SITE_PREFIX = "oceanbench"
_SITE_NAME_LENGTH = 40
NAME_HASH_LENGTH = 6
_SITE_DOMAIN = "lab.dive.edito.eu"
MAIN_BRANCH = "main"
_RESERVED_FOLDERS = (
    LAUNCH_PREFIX_ROOT.removeprefix("dev/benchmark/"),
    WAITING_BOARD_PREFIX.removeprefix("dev/benchmark/"),
    "rebuild-preview",
)
_VERSION_PATTERN = re.compile(r"^[0-9][0-9A-Za-z.+-]*$")
_INDEX_ATTEMPTS = 3
_INDEX_SETTLE_SECONDS = 5.0
DEPLOY_TIMEOUT_SECONDS = 30 * 60
_ENVIRONMENT_PASSED_TO_SITE_DEPLOY = ("PATH", "HOME", "EDITO_OFFLINE_TOKEN", "EDITO_ACCESS_TOKEN", "GITHUB_ACTIONS")
_PUBLISHED_MARKER = "_PUBLISHED"
_REPLACING_MARKER = "_REPLACING"
_PUT_BY_THIS_WATCH: set[str] = set()
_MAIN_REPORTS_PREFIX = "public/evaluation-reports"
_FROM_MAIN_METADATA = "oceanbench-from-main"
_BRANCH_SOURCE = "this branch"
_MAIN_SOURCE = "from main"


def _site_name(branch: str) -> str:
    if branch == MAIN_BRANCH:
        return _SITE_PREFIX
    name = re.sub(rb"[^a-z0-9]", b"-", f"{_SITE_PREFIX}-{branch}".encode().lower()).decode()
    if len(name) <= _SITE_NAME_LENGTH:
        return name.rstrip("-")
    digest = hashlib.sha1(branch.encode()).hexdigest()[:NAME_HASH_LENGTH]
    return f"{name[: _SITE_NAME_LENGTH - NAME_HASH_LENGTH - 1].rstrip('-')}-{digest}"


def site_url(branch: str) -> str:
    return f"https://{_site_name(branch)}.{_SITE_DOMAIN}"


def reports_prefix(branch: str) -> str:
    folder = _site_name(branch).removeprefix(_SITE_PREFIX).strip("-")
    if branch == MAIN_BRANCH or not folder or folder in _RESERVED_FOLDERS:
        return ""
    return f"dev/benchmark/{folder}/evaluation-reports"


def _version_sort_key(version: str) -> list[int]:
    return [int(component) if component.isdigit() else -1 for component in version.split(".")]


def _challenger_of(file_name: str) -> str:
    return file_name.rsplit(".", 3)[0]


def _publication_version(manifest: dict, body: bytes) -> str:
    package_version = str(json.loads(body).get("oceanbench_version", ""))
    if not _VERSION_PATTERN.match(package_version):
        raise ValueError("no valid oceanbench_version")
    return package_version


def _publication_year(manifest: dict, body: bytes) -> str:
    year = str(manifest.get("jobs", [{}])[0].get("inputs", {}).get("OCEANBENCH_EVALUATION_YEAR", ""))
    if year not in {"2024", "2025"}:
        raise ValueError("no valid evaluation year")
    return year


def _scores_files(prefix: str, listing) -> dict[str, list[str]]:
    versions: dict[str, list[str]] = {}
    for key in listing:
        parts = key.removeprefix(f"{prefix}/").split("/")
        if len(parts) == 2 and parts[1].endswith(SCORES_SUFFIX) and parts[1].count(".") >= 3:
            versions.setdefault(parts[0], []).append(parts[1])
        elif (
            len(parts) == 3
            and parts[1] in ("2024", "2025")
            and parts[2].endswith(SCORES_SUFFIX)
            and parts[2].count(".") >= 3
        ):
            versions.setdefault(parts[0] + "/" + parts[1], []).append(parts[2])
    return versions


def _source_tags(file_names: list[str], copied: dict[str, str]) -> dict[str, str]:
    tags: dict[str, str] = {}
    for file_name in file_names:
        challenger = _challenger_of(file_name)
        if file_name not in copied:
            tags[challenger] = _BRANCH_SOURCE
        else:
            tags.setdefault(challenger, _MAIN_SOURCE)
    return tags


def _index_from_listing(prefix: str, listing, from_main: dict | None = None) -> dict:
    storage_versions = _scores_files(prefix, listing)
    grouped: dict[str, dict[str, tuple[str, list[str]]]] = {}
    for storage_prefix, names in storage_versions.items():
        parts = storage_prefix.split("/")
        version = parts[0]
        year = parts[1] if len(parts) == 2 and parts[1] == "2025" else "2024"
        grouped.setdefault(version, {})[year] = (storage_prefix, names)

    def entry(version: str) -> dict:
        year_entries = grouped[version]
        names = sorted({name for _storage_prefix, year_names in year_entries.values() for name in year_names})
        copied = {
            name: source
            for storage_prefix, _year_names in year_entries.values()
            for name, source in (from_main or {}).get(storage_prefix, {}).items()
        }
        tags = _source_tags(names, copied)
        storage_prefixes = {year: storage_prefix for year, (storage_prefix, _names) in year_entries.items()}
        storage_prefix = storage_prefixes.get("2024") or next(iter(storage_prefixes.values()))
        entry = {
            "challengers": sorted(tags),
            "storage_prefix": storage_prefix,
            **({"sources": dict(sorted(tags.items()))} if copied else {}),
        }
        if "2025" in storage_prefixes:
            entry["storage_prefixes"] = storage_prefixes
        return entry

    ordered = sorted(grouped, key=_version_sort_key, reverse=True)
    return {"default": ordered[0] if ordered else "", "versions": {version: entry(version) for version in ordered}}


def _main_version_of(client, key: str) -> str:
    try:
        head = client.head_object(Bucket=BUCKET, Key=key)
    except botocore.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return ""
        raise
    return head.get("Metadata", {}).get(_FROM_MAIN_METADATA, "")


def _branch_scores_at(client, key: str) -> bool:
    listing = client.list_objects_v2(Bucket=BUCKET, Prefix=key, MaxKeys=1)
    return any(entry["Key"] == key for entry in listing.get("Contents", [])) and not _main_version_of(client, key)


def _copies_of_main(client, prefix: str, listing, versions: set[str] | None = None) -> dict:
    copies = {}
    for version, names in _scores_files(prefix, listing).items():
        if versions is not None and version not in versions:
            continue
        for name in names:
            main_version = _main_version_of(client, f"{prefix}/{version}/{name}")
            if main_version:
                copies.setdefault(version, {})[name] = main_version
    return copies


def _main_scores(client) -> tuple[str, dict[str, str]]:
    index = json.loads(client.get_object(Bucket=BUCKET, Key=f"{_MAIN_REPORTS_PREFIX}/index.json")["Body"].read())
    versions = sorted(index.get("versions", {}), key=_version_sort_key, reverse=True)
    version = index.get("default") if index.get("default") in versions else (versions[0] if versions else "")
    if not version:
        return "", {}
    storage_prefix = index.get("versions", {}).get(version, {}).get("storage_prefix", version)
    files = _scores_files(_MAIN_REPORTS_PREFIX, list_keys(client, f"{_MAIN_REPORTS_PREFIX}/{storage_prefix}"))
    return version, {name: f"{_MAIN_REPORTS_PREFIX}/{storage_prefix}/{name}" for name in files.get(storage_prefix, [])}


def _copy_main_scores(client, folder: str, main_version: str, main_files: dict, scored: set[str], copied: dict) -> dict:
    copied = dict(copied)
    for name, source_key in main_files.items():
        if _challenger_of(name) in scored or copied.get(name) == main_version:
            continue
        if _branch_scores_at(client, f"{folder}/{name}"):
            continue
        client.put_object(
            Bucket=BUCKET,
            Key=f"{folder}/{name}",
            Body=client.get_object(Bucket=BUCKET, Key=source_key)["Body"].read(),
            ContentType="application/json",
            Metadata={_FROM_MAIN_METADATA: main_version},
        )
        copied[name] = main_version
    return copied


def _sync_main_scores(client, prefix: str, versions: set[str], scored_now: set[str], wanted: bool) -> list[str]:
    listing = list_keys(client, prefix)
    on_disk = _scores_files(prefix, listing)
    copies = _copies_of_main(client, prefix, listing, versions)
    main_version, main_files = _main_scores(client) if wanted else ("", {})
    shown = []
    for version in sorted(versions):
        files = on_disk.get(version, [])
        copied = {
            name: source
            for name, source in copies.get(version, {}).items()
            if f"{prefix}/{version}/{name}" not in scored_now
        }
        scored = {_challenger_of(name) for name in files if name not in copied}
        stale = [name for name in copied if not wanted or _challenger_of(name) in scored]
        for name in stale:
            if _main_version_of(client, f"{prefix}/{version}/{name}"):
                client.delete_object(Bucket=BUCKET, Key=f"{prefix}/{version}/{name}")
        copied = {name: source for name, source in copied.items() if name not in stale}
        copied = _copy_main_scores(client, f"{prefix}/{version}", main_version, main_files, scored, copied)
        shown += [f"{prefix}/{version}/{name}" for name in sorted(copied)]
    return shown


def _write_index(client, prefix: str) -> dict:
    index = {}
    for _attempt in range(_INDEX_ATTEMPTS):
        listing = list_keys(client, prefix)
        index = _index_from_listing(prefix, listing, _copies_of_main(client, prefix, listing))
        client.put_object(
            Bucket=BUCKET,
            Key=f"{prefix}/index.json",
            Body=json.dumps(index, indent=2).encode(),
            ContentType="application/json",
        )
        time.sleep(_INDEX_SETTLE_SECONDS)
        listing = list_keys(client, prefix)
        if _index_from_listing(prefix, listing, _copies_of_main(client, prefix, listing)) == index:
            return index
    print(f"warning: the scores under {prefix}/ kept changing: run the watch again to rebuild its index", flush=True)
    return index


def quick_test(manifest: dict) -> str:
    for job in manifest["jobs"]:
        count = job["inputs"].get("START_COUNT") or job["inputs"].get("MERGE_START_COUNT")
        if count:
            return str(count)
    return ""


def _read_marker(client, base: str, listing, name: str = _PUBLISHED_MARKER) -> dict:
    marker = f"{base}/{name}"
    return json.loads(client.get_object(Bucket=BUCKET, Key=marker)["Body"].read()) if marker in listing else {}


def _run_scores(client, base: str, listing) -> dict:
    branches, unmerged, merged_keys, quick, main_scores = set(), [], [], "", False
    evaluation_years = {}
    for key, manifest, _launched_at in read_manifests(client, listing):
        branches.add(manifest["jobs"][0].get("branch", MAIN_BRANCH))
        main_scores = main_scores or bool(manifest.get("main_scores"))
        quick = quick or quick_test(manifest)
        merged = merged_key(key, manifest)
        evaluation_years[merged] = str(manifest["jobs"][0].get("inputs", {}).get("OCEANBENCH_EVALUATION_YEAR", ""))
        if merged in listing:
            merged_keys.append(merged)
        else:
            unmerged.append(key.rsplit("/", 1)[0].removeprefix(f"{base}/"))
    branch = branches.pop() if len(branches) == 1 else ""
    prefix = reports_prefix(branch) if branch and not quick else ""
    return {
        "branch": branch,
        "prefix": prefix,
        "quick": quick,
        "unmerged": unmerged,
        "merged": merged_keys,
        "main_scores": main_scores,
        "evaluation_years": evaluation_years,
    }


def _mark_replacing(client, base: str, prefix: str, listing, destinations: list[str]) -> dict:
    replacing = _read_marker(client, base, listing, _REPLACING_MARKER)
    undecided = [destination for destination in destinations if destination not in replacing]
    if undecided:
        existing = list_keys(client, prefix)
        for destination in undecided:
            replacing[destination] = destination in existing and not _main_version_of(client, destination)
        client.put_object(Bucket=BUCKET, Key=f"{base}/{_REPLACING_MARKER}", Body=json.dumps(replacing).encode())
    return replacing


def _publish_scores(client, base: str) -> dict:
    listing = list_keys(client, base)
    result = _run_scores(client, base, listing)
    prefix = result["prefix"]
    to_publish = result["merged"] if prefix else []
    earlier = _read_marker(client, base, listing) if to_publish else {}
    result.update(published=earlier.get("published", []), new={}, done=earlier.get("merged", []))
    bodies = {}
    for merged in to_publish:
        if merged in result["done"]:
            continue
        body = client.get_object(Bucket=BUCKET, Key=merged)["Body"].read()
        version = _publication_version(
            {"jobs": [{"inputs": {"OCEANBENCH_EVALUATION_YEAR": result["evaluation_years"].get(merged, "")}}]}, body
        )
        if not _VERSION_PATTERN.match(version):
            result["unmerged"].append(f"{merged.removeprefix(base + '/')} (no valid oceanbench_version)")
            continue
        year = _publication_year(
            {"jobs": [{"inputs": {"OCEANBENCH_EVALUATION_YEAR": result["evaluation_years"].get(merged, "")}}]}, body
        )
        storage_prefix = f"{version}/{year}" if year == "2025" else version
        bodies[merged] = (f"{prefix}/{storage_prefix}/{merged.rsplit(chr(47), 1)[1]}", body)
    destinations = [destination for destination, _body in bodies.values()]
    replacing = _mark_replacing(client, base, prefix, listing, destinations) if to_publish else {}
    for merged, (destination, body) in bodies.items():
        client.put_object(Bucket=BUCKET, Key=destination, Body=body, ContentType="application/json")
        _PUT_BY_THIS_WATCH.add(destination)
        result["new"][merged] = destination
    result["from_main"] = []
    if result["new"]:
        versions = {key.removeprefix(f"{prefix}/").rsplit("/", 1)[0] for key in result["new"].values()}
        result["from_main"] = _sync_main_scores(
            client, prefix, versions, set(result["new"].values()), result["main_scores"]
        )
        result["index"] = _write_index(client, prefix)
    result["published"] = [*result["published"], *result["new"].values()]
    result["replaced"] = [destination for destination in result["published"] if replacing.get(destination)]
    return result


def _update_site(branch: str, prefix: str) -> tuple[bool, str]:
    environment = {
        **{name: os.environ[name] for name in _ENVIRONMENT_PASSED_TO_SITE_DEPLOY if name in os.environ},
        "BRANCH": branch,
        "REPORTS_PREFIX": prefix,
    }
    script = Path(REPOSITORY_DIRECTORY) / "edito" / "deploy-website.sh"
    try:
        process = subprocess.run(
            ["bash", str(script)],
            cwd=REPOSITORY_DIRECTORY,
            env=environment,
            capture_output=True,
            text=True,
            timeout=DEPLOY_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, type(error).__name__
    lines = (process.stdout + process.stderr).strip().splitlines()
    for line in lines:
        if line.startswith("::add-mask::"):
            print(line, flush=True)
    output = without_secrets([line for line in lines if not line.startswith("::add-mask::")])
    print("\n".join(f"    {line}" for line in output), flush=True)
    return process.returncode == 0, output[-1] if output else ""


def _published_wording(key: str, replaced: set[str]) -> str:
    if key not in _PUT_BY_THIS_WATCH:
        return "unchanged: published earlier from this output prefix"
    return "replacing the earlier scores" if key in replaced else "first scores for this branch"


def _publish_lines(result: dict, site: tuple[bool, str] | None) -> list[str]:
    branch, prefix = result["branch"], result["prefix"]
    header = ["", "### Scores", ""]
    if not branch:
        return [*header, "Not published: the run holds jobs of several branches."]
    if result["quick"]:
        merged = [f"- `s3://{BUCKET}/{key}`" for key in result["merged"]] or ["- none: no challenger merged"]
        return [
            *header,
            f"Not published to the dev website: this quick test scores only the first {result['quick']} start dates,"
            " and its scores would replace the full-year scores of the branch. Its merged scores:",
            *merged,
        ]
    if not prefix:
        reason = "main publishes its scores with a release" if branch == MAIN_BRANCH else "its folder is reserved"
        return [*header, f"Not published for branch `{branch}`: {reason}."]
    published = result["published"]
    lines = list(header)
    if published:
        replaced = set(result.get("replaced", []))
        lines.append(f"Published to `s3://{BUCKET}/{prefix}/`:")
        lines += [f"- `{key.removeprefix(prefix + '/')}`, {_published_wording(key, replaced)}" for key in published]
    else:
        lines.append(f"No challenger merged: nothing published to `s3://{BUCKET}/{prefix}/`.")
    if result.get("from_main"):
        names = sorted({_challenger_of(key.rsplit("/", 1)[1]) for key in result["from_main"]})
        lines += ["", "Also shown, from the latest scores of main: " + ", ".join(f"`{name}`" for name in names)]
    if result["unmerged"]:
        lines += [
            "",
            "**Not published** (did not merge; their earlier scores, if any, stay on the site): "
            + ", ".join(f"`{name}`" for name in result["unmerged"]),
        ]
    url = site_url(branch)
    if site is None:
        return lines
    if site[0]:
        lines += ["", f"Dev website of the branch, which shows these scores within about 5 minutes: {url}"]
    else:
        lines += [
            "",
            f"**The dev website was not updated** ({site[1]}): run the workflow Update website on `{branch}` with"
            f" reportsPrefix `{prefix}`, then open {url}",
        ]
    return lines


def publish(client, base: str) -> list[str]:
    try:
        result = _publish_scores(client, base)
    except (*TRANSIENT_ERRORS, ValueError) as error:
        return ["", "### Scores", "", f"**Not published**: {type(error).__name__}: {error}"]
    if not result["new"]:
        return _publish_lines(result, (True, "") if result["published"] else None)
    names = ", ".join(key.removeprefix(base + "/") for key in result["new"])
    print(f"publishing {names} to {result['prefix']}/", flush=True)
    site = _update_site(result["branch"], result["prefix"])
    if site[0]:
        body = {
            "merged": [*result["done"], *result["new"]],
            "published": result["published"],
            "at": time.time(),
        }
        client.put_object(Bucket=BUCKET, Key=f"{base}/{_PUBLISHED_MARKER}", Body=json.dumps(body).encode())
    return _publish_lines(result, site)
