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
from planning import BUCKET, REPOSITORY_DIRECTORY, year_check_run
from run_state import TRANSIENT_ERRORS, list_keys, merged_key, read_manifests

SCORES_SUFFIX = ".scores.json"
# As edito/deploy-website.sh names the service of a branch: the site of main is the production website.
SITE_PREFIX = "oceanbench"
SITE_NAME_LENGTH = 40
NAME_HASH_LENGTH = 6
SITE_DOMAIN = "lab.dive.edito.eu"
MAIN_BRANCH = "main"
# Folders of dev/benchmark/ used for other things than the scores of a branch: a branch that maps to one of them is
# not published.
RESERVED_FOLDERS = ("ai-199", "ai-200", "ci", "edito-button", "edito-logprobe", "edito-waiting", "rebuild-preview")
VERSION_PATTERN = re.compile(r"^[0-9][0-9A-Za-z.+-]*$")
# Rebuilding the index again after writing it catches the scores that another run of the branch wrote meanwhile.
INDEX_ATTEMPTS = 3
INDEX_SETTLE_SECONDS = 5.0
# edito/deploy-website.sh waits up to 20 min for the site to serve (60 checks of up to 20 s) and up to 6 min for a
# site it deletes to go: a deploy that ends within this time is not redone by the next pass of the watch.
DEPLOY_TIMEOUT_SECONDS = 30 * 60
# The only variables edito/deploy-website.sh gets from the watch, so it never sees the bucket or Copernicus Marine
# credentials. Its other variables keep their defaults, which name the service as _site_name does.
_SITE_ENVIRONMENT = ("PATH", "HOME", "EDITO_OFFLINE_TOKEN", "EDITO_ACCESS_TOKEN", "GITHUB_ACTIONS")
# Written in the run prefix with the merged files published once the website is updated: later passes and parts of
# the watch do not publish them again.
PUBLISHED_MARKER = "_PUBLISHED"
# Written in the run prefix before its scores are put: for each file, whether it replaces scores the branch had
# before. Decided once, so a retry after a failed put or website update says the same.
REPLACING_MARKER = "_REPLACING"
# The files this process put, so that its summary tells them from the files an earlier part of the watch, or the
# watch before a resume, published under the same run prefix.
_PUT_BY_THIS_WATCH: set[str] = set()
# The official scores of main, read only: with the main scores option, the watch copies the latest version of the
# challengers a branch did not score next to its own. Each copy carries the version of main in this S3 metadata
# field, put with the object itself; a scores file without it is the branch's.
MAIN_REPORTS_PREFIX = "public/evaluation-reports"
FROM_MAIN_METADATA = "oceanbench-from-main"
BRANCH_SOURCE = "this branch"
MAIN_SOURCE = "from main"


# The EDITO service name of the website of a branch, as ``edito/deploy-website.sh`` builds it.
def _site_name(branch: str) -> str:
    if branch == MAIN_BRANCH:
        return SITE_PREFIX
    # Byte by byte, as tr does.
    name = re.sub(rb"[^a-z0-9]", b"-", f"{SITE_PREFIX}-{branch}".encode().lower()).decode()
    if len(name) <= SITE_NAME_LENGTH:
        return name.rstrip("-")
    digest = hashlib.sha1(branch.encode()).hexdigest()[:NAME_HASH_LENGTH]
    return f"{name[: SITE_NAME_LENGTH - NAME_HASH_LENGTH - 1].rstrip('-')}-{digest}"


def site_url(branch: str) -> str:
    return f"https://{_site_name(branch)}.{SITE_DOMAIN}"


# The prefix the merged scores of a branch go to, named after its website; empty for main and for a branch
# whose name maps to a reserved folder.
def reports_prefix(branch: str) -> str:
    folder = _site_name(branch).removeprefix(SITE_PREFIX).strip("-")
    if branch == MAIN_BRANCH or not folder or folder in RESERVED_FOLDERS:
        return ""
    return f"dev/benchmark/{folder}/evaluation-reports"


def _version_sort_key(version: str) -> list[int]:
    return [int(component) if component.isdigit() else -1 for component in version.split(".")]


def _challenger_of(file_name: str) -> str:
    return file_name.rsplit(".", 3)[0]


# The scores file names under each version folder of a reports prefix.
def _scores_files(prefix: str, listing) -> dict[str, list[str]]:
    versions: dict[str, list[str]] = {}
    for key in listing:
        parts = key.removeprefix(f"{prefix}/").split("/")
        if len(parts) == 2 and parts[1].endswith(SCORES_SUFFIX) and parts[1].count(".") >= 3:
            versions.setdefault(parts[0], []).append(parts[1])
    return versions


# Where the scores of each challenger of a version folder come from, given the files copied from main: a challenger with
# a file of its own is scored by the branch.
def _source_tags(file_names: list[str], copied: dict[str, str]) -> dict[str, str]:
    tags: dict[str, str] = {}
    for file_name in file_names:
        challenger = _challenger_of(file_name)
        if file_name not in copied:
            tags[challenger] = BRANCH_SOURCE
        else:
            tags.setdefault(challenger, MAIN_SOURCE)
    return tags


# The ``index.json`` of a reports prefix from the scores files under it, as ``website/helpers/s3_discovery.py`` reads
# it: every version folder with its challengers, the newest version as default. A version folder holding scores copied
# from main (``from_main``: the copied file names of each version with the version of main) also gets the source of each
# challenger, which the website shows next to its name.
def _index_from_listing(prefix: str, listing, from_main: dict | None = None) -> dict:
    versions = _scores_files(prefix, listing)
    ordered = sorted(versions, key=_version_sort_key, reverse=True)

    def entry(version: str) -> dict:
        copied = (from_main or {}).get(version, {})
        tags = _source_tags(versions[version], copied)
        return {"challengers": sorted(tags), **({"sources": dict(sorted(tags.items()))} if copied else {})}

    return {"default": ordered[0] if ordered else "", "versions": {version: entry(version) for version in ordered}}


def _main_version_of(client, key: str) -> str:
    # A file deleted between the listing and this read is no copy of main.
    try:
        head = client.head_object(Bucket=BUCKET, Key=key)
    except botocore.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return ""
        raise
    return head.get("Metadata", {}).get(FROM_MAIN_METADATA, "")


# Whether ``key`` holds scores of the branch now, which a copy of main never replaces.
def _branch_scores_at(client, key: str) -> bool:
    listing = client.list_objects_v2(Bucket=BUCKET, Prefix=key, MaxKeys=1)
    return any(entry["Key"] == key for entry in listing.get("Contents", [])) and not _main_version_of(client, key)


# The scores files copied from main in each version folder (all, or ``versions``), with the version of main.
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


# The latest version of main's official scores and the key of each of its scores files, by file name.
def _main_scores(client) -> tuple[str, dict[str, str]]:
    index = json.loads(client.get_object(Bucket=BUCKET, Key=f"{MAIN_REPORTS_PREFIX}/index.json")["Body"].read())
    versions = sorted(index.get("versions", {}), key=_version_sort_key, reverse=True)
    version = index.get("default") if index.get("default") in versions else (versions[0] if versions else "")
    if not version:
        return "", {}
    files = _scores_files(MAIN_REPORTS_PREFIX, list_keys(client, f"{MAIN_REPORTS_PREFIX}/{version}"))
    return version, {name: f"{MAIN_REPORTS_PREFIX}/{version}/{name}" for name in files.get(version, [])}


# In each version folder of ``versions``, copy the latest scores of main of every challenger the branch did not score
# (``wanted``), or delete the copies (not ``wanted``). A challenger the branch scored, now (``scored_now``, its
# published keys) or before, has its copies deleted and none made: the branch scores replace main's. Never writes
# outside ``prefix``. Each copy carries ``FROM_MAIN_METADATA``; returns the keys of every copy shown.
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
            # Looked at again just before: another run of the branch may have put its own scores there since.
            if _main_version_of(client, f"{prefix}/{version}/{name}"):
                client.delete_object(Bucket=BUCKET, Key=f"{prefix}/{version}/{name}")
        copied = {name: source for name, source in copied.items() if name not in stale}
        for name, source_key in main_files.items():
            if _challenger_of(name) in scored or copied.get(name) == main_version:
                continue
            # Looked at just before: another run of the branch may have published this challenger since the listing.
            if _branch_scores_at(client, f"{prefix}/{version}/{name}"):
                continue
            body = client.get_object(Bucket=BUCKET, Key=source_key)["Body"].read()
            client.put_object(
                Bucket=BUCKET,
                Key=f"{prefix}/{version}/{name}",
                Body=body,
                ContentType="application/json",
                Metadata={FROM_MAIN_METADATA: main_version},
            )
            copied[name] = main_version
        shown += [f"{prefix}/{version}/{name}" for name in sorted(copied)]
    return shown


# Write the index of the prefix from a listing, then list again and rewrite it while the listing changed: of two runs of
# the same branch publishing at once, the last index written holds the challengers of both.
def _write_index(client, prefix: str) -> dict:
    index = {}
    for _attempt in range(INDEX_ATTEMPTS):
        listing = list_keys(client, prefix)
        index = _index_from_listing(prefix, listing, _copies_of_main(client, prefix, listing))
        client.put_object(
            Bucket=BUCKET,
            Key=f"{prefix}/index.json",
            Body=json.dumps(index, indent=2).encode(),
            ContentType="application/json",
        )
        time.sleep(INDEX_SETTLE_SECONDS)
        listing = list_keys(client, prefix)
        if _index_from_listing(prefix, listing, _copies_of_main(client, prefix, listing)) == index:
            return index
    print(f"warning: the scores under {prefix}/ kept changing: run the watch again to rebuild its index", flush=True)
    return index


# The number of start dates of a quick test (``START_COUNT``), empty for a run over the whole year.
def quick_test(manifest: dict) -> str:
    for job in manifest["jobs"]:
        count = job["inputs"].get("START_COUNT") or job["inputs"].get("MERGE_START_COUNT")
        if count:
            return str(count)
    return ""


def _read_marker(client, base: str, listing, name: str = PUBLISHED_MARKER) -> dict:
    marker = f"{base}/{name}"
    return json.loads(client.get_object(Bucket=BUCKET, Key=marker)["Body"].read()) if marker in listing else {}


# Copy the merged scores file of each challenger of the run not published yet to ``<reports prefix>/<version>/``,
# overwriting the scores of the same challenger, region and version, then rebuild the index. The other challengers of
# the branch stay. A quick test publishes nothing: its scores would replace full-year ones; nor does a year check.
# Returns the branch, its reports prefix, every file published (``new``: by this call, by merged file) and the
# challengers not merged.
def _publish_scores(client, base: str) -> dict:
    listing = list_keys(client, base)
    branches, unmerged, merged_keys, quick, main_scores = set(), [], [], "", False
    for key, manifest, _launched_at in read_manifests(client, listing):
        branches.add(manifest["jobs"][0].get("branch", MAIN_BRANCH))
        main_scores = main_scores or bool(manifest.get("main_scores"))
        quick = quick or quick_test(manifest)
        merged = merged_key(key, manifest)
        if merged in listing:
            merged_keys.append(merged)
        else:
            unmerged.append(key.rsplit("/", 1)[0].removeprefix(f"{base}/"))
    branch = branches.pop() if len(branches) == 1 else ""
    year_check = year_check_run(base)
    prefix = reports_prefix(branch) if branch and not quick and not year_check else ""
    result = {"branch": branch, "prefix": prefix, "quick": quick, "unmerged": unmerged, "merged": merged_keys}
    result["year_check"] = year_check
    result["main_scores"] = main_scores
    earlier = _read_marker(client, base, listing) if prefix and merged_keys else {}
    result.update(published=earlier.get("published", []), new={}, done=earlier.get("merged", []))
    replacing = _read_marker(client, base, listing, REPLACING_MARKER) if prefix and merged_keys else {}
    bodies = {}
    for merged in merged_keys if prefix else []:
        if merged in result["done"]:
            continue
        body = client.get_object(Bucket=BUCKET, Key=merged)["Body"].read()
        version = str(json.loads(body).get("oceanbench_version", ""))
        if not VERSION_PATTERN.match(version):
            unmerged.append(f"{merged.removeprefix(base + '/')} (no valid oceanbench_version)")
            continue
        bodies[merged] = (f"{prefix}/{version}/{merged.rsplit('/', 1)[1]}", body)
    undecided = [destination for destination, _body in bodies.values() if destination not in replacing]
    if undecided:
        existing = list_keys(client, prefix)
        for destination in undecided:
            replacing[destination] = destination in existing and not _main_version_of(client, destination)
        client.put_object(Bucket=BUCKET, Key=f"{base}/{REPLACING_MARKER}", Body=json.dumps(replacing).encode())
    for merged, (destination, body) in bodies.items():
        client.put_object(Bucket=BUCKET, Key=destination, Body=body, ContentType="application/json")
        _PUT_BY_THIS_WATCH.add(destination)
        result["new"][merged] = destination
    result["from_main"] = []
    if result["new"]:
        versions = {key.removeprefix(f"{prefix}/").split("/")[0] for key in result["new"].values()}
        result["from_main"] = _sync_main_scores(client, prefix, versions, set(result["new"].values()), main_scores)
        result["index"] = _write_index(client, prefix)
    result["published"] = [*result["published"], *result["new"].values()]
    result["replaced"] = [destination for destination in result["published"] if replacing.get(destination)]
    return result


# Create the website of the branch reading its scores from ``prefix``, or rebuild it if it exists, with
# ``edito/deploy-website.sh``. Returns whether it succeeded and the end of its output, secrets hidden.
def _update_site(branch: str, prefix: str) -> tuple[bool, str]:
    environment = {
        **{name: os.environ[name] for name in _SITE_ENVIRONMENT if name in os.environ},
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
    # GitHub masks the token the script fetched from here on; the command line itself is not shown.
    for line in lines:
        if line.startswith("::add-mask::"):
            print(line, flush=True)
    output = without_secrets([line for line in lines if not line.startswith("::add-mask::")])
    print("\n".join(f"    {line}" for line in output), flush=True)
    return process.returncode == 0, output[-1] if output else ""


# What the summary says of a published file: put by this watch, replacing scores the branch had or not, or put
# earlier under the same run prefix and not put again.
def _published_wording(key: str, replaced: set[str]) -> str:
    if key not in _PUT_BY_THIS_WATCH:
        return "unchanged: published earlier from this output prefix"
    return "replacing the earlier scores" if key in replaced else "first scores for this branch"


# The summary lines of a publication: where the scores went, what was not published, and the website.
def _publish_lines(result: dict, site: tuple[bool, str] | None) -> list[str]:
    branch, prefix = result["branch"], result["prefix"]
    header = ["", "### Scores", ""]
    if not branch:
        return [*header, "Not published: the run holds jobs of several branches."]
    if result["year_check"]:
        return [*header, "Not published: the year check compares its scores with the reference, never publishes them."]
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
        lines += ["", f"Dev website of the branch, rebuilt with these scores in a few minutes: {url}"]
    else:
        lines += [
            "",
            f"**The dev website was not updated** ({site[1]}): run the workflow Update website on `{branch}` with"
            f" reportsPrefix `{prefix}`, then open {url}",
        ]
    return lines


# Publish the scores of the challengers of the run that merged since the last call, and update the website of
# its branch; the summary lines. The watch calls it on each pass, so that a challenger stuck in an ``all`` run
# does not hold back the scores of the others. ``_PUBLISHED`` records what is published once the website is
# updated: a later call does not publish the same files again.
def publish(client, base: str) -> list[str]:
    try:
        result = _publish_scores(client, base)
    except (*TRANSIENT_ERRORS, ValueError) as error:  # the watch summary is written without the publication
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
        client.put_object(Bucket=BUCKET, Key=f"{base}/{PUBLISHED_MARKER}", Body=json.dumps(body).encode())
    return _publish_lines(result, site)
