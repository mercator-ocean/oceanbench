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

from edito_client import without_secrets
from planning import BUCKET, REPOSITORY_DIRECTORY
from run_state import list_keys, merged_key, read_manifests

SCORES_SUFFIX = ".scores.json"
# As edito/deploy-website.sh names the service of a branch: the site of main is the production website.
SITE_PREFIX = "oceanbench"
SITE_NAME_LENGTH = 40
NAME_HASH_LENGTH = 6
SITE_DOMAIN = "lab.dive.edito.eu"
MAIN_BRANCH = "main"
# Folders of dev/benchmark/ used for other things than the scores of a branch: a branch that maps to one of them is
# not published.
RESERVED_FOLDERS = ("ai-199", "ai-200", "edito-button", "edito-logprobe", "edito-waiting", "rebuild-preview")
VERSION_PATTERN = re.compile(r"^[0-9][0-9A-Za-z.+-]*$")
# Rebuilding the index again after writing it catches the scores that another run of the branch wrote meanwhile.
INDEX_ATTEMPTS = 3
INDEX_SETTLE_SECONDS = 5.0
# edito/deploy-website.sh waits up to 20 min for the site to serve (60 checks of up to 20 s) and up to 6 min for a
# site it deletes to go: a deploy that ends within this time is not redone by the next pass of the watch.
DEPLOY_TIMEOUT_SECONDS = 30 * 60
# Written in the run prefix with the merged files published once the website is updated: later passes and parts of
# the watch do not publish them again.
PUBLISHED_MARKER = "_PUBLISHED"


def site_name(branch: str) -> str:
    """The EDITO service name of the website of a branch, as ``edito/deploy-website.sh`` builds it."""
    if branch == MAIN_BRANCH:
        return SITE_PREFIX
    # Byte by byte, as tr does.
    name = re.sub(rb"[^a-z0-9]", b"-", f"{SITE_PREFIX}-{branch}".encode().lower()).decode()
    if len(name) <= SITE_NAME_LENGTH:
        return name.rstrip("-")
    digest = hashlib.sha1(branch.encode()).hexdigest()[:NAME_HASH_LENGTH]
    return f"{name[: SITE_NAME_LENGTH - NAME_HASH_LENGTH - 1].rstrip('-')}-{digest}"


def site_url(branch: str) -> str:
    return f"https://{site_name(branch)}.{SITE_DOMAIN}"


def reports_prefix(branch: str) -> str:
    """The prefix the merged scores of a branch go to, named after its website; empty for main and for a branch
    whose name maps to a reserved folder."""
    folder = site_name(branch).removeprefix(SITE_PREFIX).strip("-")
    if branch == MAIN_BRANCH or not folder or folder in RESERVED_FOLDERS:
        return ""
    return f"dev/benchmark/{folder}/evaluation-reports"


def _version_sort_key(version: str) -> list[int]:
    return [int(component) if component.isdigit() else -1 for component in version.split(".")]


def index_from_listing(prefix: str, listing) -> dict:
    """The ``index.json`` of a reports prefix from the scores files under it, as ``website/helpers/s3_discovery.py``
    reads it: every version folder with its challengers, the newest version as default."""
    versions: dict[str, set[str]] = {}
    for key in listing:
        parts = key.removeprefix(f"{prefix}/").split("/")
        if len(parts) == 2 and parts[1].endswith(SCORES_SUFFIX) and parts[1].count(".") >= 3:
            versions.setdefault(parts[0], set()).add(parts[1].rsplit(".", 3)[0])
    ordered = sorted(versions, key=_version_sort_key, reverse=True)
    return {
        "default": ordered[0] if ordered else "",
        "versions": {version: {"challengers": sorted(versions[version])} for version in ordered},
    }


def write_index(client, prefix: str) -> dict:
    """Write the index of the prefix from a listing, then list again and rewrite it while the listing changed: of
    two runs of the same branch publishing at once, the last index written holds the challengers of both."""
    index = {}
    for _attempt in range(INDEX_ATTEMPTS):
        index = index_from_listing(prefix, list_keys(client, prefix))
        client.put_object(
            Bucket=BUCKET,
            Key=f"{prefix}/index.json",
            Body=json.dumps(index, indent=2).encode(),
            ContentType="application/json",
        )
        time.sleep(INDEX_SETTLE_SECONDS)
        if index_from_listing(prefix, list_keys(client, prefix)) == index:
            return index
    print(f"warning: the scores under {prefix}/ kept changing: run the watch again to rebuild its index", flush=True)
    return index


def quick_test(manifest: dict) -> str:
    """The number of start dates of a quick test (``START_COUNT``), empty for a run over the whole year."""
    for job in manifest["jobs"]:
        count = job["inputs"].get("START_COUNT") or job["inputs"].get("MERGE_START_COUNT")
        if count:
            return str(count)
    return ""


def _read_marker(client, base: str, listing) -> dict:
    marker = f"{base}/{PUBLISHED_MARKER}"
    return json.loads(client.get_object(Bucket=BUCKET, Key=marker)["Body"].read()) if marker in listing else {}


def publish_scores(client, base: str) -> dict:
    """Copy the merged scores file of each challenger of the run not published yet to
    ``<reports prefix>/<version>/``, overwriting the scores of the same challenger, region and version, then rebuild
    the index. The other challengers of the branch stay. A quick test publishes nothing: its scores would replace
    full-year ones. Returns the branch, its reports prefix, every file published (``new``: by this call, by merged
    file) and the challengers not merged."""
    listing = list_keys(client, base)
    branches, unmerged, merged_keys, quick = set(), [], [], ""
    for key, manifest, _launched_at in read_manifests(client, listing):
        branches.add(manifest["jobs"][0].get("branch", MAIN_BRANCH))
        quick = quick or quick_test(manifest)
        merged = merged_key(key, manifest)
        if merged in listing:
            merged_keys.append(merged)
        else:
            unmerged.append(key.rsplit("/", 1)[0].removeprefix(f"{base}/"))
    branch = branches.pop() if len(branches) == 1 else ""
    prefix = reports_prefix(branch) if branch and not quick else ""
    result = {"branch": branch, "prefix": prefix, "quick": quick, "unmerged": unmerged, "merged": merged_keys}
    earlier = _read_marker(client, base, listing) if prefix and merged_keys else {}
    result.update(published=earlier.get("published", []), new={}, done=earlier.get("merged", []))
    for merged in merged_keys if prefix else []:
        if merged in result["done"]:
            continue
        body = client.get_object(Bucket=BUCKET, Key=merged)["Body"].read()
        version = str(json.loads(body).get("oceanbench_version", ""))
        if not VERSION_PATTERN.match(version):
            unmerged.append(f"{merged.removeprefix(base + '/')} (no valid oceanbench_version)")
            continue
        destination = f"{prefix}/{version}/{merged.rsplit('/', 1)[1]}"
        client.put_object(Bucket=BUCKET, Key=destination, Body=body, ContentType="application/json")
        result["new"][merged] = destination
    if result["new"]:
        result["index"] = write_index(client, prefix)
    result["published"] = [*result["published"], *result["new"].values()]
    return result


def update_site(branch: str, prefix: str) -> tuple[bool, str]:
    """Create the website of the branch reading its scores from ``prefix``, or rebuild it if it exists, with
    ``edito/deploy-website.sh``. Returns whether it succeeded and the end of its output, secrets hidden."""
    environment = {**os.environ, "BRANCH": branch, "REPORTS_PREFIX": prefix}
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


def publish_lines(result: dict, site: tuple[bool, str] | None) -> list[str]:
    """The summary lines of a publication: where the scores went, what was not published, and the website."""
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
        lines.append(f"Published to `s3://{BUCKET}/{prefix}/`, replacing the earlier scores of the same challengers:")
        lines += [f"- `{key.removeprefix(prefix + '/')}`" for key in published]
    else:
        lines.append(f"No challenger merged: nothing published to `s3://{BUCKET}/{prefix}/`.")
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


def publish(client, base: str) -> list[str]:
    """Publish the scores of the challengers of the run that merged since the last call, and update the website of
    its branch; the summary lines. The watch calls it on each pass, so that a challenger stuck in an ``all`` run
    does not hold back the scores of the others. ``_PUBLISHED`` records what is published once the website is
    updated: a later call does not publish the same files again."""
    try:
        result = publish_scores(client, base)
    except Exception as error:  # noqa: BLE001 (the watch summary is written without the publication)
        return ["", "### Scores", "", f"**Not published**: {type(error).__name__}: {error}"]
    if not result["new"]:
        return publish_lines(result, (True, "") if result["published"] else None)
    names = ", ".join(key.removeprefix(base + "/") for key in result["new"])
    print(f"publishing {names} to {result['prefix']}/", flush=True)
    site = update_site(result["branch"], result["prefix"])
    if site[0]:
        body = {
            "merged": [*result["done"], *result["new"]],
            "published": result["published"],
            "at": time.time(),
        }
        client.put_object(Bucket=BUCKET, Key=f"{base}/{PUBLISHED_MARKER}", Body=json.dumps(body).encode())
    return publish_lines(result, site)
