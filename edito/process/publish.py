# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Publish the merged scores of a run to the reports prefix of its branch and update the dev website of the
branch, which reads its scores there."""

import json
import os
import re
import subprocess
import time
from pathlib import Path

from planning import BUCKET, REPOSITORY_DIRECTORY
from run_state import list_keys, merged_key, read_manifests

SCORES_SUFFIX = ".scores.json"
# As edito/deploy-website.sh names the service of a branch: the site of main is the production website.
SITE_PREFIX = "oceanbench"
SITE_NAME_LENGTH = 40
SITE_DOMAIN = "lab.dive.edito.eu"
MAIN_BRANCH = "main"
# Folders of dev/benchmark/ used for other things than the scores of a branch: a branch that maps to one of them is
# not published.
RESERVED_FOLDERS = ("ai-199", "ai-200", "edito-button", "edito-logprobe", "edito-waiting", "rebuild-preview")
VERSION_PATTERN = re.compile(r"^[0-9][0-9A-Za-z.+-]*$")
# Rebuilding the index again after writing it catches the scores that another run of the branch wrote meanwhile.
INDEX_ATTEMPTS = 3
INDEX_SETTLE_SECONDS = 5.0
DEPLOY_TIMEOUT_SECONDS = 15 * 60
# Written in the run prefix once its scores are published and the website updated: the later parts of the watch,
# which find the run ended, do not publish the same files again.
PUBLISHED_MARKER = "_PUBLISHED"


def site_name(branch: str) -> str:
    """The EDITO service name of the website of a branch, as ``edito/deploy-website.sh`` builds it."""
    if branch == MAIN_BRANCH:
        return SITE_PREFIX
    # Byte by byte, as tr does.
    name = re.sub(rb"[^a-z0-9]", b"-", f"{SITE_PREFIX}-{branch}".encode().lower())[:SITE_NAME_LENGTH]
    return name.decode().rstrip("-")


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


def publish_scores(client, base: str) -> dict:
    """Copy the merged scores file of each challenger of the run to ``<reports prefix>/<version>/``, overwriting
    the scores of the same challenger, region and version, then rebuild the index. The other challengers of the
    branch stay. Returns the branch, its reports prefix, the published files and the challengers not merged."""
    listing = list_keys(client, base)
    branches, published, unmerged = set(), [], []
    merged_keys = []
    for key, manifest, _launched_at in read_manifests(client, listing):
        branches.add(manifest["jobs"][0].get("branch", MAIN_BRANCH))
        merged = merged_key(key, manifest)
        if merged in listing:
            merged_keys.append(merged)
        else:
            unmerged.append(key.rsplit("/", 1)[0].removeprefix(f"{base}/"))
    branch = branches.pop() if len(branches) == 1 else ""
    prefix = reports_prefix(branch) if branch else ""
    result = {"branch": branch, "prefix": prefix, "published": published, "unmerged": unmerged, "merged": merged_keys}
    if not prefix or not merged_keys:
        return result
    marker = f"{base}/{PUBLISHED_MARKER}"
    if marker in listing:
        earlier = json.loads(client.get_object(Bucket=BUCKET, Key=marker)["Body"].read())
        if earlier.get("merged") == merged_keys:
            return {**result, "published": earlier.get("published", []), "already": True}
    for merged in merged_keys:
        body = client.get_object(Bucket=BUCKET, Key=merged)["Body"].read()
        version = str(json.loads(body).get("oceanbench_version", ""))
        if not VERSION_PATTERN.match(version):
            unmerged.append(f"{merged.removeprefix(base + '/')} (no valid oceanbench_version)")
            continue
        destination = f"{prefix}/{version}/{merged.rsplit('/', 1)[1]}"
        client.put_object(Bucket=BUCKET, Key=destination, Body=body, ContentType="application/json")
        published.append(destination)
    if published:
        result["index"] = write_index(client, prefix)
    return result


def update_site(branch: str, prefix: str) -> tuple[bool, str]:
    """Create the website of the branch reading its scores from ``prefix``, or rebuild it if it exists, with
    ``edito/deploy-website.sh``. Returns whether it succeeded and the end of its output."""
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
    output = (process.stdout + process.stderr).strip().splitlines()
    print("\n".join(f"    {line}" for line in output), flush=True)
    return process.returncode == 0, output[-1] if output else ""


def publish_lines(result: dict, site: tuple[bool, str] | None) -> list[str]:
    """The summary lines of a publication: where the scores went, what was not published, and the website."""
    branch, prefix = result["branch"], result["prefix"]
    if not branch:
        return ["", "### Scores", "", "Not published: the run holds jobs of several branches."]
    if not prefix:
        reason = "main publishes its scores with a release" if branch == MAIN_BRANCH else "its folder is reserved"
        return ["", "### Scores", "", f"Not published for branch `{branch}`: {reason}."]
    lines = ["", "### Scores", ""]
    if result["published"]:
        lines.append(f"Published to `s3://{BUCKET}/{prefix}/`, replacing the earlier scores of the same challengers:")
        lines += [f"- `{key.removeprefix(prefix + '/')}`" for key in result["published"]]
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
    """Publish the merged scores of the run and update the website of its branch; the summary lines."""
    try:
        result = publish_scores(client, base)
    except Exception as error:  # noqa: BLE001 (the watch summary is written without the publication)
        return ["", "### Scores", "", f"**Not published**: {type(error).__name__}: {error}"]
    if result.get("already"):
        print(f"scores of {base}/ already published by an earlier part of the watch", flush=True)
        return publish_lines(result, (True, ""))
    site = update_site(result["branch"], result["prefix"]) if result["published"] else None
    if site and site[0]:
        body = {"merged": result["merged"], "published": result["published"], "at": time.time()}
        client.put_object(Bucket=BUCKET, Key=f"{base}/{PUBLISHED_MARKER}", Body=json.dumps(body).encode())
    return publish_lines(result, site)
