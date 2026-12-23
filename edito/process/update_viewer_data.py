# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Bring the data of the ocean viewer up to date with the models of one or several evaluation runs.

The models of the present data stay, those of the runs are added or replaced. The files are written in a new folder:
the match-ups, the errors by year and by position, and `catalog.json` with the list of models, the folders of their
maps and their scores files. The catalog is written last, and only if its scores are those of the scores files.
"""

import argparse
import json
import sys
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

PROCESS_DIRECTORY = Path(__file__).resolve().parent
sys.path[:0] = [str(PROCESS_DIRECTORY), str(PROCESS_DIRECTORY.parents[1] / "website")]
from edito_job import download_files, download_shard, key_exists, s3_client  # noqa: E402
from planning import BUCKET  # noqa: E402
from helpers.challenger_metadata import CHALLENGERS  # noqa: E402
from helpers.matchup_alignment import align_errors  # noqa: E402
from helpers.position_errors import build_position_errors  # noqa: E402
from helpers.viewer_scores import lost_observations, with_published_errors  # noqa: E402
from helpers.yearly_errors import build_yearly_errors  # noqa: E402

VIEWER_DATA_PREFIX = "dev/benchmark/viewer-v2/site-observations-2024-v4.0.0-njord"
FIRST_MODELS = PROCESS_DIRECTORY / "viewer_models.json"
FOLDERS = ("maps", "deep_maps", "scores")
FIRST_MAP_DEPTHS = {"surface", "15m"}


def update(runs: list[str], output: Path, executor: Executor) -> None:
    """Write the data of the present models and of the models of these runs in the folder `output`."""
    client = s3_client()
    present = _read_json(client, f"{VIEWER_DATA_PREFIX}/catalog.json")
    present_models = _present_models(present)
    new_models = {name: model for run in runs for name, model in _models_of_run(client, run).items()}
    models = {
        name: present_models.get(name, {}) | new_models.get(name, {}) for name in sorted({*present_models, *new_models})
    }
    for name, model in models.items():
        missing = [folder for folder in ("maps", "scores", "matchups") if folder not in model]
        if missing:
            sys.exit(f"The runs have no {' and no '.join(missing)} of the new model {name}: nothing was updated.")
    matchups = output / "matchups"
    _write_matchups(models, matchups, executor)
    catalog = build_yearly_errors(str(matchups), output, executor)
    build_position_errors(str(matchups), output / "positions", executor)
    catalog = _checked_catalog(catalog, models)
    lost = lost_observations(catalog)
    _check_lost_observations(lost, max(lost_observations(present).values()), new_models)
    for entry in catalog["models"]:
        model = models[entry["name"]]
        entry |= {folder: model[folder] for folder in FOLDERS if folder in model}
        entry["lost_observations"] = lost[entry["name"]]
    (output / "catalog.json").write_text(json.dumps(catalog, separators=(",", ":")) + "\n")


def _read_json(client, key: str) -> dict:
    return json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())


def _present_models(catalog: dict) -> dict[str, dict]:
    first_models = json.loads(FIRST_MODELS.read_text())
    return {
        model["name"]: {"matchups": f"{VIEWER_DATA_PREFIX}/matchups"}
        | {folder: model[folder] for folder in FOLDERS if folder in model}
        | ({} if "maps" in model else first_models[model["name"]])
        for model in catalog["models"]
    }


def _models_of_run(client, run: str) -> dict[str, dict]:
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{run}/", Delimiter="/")
    names = [folder["Prefix"].split("/")[-2] for page in pages for folder in page.get("CommonPrefixes", [])]
    models = {name: folders for name in names if (folders := _folders_of_model(client, f"{run}/{name}/merged", name))}
    if not models:
        sys.exit(f"No viewer files in {run}: launch it with viewer_parts.")
    print(f"Models of {run}: {', '.join(models)}")
    return models


def _folders_of_model(client, merged: str, name: str) -> dict[str, str]:
    folders = {}
    manifest = f"{merged}/viewer/{name}.viewer-manifest.json"
    if key_exists(client, BUCKET, manifest):
        folders["maps"] = f"{merged}/viewer"
        depths = {variable.get("depth", "surface") for variable in _read_json(client, manifest)["variables"].values()}
        if depths - FIRST_MAP_DEPTHS:
            folders["deep_maps"] = f"{merged}/viewer"
    matchups = f"{merged}/viewer/matchups/global"
    if key_exists(client, BUCKET, f"{matchups}/errors/{name}/index.json"):
        folders |= {"matchups": matchups, "scores": f"{merged}/{name}.global.scores.json"}
    return folders


def _write_matchups(models: dict[str, dict], output: Path, executor: Executor) -> None:
    """The observations stay those of the present data, unless the runs have the errors of all models."""
    present = f"{VIEWER_DATA_PREFIX}/matchups"
    folders = {model["matchups"] for model in models.values()}
    reference = present if present in folders else min(folders)
    download_shard(BUCKET, f"{reference}/observations", output / "observations")
    for name, model in models.items():
        if model["matchups"] == reference:
            download_shard(BUCKET, f"{reference}/errors/{name}", output / "errors" / name)
            continue
        with TemporaryDirectory() as directory:
            source = Path(directory)
            for folder in ("observations", f"errors/{name}"):
                download_shard(BUCKET, f"{model['matchups']}/{folder}", source / folder)
            align_errors(source, name, output, executor)


def _checked_catalog(catalog: dict, models: dict[str, dict]) -> dict:
    with TemporaryDirectory() as directory:
        for model in models.values():
            prefix, name = model["scores"].rsplit("/", 1)
            download_files(BUCKET, prefix, [name], Path(directory))
        catalog, different = with_published_errors(catalog, Path(directory))
    if different:
        sys.exit("\n".join(["These scores are not those of the scores files:", *different]))
    return catalog


def _check_lost_observations(lost: dict[str, int], largest: int, new_models: dict[str, dict]) -> None:
    print("Observations without a value of the model:", json.dumps(lost))
    for name in new_models:
        if lost[name] > max(largest, CHALLENGERS.get(name, {}).get("accepted_lost_observations", 0)):
            sys.exit(
                f"{name} has no value at {lost[name]} observations, the present models at {largest} at most. The map "
                "leaves these observations out for all models. To accept this, write the number as "
                f"accepted_lost_observations of {name} in website/helpers/challenger_metadata.py."
            )


def main() -> None:
    parser = argparse.ArgumentParser(prog="update_viewer_data")
    parser.add_argument("runs", nargs="+", help="output prefixes of evaluation runs with viewer files, later ones win")
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    with ProcessPoolExecutor(2) as executor:
        update(arguments.runs, arguments.output_dir, executor)


if __name__ == "__main__":
    main()
