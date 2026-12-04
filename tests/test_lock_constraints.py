# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _helper():
    spec = importlib.util.spec_from_file_location(
        "lock_constraints", ROOT / "helper_scripts" / "lock_constraints.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_locked_package_is_pinned_to_its_locked_version_with_its_markers():
    lines = _helper().constraints(ROOT / "poetry.lock")
    with open(ROOT / "poetry.lock", "rb") as lock_file:
        packages = tomllib.load(lock_file)["package"]
    assert len(lines) == len(packages)
    pins = {line.split(" ; ")[0] for line in lines}
    assert {f"{package['name']}=={package['version']}" for package in packages} == pins
    assert "xarray==2025.1.2" in pins and "zarr==2.18.4" in pins
    assert any(line.startswith("colorama==") and " ; " in line for line in lines)


def test_the_edito_job_and_the_ci_samples_use_the_same_python():
    def python_pin(path: Path) -> str:
        return next(
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip().startswith("- python")
        )

    assert python_pin(ROOT / "edito/process/environment.yaml") == "- python==3.13.2"
    assert python_pin(ROOT / "conda_environment_test.yaml") == "- python==3.13.2"
