# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qs

import pytest

INTERACTIVE_SCORES_PATH = Path(__file__).resolve().parents[1] / "website" / "interactive-scores.js"
TEMPERATURE = "sea_water_potential_temperature"
NODE_SCRIPT = """
const vm = require("vm");
globalThis.document = { readyState: "loading", addEventListener() {} };
vm.runInThisContext(require("fs").readFileSync(process.argv[1], "utf8"));
globalThis.request = JSON.parse(require("fs").readFileSync(0, "utf8"));
const href = vm.runInThisContext(`
  parsedData = { sections: { observations: { depth_metric: "observations" } } };
  activeVersion = resolveDefaultVersion(parsedData);
  viewerCatalog = {
    datasets: new Map(request.datasets.map((slug) => [slug, { slug }])),
    insights: { datasets: { [request.dataset]: { global: { class4_matchups: true } } } },
    manifests: new Map([[request.dataset, { variables: { [request.variable]: {} }, lead_days: [1, 5] }]]),
  };
  viewerCellHref(request.dataset, "global", request.metric, "Surface", "temperature", "5");
`);
process.stdout.write(JSON.stringify(href));
"""

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _linked_datasets(dataset: str, metric: str, catalog: list[str]) -> list[str] | None:
    request = {"dataset": dataset, "metric": metric, "datasets": catalog, "variable": TEMPERATURE}
    completed = subprocess.run(
        ["node", "-e", NODE_SCRIPT, str(INTERACTIVE_SCORES_PATH)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    href = json.loads(completed.stdout)
    if href is None:
        return None
    parameters = parse_qs(href.partition("#")[2])
    return [parameters[panel][0].split(",")[0] for panel in ("p0", "p1") if panel in parameters]


@pytest.mark.parametrize(
    ("dataset", "metric", "catalog", "expected"),
    [
        ("wenhai", "rmsd_variables_glo12", ["wenhai", "glo12", "glo12_analysis"], ["wenhai", "glo12_analysis"]),
        ("wenhai", "rmsd_variables_glo12", ["wenhai", "glo12"], None),
        ("wenhai_1_degree", "rmsd_variables_glo12", ["wenhai_1_degree", "glo12_1_degree", "glo12_analysis"], None),
        (
            "wenhai_1_degree",
            "rmsd_variables_glo12",
            ["wenhai_1_degree", "glo12_analysis_1_degree"],
            ["wenhai_1_degree", "glo12_analysis_1_degree"],
        ),
        ("glo12_analysis", "rmsd_variables_glo12", ["glo12_analysis"], None),
        ("wenhai", "rmsd_variables_glorys", ["wenhai", "glorys"], ["wenhai", "glorys"]),
        ("wenhai", "observations", ["wenhai", "glo12_analysis"], ["wenhai"]),
    ],
)
def test_a_score_links_to_the_dataset_it_was_computed_against(dataset, metric, catalog, expected):
    assert _linked_datasets(dataset, metric, catalog) == expected
