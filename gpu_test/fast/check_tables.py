# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The score file of made-up sums has the same rows as the score file given as argument."""

import json
import sys

import numpy
from fast.evaluate import REFERENCES, Model

STARTS, LEADS = 2, 10


def main() -> None:
    with open(sys.argv[1]) as file:
        expected = json.load(file)
    random = numpy.random.default_rng(1)
    model = Model.__new__(Model)
    model.leads = LEADS
    model.variable_sums = {name: random.random((STARTS, LEADS, 5, 6, 3)) for name in REFERENCES}
    model.mixed_layer_sums = {name: random.random((STARTS, LEADS, 3)) for name in REFERENCES}
    model.geostrophic_sums = {name: random.random((STARTS, LEADS, 2, 3)) for name in REFERENCES}
    model.distances = {name: list(random.random((STARTS, LEADS))) for name in REFERENCES}
    tables = model.tables(with_observations=False)
    for name, table in tables.items():
        print(name, table.shape, list(table.columns)[:2], list(table.index)[:2])
    print(len(expected["rows"]), "rows expected with Class IV")


if __name__ == "__main__":
    main()
