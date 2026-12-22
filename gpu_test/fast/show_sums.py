# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Find which step of the sums of scores.py differs between CuPy and NumPy. Needs a card."""

import cupy
import numpy

from scores import _error_sums


def gap(found, expected) -> str:
    return f"{numpy.abs(cupy.asnumpy(found) - expected).max():.1e}"


if __name__ == "__main__":
    random = numpy.random.default_rng(0)
    weights = random.random(90)
    for shape, ocean_shape in [((2, 3, 4, 90, 180), (4, 90, 180)), ((2, 3, 90, 180), (90, 180)), ((90, 180), (90, 180))]:
        fields = [random.random(shape), random.random(shape), random.random(ocean_shape) > 0.3]
        fields[1][fields[1] < 0.1] = numpy.nan
        on_card = [cupy.asarray(field) for field in fields]
        for on_cpu, on_gpu, sides in zip(_error_sums(numpy), _error_sums(cupy), (fields, fields, fields[1:])):
            rows = on_cpu(*sides)
            rows_on_card = on_gpu(*(on_card if len(sides) == 3 else on_card[1:]))
            copied = cupy.asarray(rows)
            print(
                f"{shape} fused reduction {gap(rows_on_card, rows)}, strides {rows_on_card.strides},",
                f"product with weights {gap(copied @ cupy.asarray(weights), rows @ weights)},",
                f"tensordot {gap(cupy.tensordot(copied, cupy.asarray(weights), 1), rows @ weights)},",
                f"sum of the product {gap((copied * cupy.asarray(weights)).sum(axis=-1), rows @ weights)}",
            )
