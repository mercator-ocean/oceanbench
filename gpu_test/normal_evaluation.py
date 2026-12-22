# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python normal_evaluation.py CHALLENGER_FILE: the evaluation of OceanBench, its scores in the current folder."""

import resource
import sys
import time

from oceanbench.core.evaluate import evaluate_challenger

if __name__ == "__main__":
    began = time.perf_counter()
    evaluate_challenger(sys.argv[1])
    print(
        f"total {time.perf_counter() - began:.1f} s, processor {time.process_time():.1f} s,",
        f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9:.2f} GB",
    )
