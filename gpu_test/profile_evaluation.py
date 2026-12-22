# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Run one evaluation of oceanbench as users run it, and write where its time went to a JSON file."""

import json
import os
import sys
import time

from profiler import Profiler, hook_decompression, hook_requests


def print_report(steps):
    categories = sorted({category for step in steps.values() for category in step["wall_by_category"]})
    print("\nPROFILE step | wall s | CPU s | cores | decode CPU s | requests | GB | peak GB | " + " | ".join(categories))
    for name, step in sorted(steps.items(), key=lambda item: -item[1]["wall"]):
        cpu = step["cpu"] + step["children_cpu"]
        shares = [f"{step['wall_by_category'].get(category, 0):.1f}" for category in categories]
        print(
            f"PROFILE {name} | {step['wall']:.1f} | {cpu:.1f} | {cpu / max(step['wall'], 1e-9):.2f}"
            f" | {step['decode_cpu_seconds']:.1f} | {step['requests']} | {step['received_bytes'] / 1e9:.2f}"
            f" | {step['peak_resident_bytes'] / 1e9:.2f} | " + " | ".join(shares)
        )


def main():
    challenger, output = sys.argv[1:3]
    from oceanbench.core import evaluate

    profiler = Profiler()
    hook_requests(profiler)
    hook_decompression(profiler)

    def timed_step(timings, step, function):
        begin = time.perf_counter()
        result = profiler.timed(step, function)
        timings[step] = time.perf_counter() - begin
        return result

    evaluate.timed_step = timed_step
    profiler.start()
    begin = time.perf_counter()
    try:
        evaluate.evaluate_challenger(challenger)
    finally:
        profiler.stop()
        steps = profiler.report()
        document = {
            "challenger": challenger,
            "total_seconds": time.perf_counter() - begin,
            "cpus": os.environ.get("PROFILE_CPUS", ""),
            "dask_workers": os.environ.get("DASK_NUM_WORKERS", ""),
            "stage": os.environ.get("OCEANBENCH_STAGE", ""),
            "start_dates": os.environ.get("OCEANBENCH_START_DATES", ""),
            "steps": steps,
        }
        with open(output, "w") as file:
            json.dump(document, file, indent=1)
        print_report(steps)


if __name__ == "__main__":
    main()
