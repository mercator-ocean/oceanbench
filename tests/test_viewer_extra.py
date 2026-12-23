# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import subprocess
import sys

VIEWER_MODULES = ("pyarrow", "oceanbench.publish", "oceanbench.pyramids")

# Runs in a fresh interpreter where pyarrow cannot be imported, as in a plain install.
_DEFAULT_PATH_SCRIPT = """
import importlib.abc
import sys


class BlockViewerExtra(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "pyarrow":
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None


sys.meta_path.insert(0, BlockViewerExtra())

import oceanbench
import oceanbench.cli
import oceanbench.core.sharding
import oceanbench.metrics

oceanbench.cli._build_parser()
loaded = sorted(
    name for name in sys.modules if any(name == module or name.startswith(module + ".") for module in MODULES)
)
assert not loaded, loaded
print("ok")
"""


def test_the_default_path_never_imports_the_viewer_extra() -> None:
    script = f"MODULES = {VIEWER_MODULES!r}\n{_DEFAULT_PATH_SCRIPT}"
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
