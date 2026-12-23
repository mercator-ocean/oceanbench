# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Memory of a process in GB: what it occupies, and what its program still uses of it.

The difference is memory that the program gave back to the C library, and the C library not to the system."""

import ctypes
from pathlib import Path


class _AllocatorState(ctypes.Structure):
    # struct mallinfo2, https://man7.org/linux/man-pages/man3/mallinfo.3.html
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()
    ]


def resident_memory(process="self"):
    lines = Path(f"/proc/{process}/status").read_text().splitlines()
    return sum(int(line.split()[1]) for line in lines if line.startswith(("RssAnon", "RssShmem"))) * 1024 / 1e9


def allocated_memory():
    state_of_the_allocator = ctypes.CDLL("libc.so.6").mallinfo2
    state_of_the_allocator.restype = _AllocatorState
    state = state_of_the_allocator()
    return (state.uordblks + state.hblkhd) / 1e9
