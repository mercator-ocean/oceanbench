# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Show what nvCOMP says of a damaged LZ4 stream."""

import cupy
import numpy
from nvidia import nvcomp
from numcodecs.lz4 import LZ4

values = numpy.repeat(numpy.arange(20_000, dtype="i4"), 4).view("u1")
good = numpy.frombuffer(LZ4().encode(values), dtype="u1")[4:]
damaged = numpy.concatenate([good[: good.size // 2], numpy.full(good.size - good.size // 2, 255, dtype="u1")])
queue = cupy.cuda.get_current_stream().ptr
codec = nvcomp.Codec(algorithm="LZ4", bitstream_kind=nvcomp.BitstreamKind.RAW, cuda_stream=queue)

for with_out in (True, False):
    source = cupy.asarray(numpy.concatenate([good, damaged]))
    target = cupy.zeros(2 * values.size, dtype="u1")
    compressed = nvcomp.as_arrays(source, [0, good.size], [good.size, good.size], queue)
    outputs = nvcomp.as_arrays(target, [0, values.size], [values.size, values.size], queue)
    try:
        result = codec.decode(compressed, out=outputs) if with_out else codec.decode(compressed)
    except Exception as error:
        print(with_out, "raised", repr(error)[:300])
        continue
    print(with_out, type(result))
    for name, arrays in (("result", result), ("outputs", outputs)):
        for array in arrays or []:
            print(name, array.size, array.buffer_size, array.capacity, array.shape)
    print("good is right", bool((target[: values.size] == cupy.asarray(values)).all()))
