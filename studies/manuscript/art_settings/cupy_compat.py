"""
Lets the reference ART's CUDA kernels compile with the CuPy wheels this repository uses, which differ
from the toolchain they were written against. Importing it patches ``cupy.RawModule`` so that every
module compiles

- as C++17, which the CCCL headers bundled with recent CuPy require (the reference asks for C++11);
- with the nvidia-curand wheel's include directory, which CuPy's compiler does not search;
- with stand-ins for ``math.h`` and ``stddef.h``, which NVRTC does not ship: the kernels use only
  device functions that NVRTC provides without a header, and the ``INFINITY`` and ``HUGE_VAL``
  macros, which the stand-in defines.

The kernels' code is unchanged. Load it before the reference's GPU path runs, in a driver
(``import cupy_compat``) or under pytest (``-p cupy_compat`` with this folder on the path).
"""

import tempfile
from pathlib import Path

import cupy
import nvidia.curand

STANDINS = {
    "math.h": "#pragma once\n#define INFINITY __int_as_float(0x7f800000)\n"
              "#define HUGE_VAL __longlong_as_double(0x7ff0000000000000LL)\n",
    "stddef.h": "#pragma once\n",
}
_folder = Path(tempfile.mkdtemp(prefix="cupy_compat_"))
for name, text in STANDINS.items():
    (_folder / name).write_text(text)
INCLUDES = ("-I" + str(Path(nvidia.curand.__path__[0]) / "include"), "-I" + str(_folder))
_RawModule = cupy.RawModule


class RawModule(_RawModule):
    def __init__(self, *args, options=(), **kwargs):
        options = tuple(o for o in options if not o.startswith("--std=")) + ("--std=c++17",) + INCLUDES
        super().__init__(*args, options=options, **kwargs)


cupy.RawModule = RawModule
