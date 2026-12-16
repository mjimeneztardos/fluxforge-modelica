"""Row-major projection of typed Modelica coordinates into a scalar graph."""

from __future__ import annotations
import ctypes as ct
import itertools
import math
from pathlib import Path
from .errors import Unsupported

LIMIT = 2_000_000


def _kernel():
    file = Path(__file__).with_name("_layout.so")
    if not file.exists():
        return None
    try:
        f = ct.CDLL(str(file)).ff_project
    except OSError:
        return None
    sz = ct.c_size_t
    ptr = ct.POINTER(sz)
    f.argtypes = [sz, ptr, ptr, sz, ptr, sz, ptr]
    f.restype = ct.c_int
    return f


_native = _kernel()
ENGINE = "rust" if _native else "python"


def checked(dims):
    if (
        len(dims) > 16
        or any(type(x) != int or x < 0 for x in dims)
        or math.prod(max(1, n) for n in dims) > LIMIT
    ):
        raise Unsupported("invalid or oversized array shape")
    return tuple(dims)


def coordinates(name, dims):
    if not dims:
        return [name]
    return [
        name + "[" + ",".join(map(str, x)) + "]"
        for x in itertools.product(*(range(1, n + 1) for n in checked(dims)))
    ]


def reference(dims, selectors):
    axes = []
    for d, s in zip(dims, selectors, strict=True):
        if s and any(i < 1 or i > d for i in s):
            raise Unsupported("subscript out of bounds")
        axes.append(s or range(1, d + 1))
    for coord in itertools.product(*axes):
        pos = 0
        for d, i in zip(dims, coord):
            pos = pos * d + i - 1
        yield pos


def project(dims, selectors):
    dims = checked(dims)
    if len(selectors) != len(dims):
        raise Unsupported("wrong subscript count")
    lengths = [len(s) for s in selectors]
    count = math.prod(n or d for d, n in zip(dims, lengths))
    if count > LIMIT or sum(lengths) > LIMIT:
        raise Unsupported("oversized projection")
    if _native is None or 0 in dims:
        return tuple(reference(dims, selectors))
    if any(i < 1 or i > LIMIT for s in selectors for i in s):
        raise Unsupported("subscript out of bounds")
    args = tuple(itertools.chain.from_iterable(selectors))
    rank = len(dims)
    buf = ct.c_size_t * rank
    out = (ct.c_size_t * count)()
    if _native(
        rank,
        buf(*dims),
        buf(*lengths),
        len(args),
        (ct.c_size_t * len(args))(*args),
        count,
        out,
    ):
        raise Unsupported("subscript out of bounds")
    return tuple(out)
