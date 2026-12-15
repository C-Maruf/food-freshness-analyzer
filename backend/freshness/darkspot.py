"""Python side of the C++ dark-spot module.

ctypes loads libdarkspot.so and calls the plain-C function
`analyze_dark_spots`. The structs here must match the ones in
cpp/darkspot.cpp field for field, in the same order.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_LIB_NAMES = {"darwin": "libdarkspot.dylib", "win32": "darkspot.dll"}
_LIB_DIR = Path(__file__).parent / "lib"


class _Result(ctypes.Structure):
    _fields_ = [
        ("spot_ratio", ctypes.c_float),
        ("spot_count", ctypes.c_int32),
        ("fruit_pixels", ctypes.c_int32),
        ("spot_pixels", ctypes.c_int32),
        ("median_v", ctypes.c_float),
    ]


class _Params(ctypes.Structure):
    _fields_ = [
        ("dark_factor", ctypes.c_float),
        ("min_spot_frac", ctypes.c_float),
        ("work_size", ctypes.c_int32),
    ]


@dataclass
class DarkSpots:
    ratio: float        # share of the fruit covered by dark spots, 0..1
    count: int
    fruit_pixels: int
    spot_pixels: int
    median_brightness: float
    mask: np.ndarray    # uint8 HxW: 0 background, 1 fruit, 2 dark spot


def _load() -> ctypes.CDLL:
    name = _LIB_NAMES.get(sys.platform, "libdarkspot.so")
    path = Path(os.environ.get("DARKSPOT_LIB", _LIB_DIR / name))
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first:\n"
            "  cmake -S backend/cpp -B backend/cpp/build && cmake --build backend/cpp/build"
        )
    lib = ctypes.CDLL(str(path))
    lib.analyze_dark_spots.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(_Params), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(_Result),
    ]
    lib.analyze_dark_spots.restype = ctypes.c_int
    return lib


_lib: ctypes.CDLL | None = None


def analyze(bgr: np.ndarray, dark_factor: float = 0.62,
            min_spot_frac: float = 0.0015, work_size: int = 384) -> DarkSpots:
    """Run the C++ analysis on an OpenCV-style BGR uint8 image."""
    global _lib
    if _lib is None:
        _lib = _load()
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("expected an HxWx3 uint8 BGR image")

    img = np.ascontiguousarray(bgr)
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    res = _Result()
    params = _Params(dark_factor, min_spot_frac, work_size)
    rc = _lib.analyze_dark_spots(
        img.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, img.strides[0],
        ctypes.byref(params), mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"analyze_dark_spots failed with code {rc}")
    return DarkSpots(res.spot_ratio, res.spot_count, res.fruit_pixels,
                     res.spot_pixels, res.median_v, mask)
