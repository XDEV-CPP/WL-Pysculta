"""Shared numeric helpers, unit table and deterministic randomness.

Pure Python + NumPy.  Everything here is unit-agnostic: the scene carries the
model unit, geometry is always expressed in model units.
"""

from __future__ import annotations

import math
import struct
from typing import Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #

_UNIT_TABLE: dict[str, tuple[float, str]] = {
    "um": (1e-6, "micron"),
    "mm": (1e-3, "millimeter"),
    "cm": (1e-2, "centimeter"),
    "m": (1.0, "meter"),
    "in": (0.0254, "inch"),
    "ft": (0.3048, "foot"),
}

_UNIT_ALIASES: dict[str, str] = {
    "um": "um",
    "micron": "um",
    "microns": "um",
    "micrometer": "um",
    "micrometers": "um",
    "micrometre": "um",
    "micrometres": "um",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "ft": "ft",
    "foot": "ft",
    "feet": "ft",
}


class UnitError(ValueError):
    """Raised for an unknown unit symbol."""


def normalize_unit(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _UNIT_ALIASES:
        raise UnitError(f"unknown unit '{name}' (expected m|cm|mm|um|in|ft)")
    return _UNIT_ALIASES[key]


def meters_per_unit(name: str) -> float:
    return _UNIT_TABLE[normalize_unit(name)][0]


def unit_3mf(name: str) -> str:
    return _UNIT_TABLE[normalize_unit(name)][1]


# --------------------------------------------------------------------------- #
# Scalar maths shared by the language and the kernel
# --------------------------------------------------------------------------- #


def finite(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError(f"value is not finite: {x}")
    return 0.0 if x == 0.0 else x


def clamp(x: float, lo: float, hi: float) -> float:
    if lo > hi:
        raise ValueError(f"clamp: lo ({lo}) > hi ({hi})")
    return min(max(x, lo), hi)


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def _f64_bits(x: float) -> int:
    if x == 0.0:
        x = 0.0
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def rand(i: float, seed: float = 0) -> float:
    """Deterministic SplitMix64 hash of (i, seed) in [0, 1).

    Mirrors Pysculta's `rand(i, seed=0)`: same inputs give the same number on
    every run, so scattered patterns are reproducible.
    """
    for value, label in ((i, "i"), (seed, "seed")):
        if not float(value).is_integer():
            raise ValueError(f"rand: {label} must be a whole number, got {value}")
        if not (-(2**32) <= float(value) <= 2**32):
            raise ValueError(f"rand: {label} out of range: {value}")
    mixed = _splitmix64(_f64_bits(i) ^ _splitmix64(_f64_bits(seed)))
    return (mixed >> 11) / float(2**53)


def round_half_away(x: float) -> float:
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


def deg2rad(d: float) -> float:
    return d * math.pi / 180.0


# --------------------------------------------------------------------------- #
# Small vector helpers (accept tuples or arrays, return numpy arrays)
# --------------------------------------------------------------------------- #


def as_vec3(value, name: str = "vector") -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value.astype(float).reshape(-1)
        if arr.size != 3:
            raise ValueError(f"{name}: expected 3 numbers, got {arr.size}")
        return arr
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError(f"{name}: expected 3 numbers, got {len(value)}")
        return np.array([float(v) for v in value], dtype=float)
    raise ValueError(f"{name}: expected (x, y, z), got {value!r}")


def as_vec2(value, name: str = "point") -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    raise ValueError(f"{name}: expected (x, y), got {value!r}")


def as_vec_list(value, name: str = "points") -> list[np.ndarray]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name}: expected a list of points")
    return [as_vec3(v, name) for v in value]


def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def normalize(v: np.ndarray, name: str = "vector") -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        raise ValueError(f"{name}: zero-length vector")
    return v / n


def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Z-Y-X intrinsic rotation in degrees (Pysculta applies rot(rx, ry, rz))."""
    ax, ay, az = deg2rad(rx), deg2rad(ry), deg2rad(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return mz @ my @ mx


def fmt_num(x: float) -> str:
    """Compact human number formatting used by observations."""
    if x is None:
        return "-"
    if not math.isfinite(x):
        return str(x)
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    s = f"{x:.6g}"
    return s


def fmt_vec(v: Sequence[float]) -> str:
    return "(" + ", ".join(fmt_num(float(c)) for c in v) + ")"


def fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def chunked(items: Iterable, size: int):
    buf = []
    for item in items:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf
