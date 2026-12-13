"""Semantic selectors: edges for `bevel`, faces for `extrude` / `inset` / `mat`."""

from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh, newell_normal
from .util import normalize


def _dihedral(n1: np.ndarray, n2: np.ndarray) -> float:
    d = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    return math.degrees(math.acos(d))


def edge_table(mesh: Mesh) -> list[dict]:
    """Every unique edge with its adjacent faces, normals and direction."""
    owners: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(mesh.faces):
        n = len(f)
        for i in range(n):
            a, b = f[i], f[(i + 1) % n]
            key = (a, b) if a < b else (b, a)
            owners.setdefault(key, []).append(fi)
    normals = mesh.face_normals()
    centers = mesh.face_centers()
    out: list[dict] = []
    for (a, b), faces in owners.items():
        pa, pb = mesh.verts[a], mesh.verts[b]
        direction = pb - pa
        length = float(np.linalg.norm(direction))
        if length < 1e-12:
            continue
        direction = direction / length
        entry = {
            "a": a,
            "b": b,
            "mid": (pa + pb) / 2.0,
            "dir": direction,
            "faces": faces,
            "normals": [normals[i] for i in faces],
            "convex": True,
        }
        if len(faces) == 2:
            n1, n2 = normals[faces[0]], normals[faces[1]]
            mid = entry["mid"]
            entry["angle"] = _dihedral(n1, n2)
            # Convex only when *both* neighbour centres sit behind the other's
            # plane.  Testing one side alone calls a hole rim convex, because the
            # far face centre is always below the top face plane -- that mistake
            # made `bevel(top_rim)` on a bored part clip the whole solid away.
            entry["convex"] = (float(np.dot(n1, centers[faces[1]] - mid)) < 0
                               and float(np.dot(n2, centers[faces[0]] - mid)) < 0)
        else:
            entry["angle"] = 180.0
        out.append(entry)
    return out


def select_edges(mesh: Mesh, selector) -> list[dict]:
    name = str(selector or "all").strip().lower()
    if ":" in name:
        base, _, arg = name.partition(":")
        if base == "sharp":
            try:
                limit = float(arg)
            except ValueError:
                limit = 30.0
            return [e for e in edge_table(mesh) if 180.0 - e["angle"] >= limit and e["convex"]]
    table = edge_table(mesh)
    lo, hi = mesh.bbox()
    span = max(float(hi[2] - lo[2]), 1e-9)
    tol = max(mesh.diag(), 1e-9) * 1e-6

    if name in ("all", "*", ""):
        return table
    if name == "vertical":
        return [e for e in table if abs(float(e["dir"][2])) > 0.9]
    if name == "horizontal":
        return [e for e in table if abs(float(e["dir"][2])) < 0.1]
    if name == "sharp":
        return [e for e in table if 180.0 - e["angle"] >= 30.0 and e["convex"]]
    if name == "boundary":
        return [e for e in table if len(e["faces"]) == 1]
    if name in ("top_rim", "bottom_rim", "outer_rim"):
        z_target = hi[2] if name == "top_rim" else lo[2]
        rims = [
            e for e in table
            if abs(e["mid"][2] - z_target) <= max(tol, span * 1e-4)
            and abs(float(e["dir"][2])) < 0.5
        ]
        if name != "outer_rim":
            return rims
        top = [e for e in table if abs(e["mid"][2] - hi[2]) <= max(tol, span * 1e-4)
               and abs(float(e["dir"][2])) < 0.5]
        bottom = [e for e in table if abs(e["mid"][2] - lo[2]) <= max(tol, span * 1e-4)
                  and abs(float(e["dir"][2])) < 0.5]
        return top + bottom
    raise ValueError(
        f"unknown edge selector '{selector}' "
        "(use vertical|horizontal|top_rim|bottom_rim|outer_rim|sharp|sharp:<deg>|boundary|all)"
    )


def select_faces(mesh: Mesh, selector) -> list[int]:
    name = str(selector or "all").strip().lower()
    normals = mesh.face_normals()
    centers = mesh.face_centers()
    lo, hi = mesh.bbox()
    tol = max(mesh.diag(), 1e-9) * 1e-5
    if name in ("all", "*", ""):
        return list(range(len(mesh.faces)))
    if name == "top":
        return [i for i in range(len(mesh.faces))
                if float(normals[i][2]) > 0.9 and abs(float(centers[i][2]) - hi[2]) <= tol * 10]
    if name == "bottom":
        return [i for i in range(len(mesh.faces))
                if float(normals[i][2]) < -0.9 and abs(float(centers[i][2]) - lo[2]) <= tol * 10]
    if name == "sides":
        return [i for i in range(len(mesh.faces)) if abs(float(normals[i][2])) < 0.5]
    axes = {"right": (0, 1.0), "left": (0, -1.0), "back": (1, 1.0), "front": (1, -1.0)}
    if name in axes:
        axis, sign = axes[name]
        target = hi[axis] if sign > 0 else lo[axis]
        return [i for i in range(len(mesh.faces))
                if float(normals[i][axis]) * sign > 0.9
                and abs(float(centers[i][axis]) - target) <= tol * 10]
    raise ValueError(f"unknown face selector '{selector}' (use top|bottom|front|back|left|right|sides|all)")


def face_polygon(mesh: Mesh, index: int) -> np.ndarray:
    return mesh.verts[list(mesh.faces[index])]


def polygon_normal(points: np.ndarray) -> np.ndarray:
    return normalize(newell_normal(points))
