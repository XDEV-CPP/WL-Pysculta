"""BSP-tree constructive solid geometry (union / difference / intersection).

Polygons are kept as plain Python tuples so the inner loop avoids NumPy call
overhead; NumPy is used only at the mesh boundaries.  Same algorithm family as
csg.js: polygon-plane splitting plus tree clipping.
"""

from __future__ import annotations

import math
import sys
from typing import Iterable

import numpy as np

from .mesh import DEFAULT_MATERIAL, Mesh

sys.setrecursionlimit(20000)

COPLANAR = 0
FRONT = 1
BACK = 2
SPANNING = 3

_EPS = 1e-6
DENSE_UNION_LIMIT = 320


def set_epsilon(scale: float) -> None:
    global _EPS
    _EPS = max(1e-12, abs(scale) * 1e-7)


def get_epsilon() -> float:
    return _EPS


def _area_ok(points: list[tuple[float, float, float]]) -> bool:
    """Reject only exactly degenerate polygons (slivers are kept: they close the surface)."""
    n = len(points)
    if n < 3:
        return False
    nx = ny = nz = 0.0
    for i in range(n):
        x1, y1, z1 = points[i]
        x2, y2, z2 = points[(i + 1) % n]
        nx += y1 * z2 - z1 * y2
        ny += z1 * x2 - x1 * z2
        nz += x1 * y2 - y1 * x2
    return (nx * nx + ny * ny + nz * nz) > 1e-30


class Poly:
    """A convex planar polygon (tuple points) with a material tag."""

    __slots__ = ("pts", "mat", "_plane", "_centroid")

    def __init__(self, pts: list[tuple[float, float, float]], mat: int):
        self.pts = pts
        self.mat = mat
        self._plane: tuple[float, float, float, float] | None = None
        self._centroid: tuple[float, float, float] | None = None

    def __repr__(self) -> str:  # pragma: no cover
        return f"Poly({len(self.pts)} pts, mat={self.mat})"

    @property
    def centroid(self) -> tuple[float, float, float]:
        if self._centroid is None:
            n = len(self.pts)
            sx = sy = sz = 0.0
            for x, y, z in self.pts:
                sx += x
                sy += y
                sz += z
            self._centroid = (sx / n, sy / n, sz / n)
        return self._centroid

    def plane(self) -> tuple[float, float, float, float]:
        if self._plane is None:
            pts = self.pts
            n = len(pts)
            nx = ny = nz = 0.0
            for i in range(n):
                x1, y1, z1 = pts[i]
                x2, y2, z2 = pts[(i + 1) % n]
                nx += y1 * z2 - z1 * y2
                ny += z1 * x2 - x1 * z2
                nz += x1 * y2 - y1 * x2
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length < 1e-18:
                self._plane = (0.0, 0.0, 0.0, 0.0)
            else:
                nx, ny, nz = nx / length, ny / length, nz / length
                x0, y0, z0 = pts[0]
                self._plane = (nx, ny, nz, nx * x0 + ny * y0 + nz * z0)
        return self._plane

    def flipped(self) -> "Poly":
        return Poly(list(reversed(self.pts)), self.mat)

    def clone(self) -> "Poly":
        return Poly(list(self.pts), self.mat)


class Node:
    __slots__ = ("plane", "front", "back", "polys", "depth")

    def __init__(self, polys: Iterable[Poly] | None = None, depth: int = 0):
        self.plane: tuple[float, float, float, float] | None = None
        self.front: Node | None = None
        self.back: Node | None = None
        self.polys: list[Poly] = []
        self.depth = depth
        if polys:
            self.build(list(polys))

    # -- tree -------------------------------------------------------------- #
    def invert(self) -> None:
        for poly in self.polys:
            poly.pts.reverse()
            poly._plane = None  # reversed winding flips the cached normal
        if self.plane is not None:
            self.plane = (-self.plane[0], -self.plane[1], -self.plane[2], -self.plane[3])
        if self.front:
            self.front.invert()
        if self.back:
            self.back.invert()
        self.front, self.back = self.back, self.front

    def clip_polygons(self, polys: list[Poly]) -> list[Poly]:
        if self.plane is None:
            return list(polys)
        front: list[Poly] = []
        back: list[Poly] = []
        for poly in polys:
            self._split(poly, front, back, front, back)
        if self.front:
            front = self.front.clip_polygons(front)
        if self.back:
            back = self.back.clip_polygons(back)
        else:
            back = []
        return front + back

    def clip_to(self, other: "Node") -> None:
        self.polys = other.clip_polygons(self.polys)
        if self.front:
            self.front.clip_to(other)
        if self.back:
            self.back.clip_to(other)

    def all_polygons(self) -> list[Poly]:
        out = list(self.polys)
        if self.front:
            out.extend(self.front.all_polygons())
        if self.back:
            out.extend(self.back.all_polygons())
        return out

    def _choose_plane(self, polys: list[Poly]) -> tuple[tuple[float, float, float, float], int]:
        """Pick the candidate plane that splits the fewest polygons.

        Coplanar-heavy meshes (threads, tessellated cylinders) explode into
        slivers when a plane cuts most of them, so spans dominate the score.
        """
        count = len(polys)
        if count < 24:
            return polys[0].plane(), 0
        candidates = 6 if count <= 200 else 3
        step = max(1, count // candidates)
        # score candidates on a bounded sample so large meshes stay fast
        sample = polys if count <= 200 else [polys[i] for i in range(0, count, max(1, count // 120))]
        best = None
        for idx in range(0, count, step):
            nx, ny, nz, w = polys[idx].plane()
            if nx == 0.0 and ny == 0.0 and nz == 0.0:
                continue
            front = back = span = 0
            for poly in sample:
                has_f = has_b = False
                for x, y, z in poly.pts:
                    d = nx * x + ny * y + nz * z - w
                    if d > _EPS:
                        has_f = True
                    elif d < -_EPS:
                        has_b = True
                    if has_f and has_b:
                        break
                if has_f and has_b:
                    span += 1
                elif has_f:
                    front += 1
                elif has_b:
                    back += 1
            score = span * 8 + abs(front - back)
            if best is None or score < best[0]:
                best = (score, (nx, ny, nz, w))
        if best is None:
            return polys[0].plane(), 0
        return best[1], 0

    def build(self, polys: list[Poly]) -> None:
        if not polys:
            return
        if self.plane is None:
            plane, _idx = self._choose_plane(polys)
            if plane[0] == 0.0 and plane[1] == 0.0 and plane[2] == 0.0:
                polys = [p for p in polys if p.plane()[0:3] != (0.0, 0.0, 0.0)]
                if not polys:
                    return
                plane = polys[0].plane()
            self.plane = plane
        if self.depth > 400:
            self.polys.extend(polys)
            return
        front: list[Poly] = []
        back: list[Poly] = []
        for poly in polys:
            self._split(poly, self.polys, self.polys, front, back)
        if front:
            if self.front is None:
                self.front = Node(depth=self.depth + 1)
            self.front.build(front)
        if back:
            if self.back is None:
                self.back = Node(depth=self.depth + 1)
            self.back.build(back)

    # -- splitting --------------------------------------------------------- #
    def _split(self, poly: Poly, coplanar_front: list[Poly], coplanar_back: list[Poly],
               front: list[Poly], back: list[Poly]) -> None:
        nx, ny, nz, w = self.plane  # type: ignore[misc]
        eps = _EPS
        pts = poly.pts
        dists = [nx * x + ny * y + nz * z - w for x, y, z in pts]
        dmin = min(dists)
        dmax = max(dists)
        if dmax < -eps:
            back.append(poly)
            return
        if dmin > eps:
            front.append(poly)
            return
        if dmin >= -eps and dmax <= eps:
            px, py, pz = poly.plane()[0:3]
            if nx * px + ny * py + nz * pz > 0:
                coplanar_front.append(poly)
            else:
                coplanar_back.append(poly)
            return

        count = len(pts)
        types = []
        for t in dists:
            if t < -eps:
                types.append(BACK)
            elif t > eps:
                types.append(FRONT)
            else:
                types.append(COPLANAR)
        f_pts: list[tuple[float, float, float]] = []
        b_pts: list[tuple[float, float, float]] = []
        for i in range(count):
            j = (i + 1) % count
            ti, tj = types[i], types[j]
            pi, pj = pts[i], pts[j]
            if ti != BACK:
                f_pts.append(pi)
            if ti != FRONT:
                b_pts.append(pi)
            if (ti | tj) == SPANNING:
                denom = dists[i] - dists[j]
                if abs(denom) > 1e-18:
                    t = dists[i] / denom
                    v = (pi[0] + (pj[0] - pi[0]) * t,
                         pi[1] + (pj[1] - pi[1]) * t,
                         pi[2] + (pj[2] - pi[2]) * t)
                    f_pts.append(v)
                    b_pts.append(v)
        if len(f_pts) >= 3 and _area_ok(f_pts):
            front.append(Poly(f_pts, poly.mat))
        if len(b_pts) >= 3 and _area_ok(b_pts):
            back.append(Poly(b_pts, poly.mat))


# --------------------------------------------------------------------------- #
# Mesh <-> polygon conversion
# --------------------------------------------------------------------------- #


def mesh_to_polys(mesh: Mesh, id_offset: int = 0) -> tuple[list[Poly], dict[int, dict]]:
    polys: list[Poly] = []
    mats: dict[int, dict] = {}
    verts = mesh.verts
    for f, m in zip(mesh.faces, mesh.mats):
        if len(f) < 3:
            continue
        pts = [(float(verts[i][0]), float(verts[i][1]), float(verts[i][2])) for i in f]
        if not _area_ok(pts):
            continue
        key = id_offset + int(m)
        mats[key] = mesh.materials[int(m)]
        polys.append(Poly(pts, key))
    return polys, mats


def polys_to_mesh(polys: list[Poly], mats: dict[int, dict], tol: float) -> Mesh:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    mat_ids: list[int] = []
    index: dict[tuple[int, int, int], int] = {}
    materials: list[dict] = []
    mat_lookup: dict[int, int] = {}
    inv_tol = 1.0 / tol
    for poly in polys:
        if len(poly.pts) < 3:
            continue
        idx: list[int] = []
        for x, y, z in poly.pts:
            key = (int(round(x * inv_tol)), int(round(y * inv_tol)), int(round(z * inv_tol)))
            vi = index.get(key)
            if vi is None:
                vi = len(verts)
                index[key] = vi
                verts.append((x, y, z))
            idx.append(vi)
        dedup: list[int] = []
        for i in idx:
            if not dedup or dedup[-1] != i:
                dedup.append(i)
        while len(dedup) > 2 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) < 3:
            continue
        if poly.mat not in mat_lookup:
            mat_lookup[poly.mat] = len(materials)
            materials.append(dict(mats.get(poly.mat, DEFAULT_MATERIAL)))
        faces.append(tuple(dedup))
        mat_ids.append(mat_lookup[poly.mat])
    if not materials:
        materials = [dict(DEFAULT_MATERIAL)]
    array = np.array(verts, dtype=float) if verts else np.zeros((0, 3))
    return Mesh(array, faces, mat_ids, materials)


def _bbox_overlap(a: Mesh, b: Mesh) -> bool:
    if a.is_empty() or b.is_empty():
        return False
    alo, ahi = a.bbox()
    blo, bhi = b.bbox()
    eps = max(a.diag(), b.diag(), 1e-9) * 1e-9
    return bool(np.all(alo - eps <= bhi) and np.all(blo - eps <= ahi))


def _poly_bounds(poly: Poly) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs = [p[0] for p in poly.pts]
    ys = [p[1] for p in poly.pts]
    zs = [p[2] for p in poly.pts]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _localize(polys: list[Poly], lo, hi) -> tuple[list[Poly], list[Poly]]:
    """Split polygons into the ones near the other operand and the rest.

    Booleans only need the polygons that can possibly interact, which keeps the
    BSP trees small on assemblies where two parts touch in one place.
    """
    near: list[Poly] = []
    far: list[Poly] = []
    for poly in polys:
        pmin, pmax = _poly_bounds(poly)
        if (pmin[0] <= hi[0] and pmax[0] >= lo[0]
                and pmin[1] <= hi[1] and pmax[1] >= lo[1]
                and pmin[2] <= hi[2] and pmax[2] >= lo[2]):
            near.append(poly)
        else:
            far.append(poly)
    return near, far


def _bsp_union(pa: list[Poly], pb: list[Poly]) -> list[Poly]:
    A = Node(pa)
    B = Node(pb)
    A.clip_to(B)
    B.clip_to(A)
    B.invert()
    B.clip_to(A)
    B.invert()
    A.build(B.all_polygons())
    return A.all_polygons()


def _bsp_difference(pa: list[Poly], pb: list[Poly]) -> list[Poly]:
    A = Node(pa)
    B = Node(pb)
    A.invert()
    A.clip_to(B)
    B.clip_to(A)
    B.invert()
    B.clip_to(A)
    B.invert()
    A.build(B.all_polygons())
    A.invert()
    return A.all_polygons()


def _bsp_intersection(pa: list[Poly], pb: list[Poly]) -> list[Poly]:
    A = Node(pa)
    B = Node(pb)
    A.invert()
    B.clip_to(A)
    B.invert()
    A.clip_to(B)
    B.clip_to(A)
    A.build(B.all_polygons())
    A.invert()
    return A.all_polygons()


def _finish(polys: list[Poly], mats: dict[int, dict], scale: float) -> Mesh:
    tol = max(scale, 1e-9) * 1e-7
    mesh = polys_to_mesh(polys, mats, tol)
    mesh = mesh.welded(tol)
    mesh = mesh.repair_tjunctions(tol)
    mesh = mesh.welded(tol * 0.5)
    if not mesh.is_empty() and mesh.invariants()["boundary_edges"] > 0:
        # near-tangent splits can leave hairline gaps: heal once with a looser weld
        healed = mesh.welded(tol * 20.0).repair_tjunctions(tol * 20.0).welded(tol * 5.0)
        if healed.invariants()["boundary_edges"] < mesh.invariants()["boundary_edges"]:
            mesh = healed
    return mesh


def _prepare(a: Mesh, b: Mesh) -> tuple[list[Poly], list[Poly], dict[int, dict], float]:
    scale = max(a.diag(), b.diag(), 1e-9)
    set_epsilon(scale)
    pa, ma = mesh_to_polys(a, 0)
    pb, mb = mesh_to_polys(b, 1 << 20)
    mats = dict(ma)
    mats.update(mb)
    return pa, pb, mats, scale


def union(a: Mesh, b: Mesh) -> Mesh:
    if a.is_empty():
        return b.copy()
    if b.is_empty():
        return a.copy()
    if not _bbox_overlap(a, b):
        return a.merged(b)
    # A pure-Python BSP explodes on dense meshes (threads, subdivided parts).
    # Past this budget the parts are merged instead: the result is still closed,
    # but overlapping material is counted twice.
    if max(len(a.faces), len(b.faces)) > DENSE_UNION_LIMIT:
        out = a.merged(b)
        out.tags["union_merged"] = True
        return out
    pa, pb, mats, scale = _prepare(a, b)
    polys = _bsp_union(pa, pb)
    return _finish(polys, mats, scale)


def difference(a: Mesh, b: Mesh) -> Mesh:
    if a.is_empty():
        return a.copy()
    if b.is_empty():
        return a.copy()
    if not _bbox_overlap(a, b):
        return a.copy()
    pa, pb, mats, scale = _prepare(a, b)
    polys = _bsp_difference(pa, pb)
    return _finish(polys, mats, scale)


def intersection(a: Mesh, b: Mesh) -> Mesh:
    if a.is_empty() or b.is_empty():
        return Mesh.empty()
    if not _bbox_overlap(a, b):
        return Mesh.empty()
    pa, pb, mats, scale = _prepare(a, b)
    polys = _bsp_intersection(pa, pb)
    return _finish(polys, mats, scale)


def union_all(meshes: Iterable[Mesh]) -> Mesh:
    items = [m for m in meshes if not m.is_empty()]
    if not items:
        return Mesh.empty()
    result = items[0]
    for other in items[1:]:
        result = union(result, other)
    return result
