"""Primitives: box, cyl, cone, sphere, torus, pipe, gear, extrude2d, revolve,
loft, thread, arc_tube, tube, sweep and text3d.

Every primitive is built in model units, centred on the origin unless `at=` or
`z0=` is given, with Z as the default axis.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .mesh import DEFAULT_MATERIAL, Mesh, polygon_area
from .util import as_vec2, as_vec3, as_vec_list, normalize, rotation_matrix

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _axis_index(axis) -> int:
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key in AXIS_INDEX:
            return AXIS_INDEX[key]
        raise ValueError(f"unknown axis '{axis}' (expected x, y or z)")
    if isinstance(axis, (int, float)) and int(axis) in (0, 1, 2):
        return int(axis)
    raise ValueError(f"unknown axis '{axis}' (expected x, y or z)")


def _axis_rotation(axis_index: int) -> np.ndarray:
    """Rotation taking +Z onto the requested axis."""
    if axis_index == 2:
        return np.eye(3)
    if axis_index == 0:
        return np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def place(mesh: Mesh, at=None, z0=None, rot=None) -> Mesh:
    """Apply rot (degrees), then z0 (bottom alignment), then at (translation)."""
    out = mesh
    if rot is not None:
        rx, ry, rz = (float(rot[0]), float(rot[1]), float(rot[2])) if not np.isscalar(rot) else (0.0, 0.0, float(rot))
        if rx or ry or rz:
            out = out.transformed(rotation_matrix(rx, ry, rz))
    if z0 is not None:
        lo, _hi = out.bbox()
        out = out.translated(np.array([0.0, 0.0, float(z0) - lo[2]]))
    if at is not None:
        out = out.translated(as_vec3(at, "at"))
    return out


def _place_batch(mesh: Mesh, at=None, z0=None, rot=None):
    if isinstance(at, (list, tuple)) and len(at) > 0 and not np.isscalar(at[0]):
        return [place(mesh, a, z0, rot) for a in at]
    return place(mesh, at, z0, rot)


def _ensure_outward(mesh: Mesh) -> Mesh:
    """Flip all faces when the signed volume came out negative."""
    return mesh.flipped() if mesh.volume() < 0 else mesh


def _grid_faces(rings: list[list[int]], close_v: bool = True, close_u: bool = True,
                material: int = 0) -> tuple[list[tuple[int, ...]], list[int]]:
    faces: list[tuple[int, ...]] = []
    mats: list[int] = []
    rows = len(rings)
    cols = len(rings[0]) if rows else 0
    for i in range(rows - 1 if not close_v else rows):
        i2 = (i + 1) % rows
        for j in range(cols if close_u else cols - 1):
            j2 = (j + 1) % cols
            quad = (rings[i][j], rings[i][j2], rings[i2][j2], rings[i2][j])
            dedup: list[int] = []
            for v in quad:
                if not dedup or dedup[-1] != v:
                    dedup.append(v)
            if len(dedup) >= 3:
                faces.append(tuple(dedup))
                mats.append(material)
    return faces, mats


# --------------------------------------------------------------------------- #
# box / cyl / cone / sphere / torus / pipe
# --------------------------------------------------------------------------- #


def box(sx: float, sy: float, sz: float, at=None, z0=None, rot=None):
    sx, sy, sz = float(sx), float(sy), float(sz)
    if sx <= 0 or sy <= 0 or sz <= 0:
        raise ValueError("box: all sides must be positive")
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    verts = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ])
    faces = [
        (0, 3, 2, 1),  # bottom (-Z)
        (4, 5, 6, 7),  # top (+Z)
        (0, 1, 5, 4),  # front (-Y)
        (1, 2, 6, 5),  # right (+X)
        (2, 3, 7, 6),  # back (+Y)
        (3, 0, 4, 7),  # left (-X)
    ]
    mesh = Mesh(verts, faces, [0] * 6, [dict(DEFAULT_MATERIAL)])
    return _place_batch(mesh, at, z0, rot)


def _ring(n: int, r: float, z: float) -> list[np.ndarray]:
    return [np.array([r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z]) for k in range(n)]


def cyl(r: float, h: float, segs: int = 32, axis="z", at=None, z0=None, rot=None):
    r, h = float(r), float(h)
    segs = int(segs)
    if r <= 0 or h <= 0:
        raise ValueError("cyl: radius and height must be positive")
    if not 3 <= segs <= 512:
        raise ValueError("cyl: segs must be within 3..512")
    bottom = _ring(segs, r, -h / 2)
    top = _ring(segs, r, h / 2)
    verts = np.array(bottom + top)
    faces: list[tuple[int, ...]] = []
    for k in range(segs):
        k2 = (k + 1) % segs
        faces.append((k, k2, segs + k2, segs + k))
    faces.append(tuple(range(segs - 1, -1, -1)))          # bottom cap
    faces.append(tuple(range(segs, 2 * segs)))            # top cap
    mesh = Mesh(verts, faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    mesh = mesh.transformed(_axis_rotation(_axis_index(axis)))
    return _place_batch(mesh, at, z0, rot)


def cone(r0: float, r1: float, h: float, segs: int = 32, axis="z", at=None, z0=None, rot=None):
    r0, r1, h = float(r0), float(r1), float(h)
    segs = int(segs)
    if h <= 0:
        raise ValueError("cone: height must be positive")
    if r0 <= 0 and r1 <= 0:
        raise ValueError("cone: at least one radius must be positive")
    if not 3 <= segs <= 512:
        raise ValueError("cone: segs must be within 3..512")
    faces: list[tuple[int, ...]] = []
    if r0 > 0 and r1 > 0:
        bottom = _ring(segs, r0, -h / 2)
        top = _ring(segs, r1, h / 2)
        verts = bottom + top
        for k in range(segs):
            k2 = (k + 1) % segs
            faces.append((k, k2, segs + k2, segs + k))
        faces.append(tuple(range(segs - 1, -1, -1)))
        faces.append(tuple(range(segs, 2 * segs)))
    elif r1 <= 0:
        verts = _ring(segs, r0, -h / 2) + [np.array([0.0, 0.0, h / 2])]
        apex = segs
        for k in range(segs):
            k2 = (k + 1) % segs
            faces.append((k, k2, apex))
        faces.append(tuple(range(segs - 1, -1, -1)))
    else:
        verts = [np.array([0.0, 0.0, -h / 2])] + _ring(segs, r1, h / 2)
        for k in range(segs):
            k2 = (k + 1) % segs
            faces.append((1 + k2, 1 + k, 0))
        faces.append(tuple(range(1, segs + 1)))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    mesh = _ensure_outward(mesh)
    mesh = mesh.transformed(_axis_rotation(_axis_index(axis)))
    return _place_batch(mesh, at, z0, rot)


def sphere(r: float, segs: int = 32, rings: int | None = None, at=None, z0=None, rot=None):
    r = float(r)
    segs = int(segs)
    if r <= 0:
        raise ValueError("sphere: radius must be positive")
    if not 3 <= segs <= 256:
        raise ValueError("sphere: segs must be within 3..256")
    if rings is None:
        rings = max(segs // 2, 12)
    rings = int(rings)
    if not 3 <= rings <= 48:
        raise ValueError("sphere: rings must be within 3..48")
    verts: list[np.ndarray] = [np.array([0.0, 0.0, r])]
    ring_index: list[list[int]] = []
    for i in range(1, rings):
        phi = math.pi * i / rings
        z = r * math.cos(phi)
        rr = r * math.sin(phi)
        row = []
        for k in range(segs):
            theta = 2 * math.pi * k / segs
            row.append(len(verts))
            verts.append(np.array([rr * math.cos(theta), rr * math.sin(theta), z]))
        ring_index.append(row)
    bottom = len(verts)
    verts.append(np.array([0.0, 0.0, -r]))
    faces: list[tuple[int, ...]] = []
    for k in range(segs):
        k2 = (k + 1) % segs
        faces.append((0, ring_index[0][k], ring_index[0][k2]))
    for i in range(len(ring_index) - 1):
        for k in range(segs):
            k2 = (k + 1) % segs
            faces.append((ring_index[i][k], ring_index[i + 1][k], ring_index[i + 1][k2], ring_index[i][k2]))
    for k in range(segs):
        k2 = (k + 1) % segs
        faces.append((bottom, ring_index[-1][k2], ring_index[-1][k]))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    return _place_batch(mesh, at, z0, rot)


def torus(R: float, r: float, segs: int = 32, rings: int | None = None, at=None, z0=None, rot=None):
    R, r = float(R), float(r)
    segs = int(segs)
    if R <= 0 or r <= 0 or r >= R:
        raise ValueError("torus: require 0 < r < R")
    if not 3 <= segs <= 96:
        raise ValueError("torus: segs must be within 3..96")
    if rings is None:
        rings = max(segs // 2, 12)
    rings = int(rings)
    if not 3 <= rings <= 48:
        raise ValueError("torus: rings must be within 3..48")
    verts: list[np.ndarray] = []
    grid: list[list[int]] = []
    for i in range(segs):
        theta = 2 * math.pi * i / segs
        row = []
        for j in range(rings):
            phi = 2 * math.pi * j / rings
            rr = R + r * math.cos(phi)
            row.append(len(verts))
            verts.append(np.array([rr * math.cos(theta), rr * math.sin(theta), r * math.sin(phi)]))
        grid.append(row)
    faces: list[tuple[int, ...]] = []
    for i in range(segs):
        i2 = (i + 1) % segs
        for j in range(rings):
            j2 = (j + 1) % rings
            faces.append((grid[i][j], grid[i2][j], grid[i2][j2], grid[i][j2]))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    return _place_batch(mesh, at, z0, rot)


def pipe(ro: float, ri: float, h: float, segs: int = 32, axis="z", at=None, z0=None, rot=None):
    ro, ri, h = float(ro), float(ri), float(h)
    segs = int(segs)
    if not 0 < ri < ro:
        raise ValueError("pipe: require 0 < ri < ro")
    if h <= 0:
        raise ValueError("pipe: height must be positive")
    if not 3 <= segs <= 128:
        raise ValueError("pipe: segs must be within 3..128")
    outer_b = _ring(segs, ro, -h / 2)
    outer_t = _ring(segs, ro, h / 2)
    inner_b = _ring(segs, ri, -h / 2)
    inner_t = _ring(segs, ri, h / 2)
    verts = np.array(outer_b + inner_b + outer_t + inner_t)
    ob, ib, ot, it = 0, segs, 2 * segs, 3 * segs
    faces: list[tuple[int, ...]] = []
    for k in range(segs):
        k2 = (k + 1) % segs
        faces.append((ob + k, ob + k2, ot + k2, ot + k))       # outer wall
        faces.append((ib + k2, ib + k, it + k, it + k2))       # inner wall (inward)
        faces.append((ot + k, ot + k2, it + k2, it + k))       # top annulus
        faces.append((ob + k2, ob + k, ib + k, ib + k2))       # bottom annulus
    mesh = Mesh(verts, faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    mesh = mesh.transformed(_axis_rotation(_axis_index(axis)))
    return _place_batch(mesh, at, z0, rot)


# --------------------------------------------------------------------------- #
# 2D extrusion (with holes), gear, revolve, loft
# --------------------------------------------------------------------------- #


def _earcut(loops: list[list[tuple[float, float]]]) -> list[tuple[int, int, int]]:
    """Triangulate a polygon with holes; returns indices into the flattened ring."""
    try:
        import mapbox_earcut as _me
    except Exception:  # pragma: no cover - fallback fan triangulation
        flat = [(i, 0.0) for loop in loops for i in loop]
        n = len(flat)
        return [(0, i, i + 1) for i in range(1, n - 1)]
    coords: list[float] = []
    ring_ends: list[int] = []
    for loop in loops:
        for x, y in loop:
            coords.append(float(x))
            coords.append(float(y))
        ring_ends.append(len(loop))
    ring_ends = np.cumsum(np.array(ring_ends, dtype=np.uint32))
    verts = np.array(coords, dtype=np.float64).reshape(-1, 2)
    tris = _me.triangulate_float64(verts, ring_ends)
    return [tuple(int(i) for i in t) for t in tris.reshape(-1, 3)]


def _dedupe_loop(loop: list[tuple[float, float]], tol: float = 1e-9) -> list[tuple[float, float]]:
    """Drop repeated consecutive points (earcut and side walls need clean loops)."""
    out: list[tuple[float, float]] = []
    for p in loop:
        if not out or abs(p[0] - out[-1][0]) > tol or abs(p[1] - out[-1][1]) > tol:
            out.append(p)
    while len(out) > 1 and abs(out[0][0] - out[-1][0]) <= tol and abs(out[0][1] - out[-1][1]) <= tol:
        out.pop()
    return out


def _remove_collinear(loop: list[tuple[float, float]], tol: float = 1e-9) -> list[tuple[float, float]]:
    """Drop points that sit on the straight line between their neighbours."""
    pts = list(loop)
    changed = True
    while changed and len(pts) > 3:
        changed = False
        keep: list[tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            ax, ay = pts[(i - 1) % n]
            bx, by = pts[i]
            cx, cy = pts[(i + 1) % n]
            ux, uy = bx - ax, by - ay
            vx, vy = cx - bx, cy - by
            cross = abs(ux * vy - uy * vx)
            scale = (abs(ux) + abs(uy)) * (abs(vx) + abs(vy))
            if scale > 0 and cross <= tol * scale:
                changed = True
                continue
            keep.append(pts[i])
        if len(keep) < 3:
            break
        pts = keep
    return pts


def _signed_area(points: Sequence[Sequence[float]]) -> float:
    n = len(points)
    total = 0.0
    for i in range(n):
        x1, y1 = points[i][0], points[i][1]
        x2, y2 = points[(i + 1) % n][0], points[(i + 1) % n][1]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def extrude2d(points, z0: float, z1: float, holes=None, at=None, rot=None):
    outer = _remove_collinear(_dedupe_loop([as_vec2(p, "extrude2d point") for p in points]))
    if len(outer) < 3:
        raise ValueError("extrude2d: need at least 3 points")
    z0f, z1f = float(z0), float(z1)
    if z1f == z0f:
        raise ValueError("extrude2d: z0 and z1 must differ")
    if z1f < z0f:
        z0f, z1f = z1f, z0f
    hole_loops: list[list[tuple[float, float]]] = []
    if holes:
        for loop in holes:
            pts = _remove_collinear(_dedupe_loop([as_vec2(p, "extrude2d hole") for p in loop]))
            if len(pts) >= 3:
                hole_loops.append(pts)

    ccw = _signed_area(outer) > 0
    outer_loop = list(outer) if ccw else list(reversed(outer))
    hole_loops = [list(h) if _signed_area(h) < 0 else list(reversed(h)) for h in hole_loops]

    verts: list[np.ndarray] = []
    bottom_index: list[list[int]] = []
    top_index: list[list[int]] = []
    for loop in [outer_loop] + hole_loops:
        row_b, row_t = [], []
        for x, y in loop:
            row_b.append(len(verts))
            verts.append(np.array([x, y, z0f]))
        for x, y in loop:
            row_t.append(len(verts))
            verts.append(np.array([x, y, z1f]))
        bottom_index.append(row_b)
        top_index.append(row_t)

    faces: list[tuple[int, ...]] = []
    # side walls
    for li, loop in enumerate([outer_loop] + hole_loops):
        n = len(loop)
        for k in range(n):
            k2 = (k + 1) % n
            if li == 0:
                faces.append((bottom_index[li][k], bottom_index[li][k2], top_index[li][k2], top_index[li][k]))
            else:
                faces.append((bottom_index[li][k2], bottom_index[li][k], top_index[li][k], top_index[li][k2]))

    # caps
    if not hole_loops:
        faces.append(tuple(reversed(bottom_index[0])))
        faces.append(tuple(top_index[0]))
    else:
        loops2d = [outer_loop] + hole_loops
        tris = _earcut(loops2d)
        total_points = sum(len(loop) for loop in loops2d)
        if len(tris) < total_points - 2 - len(hole_loops):
            raise ValueError(
                "extrude2d: the outline is self-intersecting or degenerate; "
                "cannot triangulate the cap"
            )
        flat_b: list[int] = []
        flat_t: list[int] = []
        for li, loop in enumerate(loops2d):
            flat_b.extend(bottom_index[li])
            flat_t.extend(top_index[li])
        for tri in tris:
            faces.append((flat_b[tri[2]], flat_b[tri[1]], flat_b[tri[0]]))
            faces.append((flat_t[tri[0]], flat_t[tri[1]], flat_t[tri[2]]))

    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    if at is not None or rot is not None:
        mesh = place(mesh, at, None, rot)
    return mesh


def gear(teeth: int, module: float = 1.0, h: float = 1.0, pressure_angle: float = 20.0,
         bore: float = 0.0, segs: int = 6, at=None, z0=None, rot=None):
    teeth = int(teeth)
    module = float(module)
    h = float(h)
    if teeth < 4:
        raise ValueError("gear: teeth must be >= 4")
    if module <= 0 or h <= 0:
        raise ValueError("gear: module and height must be positive")
    alpha = math.radians(float(pressure_angle))
    rp = module * teeth / 2.0
    rb = rp * math.cos(alpha)
    ra = rp + module
    rf = max(rp - 1.25 * module, 0.05 * rp)
    half_pitch = math.pi / (2 * teeth)
    inv_alpha = math.tan(alpha) - alpha

    def inv(t: float) -> float:
        return t - math.atan(t)

    def flank_angle(radius: float) -> float:
        if radius <= rb:
            return half_pitch + inv_alpha
        t = math.sqrt(max((radius / rb) ** 2 - 1.0, 0.0))
        return half_pitch + inv_alpha - inv(t)

    profile: list[tuple[float, float]] = []
    steps = max(int(segs), 3)
    w_root = flank_angle(rf)
    w_tip = flank_angle(ra)

    def polar(angle: float, radius: float) -> tuple[float, float]:
        return (radius * math.cos(angle), radius * math.sin(angle))

    for k in range(teeth):
        phi = 2 * math.pi * k / teeth
        next_phi = 2 * math.pi * (k + 1) / teeth
        radii = list(np.linspace(rf, ra, steps + 1))
        # flank A: increasing radius at decreasing angle
        for r in radii[:-1]:
            profile.append(polar(phi - flank_angle(r), r))
        # tip arc
        for t in np.linspace(phi - w_tip, phi + w_tip, 4)[1:-1]:
            profile.append(polar(float(t), ra))
        # flank B: decreasing radius at increasing angle
        for r in reversed(radii[1:]):
            profile.append(polar(phi + flank_angle(r), r))
        # root arc across the gap to the next tooth
        for t in np.linspace(phi + w_root, next_phi - w_root, 4)[1:-1]:
            profile.append(polar(float(t), rf))
    mesh = extrude2d(profile, 0.0, h)
    if bore and float(bore) > 0:
        hole = [
            (float(bore) / 2.0 * math.cos(2 * math.pi * k / 40),
             float(bore) / 2.0 * math.sin(2 * math.pi * k / 40))
            for k in range(40)
        ]
        mesh = extrude2d(profile, 0.0, h, holes=[hole])
    mesh = place(mesh, None, z0 if z0 is not None else None, None)
    if at is not None or rot is not None:
        mesh = place(mesh, at, None, rot)
    return mesh


def revolve(profile, segs: int = 32, at=None, z0=None, rot=None):
    pts = [as_vec2(p, "revolve point") for p in profile]
    segs = int(segs)
    if len(pts) < 2:
        raise ValueError("revolve: profile needs at least 2 points")
    if not 3 <= segs <= 128:
        raise ValueError("revolve: segs must be within 3..128")
    # The profile is a *closed* loop in the (r, z) half-plane, so the segment from
    # the last point back to the first has to be swept too.  Profiles that touch
    # the axis close there on their own (every vertex on r=0 welds to one point)
    # and the wrap face degenerates away, which is exactly what we want.
    if len(pts) > 2 and abs(pts[0][0] - pts[-1][0]) < 1e-12 and abs(pts[0][1] - pts[-1][1]) < 1e-12:
        pts = pts[:-1]
    verts: list[np.ndarray] = []
    grid: list[list[int]] = []
    for k in range(segs):
        theta = 2 * math.pi * k / segs
        row = []
        for r, z in pts:
            row.append(len(verts))
            verts.append(np.array([r * math.cos(theta), r * math.sin(theta), z]))
        grid.append(row)
    n = len(pts)
    # Sweeping a (r, z) loop around +Z maps a counter-clockwise profile in that
    # plane to inward-facing normals, so the winding is flipped when the profile
    # is counter-clockwise.  Getting this wrong yields a watertight but inverted
    # solid whose volume comes out negative (then reported as |vol| with holes).
    signed = 0.0
    for i in range(n):
        r0, z0p = pts[i]
        r1, z1p = pts[(i + 1) % n]
        signed += r0 * z1p - r1 * z0p
    flip = signed > 0
    faces: list[tuple[int, ...]] = []
    for k in range(segs):
        k2 = (k + 1) % segs
        for j in range(n):
            j2 = (j + 1) % n
            quad = (grid[k][j], grid[k2][j], grid[k2][j2], grid[k][j2])
            dedup: list[int] = []
            for v in quad:
                if not dedup or dedup[-1] != v:
                    dedup.append(v)
            while len(dedup) > 1 and dedup[0] == dedup[-1]:
                dedup.pop()
            if len(dedup) < 3:
                continue
            faces.append(tuple(reversed(dedup)) if flip else tuple(dedup))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    mesh = mesh.welded()
    return _place_batch(mesh, at, z0, rot)


def _resample_loop(loop: list[tuple[float, float]], n: int) -> list[tuple[float, float]]:
    pts = np.array(loop, dtype=float)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return list(loop)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for i in range(n):
        target = total * i / n
        j = int(np.searchsorted(cum, target, side="right") - 1)
        j = min(j, len(seg) - 1)
        t = (target - cum[j]) / seg[j] if seg[j] > 0 else 0.0
        p = closed[j] + (closed[j + 1] - closed[j]) * t
        out.append((float(p[0]), float(p[1])))
    return out


def loft(sections, segs: int = 24, exact: bool = False, at=None, z0=None, rot=None):
    if not sections or len(sections) < 2:
        raise ValueError("loft: need at least 2 sections")
    parsed: list[tuple[float, list[tuple[float, float]]]] = []
    for item in sections:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("loft: each section is (z, [(x, y), ...])")
        z = float(item[0])
        loop = [as_vec2(p, "loft point") for p in item[1]]
        if len(loop) < 3:
            raise ValueError("loft: each section needs at least 3 points")
        parsed.append((z, loop))
    counts = {len(loop) for _z, loop in parsed}
    if len(counts) > 1:
        if exact:
            raise ValueError("loft: sections have different vertex counts (exact=true)")
        segs = int(segs)
        if not 8 <= segs <= 128:
            raise ValueError("loft: segs must be within 8..128")
        parsed = [(z, _resample_loop(loop, segs)) for z, loop in parsed]

    n = len(parsed[0][1])
    verts: list[np.ndarray] = []
    grid: list[list[int]] = []
    for z, loop in parsed:
        row = []
        for x, y in loop:
            row.append(len(verts))
            verts.append(np.array([x, y, z]))
        grid.append(row)
    faces: list[tuple[int, ...]] = []
    for i in range(len(grid) - 1):
        for j in range(n):
            j2 = (j + 1) % n
            faces.append((grid[i][j], grid[i][j2], grid[i + 1][j2], grid[i + 1][j]))
    faces.append(tuple(reversed(grid[0])))
    faces.append(tuple(grid[-1]))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    mesh = mesh.welded()
    return _place_batch(mesh, at, z0, rot)


# --------------------------------------------------------------------------- #
# sweeps: arc_tube, tube, thread
# --------------------------------------------------------------------------- #


def _perp_basis(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0]) if abs(float(t[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(t, ref)
    if float(np.linalg.norm(u)) < 1e-9:
        u = np.cross(t, np.array([0.0, 1.0, 0.0]))
    u = normalize(u)
    return u, np.cross(t, u)


def _sweep_solid(path: list[np.ndarray], radius: float, segs: int = 16) -> Mesh:
    if len(path) < 2:
        raise ValueError("sweep: path needs at least 2 points")
    segs = int(segs)
    n = len(path)
    tangents: list[np.ndarray] = []
    for i in range(n):
        if i == 0:
            t = path[1] - path[0]
        elif i == n - 1:
            t = path[-1] - path[-2]
        else:
            t = path[i + 1] - path[i - 1]
        tangents.append(normalize(t))

    u, _v = _perp_basis(tangents[0])
    verts: list[np.ndarray] = []
    grid: list[list[int]] = []
    for i, p in enumerate(path):
        t = tangents[i]
        u = u - t * float(np.dot(u, t))
        if float(np.linalg.norm(u)) < 1e-9:
            u, _v = _perp_basis(t)
        u = normalize(u)
        v = np.cross(t, u)
        row = []
        for k in range(segs):
            a = 2 * math.pi * k / segs
            row.append(len(verts))
            verts.append(p + u * (radius * math.cos(a)) + v * (radius * math.sin(a)))
        grid.append(row)
    faces: list[tuple[int, ...]] = []
    for i in range(len(grid) - 1):
        for j in range(segs):
            j2 = (j + 1) % segs
            faces.append((grid[i][j], grid[i][j2], grid[i + 1][j2], grid[i + 1][j]))
    faces.append(tuple(reversed(grid[0])))
    faces.append(tuple(grid[-1]))
    return _ensure_outward(Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)]))


def arc_tube(center=(0.0, 0.0, 0.0), rx: float = 1.0, rz: float = 1.0,
             start: float = -90.0, end: float = 90.0, r: float = 0.08,
             segs: int = 12, steps: int = 28, at=None, z0=None, rot=None):
    c = as_vec3(center, "arc_tube center")
    rx, rz, r = float(rx), float(rz), float(r)
    if r <= 0:
        raise ValueError("arc_tube: tube radius must be positive")
    a0, a1 = math.radians(float(start)), math.radians(float(end))
    path = []
    for i in range(int(steps) + 1):
        a = a0 + (a1 - a0) * i / int(steps)
        path.append(c + np.array([rx * math.cos(a), 0.0, rz * math.sin(a)]))
    mesh = _sweep_solid(path, r, segs=int(segs))
    return _place_batch(mesh, at, z0, rot)


def tube(points, r: float = 0.08, segs: int = 12, at=None, z0=None, rot=None):
    path = as_vec_list(points, "tube path")
    mesh = _sweep_solid(path, float(r), segs=int(segs))
    return _place_batch(mesh, at, z0, rot)


def thread(r0: float, r1: float, pitch: float, turns: float, segs: int = 20,
           steps_per_turn: int = 10, at=None, z0=None, rot=None):
    """Helical screw thread built as a modulated surface of revolution.

    The radius at (theta, z) follows a trapezoidal helical ridge, so the result
    is watertight by construction and needs no boolean union with a core.
    """
    r0, r1, pitch, turns = float(r0), float(r1), float(pitch), float(turns)
    if not 0 < r0 < r1:
        raise ValueError("thread: require 0 < r0 < r1")
    if pitch <= 0 or turns <= 0:
        raise ValueError("thread: pitch and turns must be positive")
    segs = int(segs)
    if not 8 <= segs <= 256:
        raise ValueError("thread: segs must be within 8..256")
    height = pitch * turns
    z_steps = max(8, int(steps_per_turn * turns))

    def ridge(t: float) -> float:
        t = t - math.floor(t)
        tri = 1.0 - abs(2.0 * t - 1.0)
        return max(0.0, min(1.0, (tri - 0.35) / 0.3))

    def radius(theta: float, z: float) -> float:
        return r0 + (r1 - r0) * ridge((z - pitch * theta / (2 * math.pi)) / pitch)

    verts: list[np.ndarray] = []
    grid: list[list[int]] = []
    for j in range(z_steps + 1):
        z = height * j / z_steps
        row = []
        for k in range(segs):
            theta = 2 * math.pi * k / segs
            r = radius(theta, z)
            row.append(len(verts))
            verts.append(np.array([r * math.cos(theta), r * math.sin(theta), z]))
        grid.append(row)
    faces: list[tuple[int, ...]] = []
    for j in range(z_steps):
        for k in range(segs):
            k2 = (k + 1) % segs
            faces.append((grid[j][k], grid[j][k2], grid[j + 1][k2], grid[j + 1][k]))
    for row, flip in ((grid[0], True), (grid[-1], False)):
        center = len(verts)
        pts = [verts[i] for i in row]
        verts.append(np.array([0.0, 0.0, float(np.mean([p[2] for p in pts]))]))
        for k in range(segs):
            k2 = (k + 1) % segs
            if flip:
                faces.append((center, row[k2], row[k]))
            else:
                faces.append((center, row[k], row[k2]))
    mesh = _ensure_outward(Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)]))
    return _place_batch(mesh, at, z0, rot)


# --------------------------------------------------------------------------- #
# text3d (glyph outline tracing through Pillow)
# --------------------------------------------------------------------------- #

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _find_font():
    import os
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def _marching_squares(mask: np.ndarray, level: float = 0.5) -> list[list[tuple[float, float]]]:
    """Trace iso-contours of a 2D scalar field into closed loops.

    Corner bits: a=TL(8), b=TR(4), c=BR(2), d=BL(1); each case returns the two
    edge midpoints the contour crosses.
    """
    h, w = mask.shape
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    table = {
        0: (), 15: (),
        1: (("l", "b"),), 2: (("b", "r"),), 3: (("l", "r"),),
        4: (("t", "r"),), 5: (("t", "l"), ("b", "r")), 6: (("t", "b"),),
        7: (("l", "t"),), 8: (("l", "t"),), 9: (("t", "b"),),
        10: (("t", "r"), ("l", "b")), 11: (("t", "r"),), 12: (("l", "r"),),
        13: (("b", "r"),), 14: (("l", "b"),),
    }
    for y in range(h - 1):
        for x in range(w - 1):
            idx = (
                (8 if mask[y, x] > level else 0)
                + (4 if mask[y, x + 1] > level else 0)
                + (2 if mask[y + 1, x + 1] > level else 0)
                + (1 if mask[y + 1, x] > level else 0)
            )
            if idx in (0, 15):
                continue
            pts = {
                "t": np.array([x + 0.5, y]),
                "b": np.array([x + 0.5, y + 1]),
                "l": np.array([x, y + 0.5]),
                "r": np.array([x + 1, y + 0.5]),
            }
            for p, q in table[idx]:
                segs.append((pts[p], pts[q]))
    if not segs:
        return []
    from .mesh import _chain_segments
    loops = _chain_segments(segs, tol=1.6)
    return [[(float(p[0]), float(p[1])) for p in loop] for loop in loops]


def _rdp(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(points) < 3:
        return points
    start = np.array(points[0])
    end = np.array(points[-1])
    d = end - start
    length = float(np.linalg.norm(d))
    if length < 1e-12:
        dists = [float(np.linalg.norm(np.array(p) - start)) for p in points[1:-1]]
    else:
        n = np.array([-d[1], d[0]]) / length
        dists = [abs(float(np.dot(np.array(p) - start, n))) for p in points[1:-1]]
    if not dists:
        return points
    worst = int(np.argmax(dists))
    if dists[worst] <= eps:
        return [points[0], points[-1]]
    left = _rdp(points[:worst + 2], eps)
    right = _rdp(points[worst + 1:], eps)
    return left[:-1] + right


def _point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            t = (y - y1) / (y2 - y1) if y2 != y1 else 0.0
            if x < x1 + t * (x2 - x1):
                inside = not inside
    return inside


def _text_loops_fonttools(text: str, font_path: str) -> list[list[tuple[float, float]]]:
    """Exact glyph outlines through fontTools (quadratic/cubic curves flattened)."""
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont

    class _FlattenPen(BasePen):
        def __init__(self, glyph_set):
            super().__init__(glyph_set)
            self.contours: list[list[tuple[float, float]]] = []
            self.cur: list[tuple[float, float]] = []

        def _moveTo(self, p):
            self.cur = [(float(p[0]), float(p[1]))]
            self.contours.append(self.cur)

        def _lineTo(self, p):
            self.cur.append((float(p[0]), float(p[1])))

        def _curveToOne(self, p1, p2, p3):
            p0 = self._getCurrentPoint()
            for i in range(1, 9):
                t = i / 8.0
                mt = 1 - t
                x = (mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t ** 3 * p3[0])
                y = (mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t ** 3 * p3[1])
                self.cur.append((float(x), float(y)))

        def _qCurveToOne(self, p1, p2):
            p0 = self._getCurrentPoint()
            for i in range(1, 7):
                t = i / 6.0
                mt = 1 - t
                x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0]
                y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]
                self.cur.append((float(x), float(y)))

        def _closePath(self):
            if len(self.cur) > 1 and self.cur[0] == self.cur[-1]:
                self.cur.pop()

    font = TTFont(font_path, fontNumber=0, lazy=True)
    glyph_set = font.getGlyphSet()
    cmap = font.getBestCmap()
    hmtx = font["hmtx"]
    upem = float(font["head"].unitsPerEm)
    pen = _FlattenPen(glyph_set)
    cursor = 0.0
    for ch in text:
        name = cmap.get(ord(ch))
        if name is None:
            cursor += upem * 0.25
            continue
        glyph = glyph_set[name]
        pen._moveTo = pen._moveTo  # keep attribute access cheap
        sub = _FlattenPen(glyph_set)
        glyph.draw(sub)
        for contour in sub.contours:
            pen.contours.append([(x + cursor, y) for x, y in contour])
        cursor += float(hmtx[name][0])
    font.close()
    return [c for c in pen.contours if len(c) >= 3]


def text3d(text: str, height: float = 0.5, depth: float = 0.1, size: float | None = None,
           at=None, z0=None, rot=None):
    text = str(text)
    if not text.strip():
        raise ValueError("text3d: empty text")
    height = float(size if size is not None else height)
    depth = float(depth)
    if height <= 0 or depth <= 0:
        raise ValueError("text3d: height and depth must be positive")
    font_path = _find_font()
    if font_path is None:
        raise ValueError("text3d: no usable TrueType font found on this system")

    loops: list[list[tuple[float, float]]] = []
    try:
        loops = _text_loops_fonttools(text, font_path)
    except Exception:
        loops = []
    if not loops:
        loops = _text_loops_bitmap(text, font_path)
    if not loops:
        raise ValueError("text3d: could not trace glyph outlines")

    ys = [p[1] for loop in loops for p in loop]
    xs = [p[0] for loop in loops for p in loop]
    span_y = max(ys) - min(ys)
    scale = height / span_y if span_y > 0 else 1.0
    cx = (max(xs) + min(xs)) / 2.0
    cy = (max(ys) + min(ys)) / 2.0
    loops = [[((x - cx) * scale, (y - cy) * scale) for x, y in loop] for loop in loops]
    loops = [loop for loop in loops if len(loop) >= 3 and abs(_signed_area(loop)) > 1e-12]
    if not loops:
        raise ValueError("text3d: traced outlines collapsed")

    # group holes with their outer loop by containment
    areas = [_signed_area(loop) for loop in loops]
    order = sorted(range(len(loops)), key=lambda i: -abs(areas[i]))
    assigned: dict[int, list[int]] = {}
    outers: list[int] = []
    for i in order:
        placed = False
        for outer in outers:
            if _point_in_poly(loops[i][0][0], loops[i][0][1], loops[outer]):
                assigned.setdefault(outer, []).append(i)
                placed = True
                break
        if not placed:
            outers.append(i)
    mesh = Mesh.empty()
    for outer in outers:
        holes = [loops[h] for h in assigned.get(outer, [])]
        part = extrude2d(loops[outer], 0.0, depth, holes=holes if holes else None)
        mesh = part if mesh.is_empty() else mesh.merged(part)
    return _place_batch(mesh, at, z0, rot)


def _text_loops_bitmap(text: str, font_path: str) -> list[list[tuple[float, float]]]:
    """Fallback outline tracer: rasterise the glyphs and trace iso-contours."""
    from PIL import Image, ImageDraw, ImageFont

    px = 200
    font = ImageFont.truetype(font_path, px)
    bbox = font.getbbox(text)
    pad = 10
    w = max(8, bbox[2] - bbox[0] + pad * 2)
    h = max(8, bbox[3] - bbox[1] + pad * 2)
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), text, fill=255, font=font)
    mask = np.asarray(img, dtype=np.float32) / 255.0
    loops = _marching_squares(mask)
    loops = [_rdp(loop + [loop[0]], 0.7)[:-1] for loop in loops]
    return [[(float(x), float(-y)) for x, y in loop] for loop in loops if len(loop) >= 3]
