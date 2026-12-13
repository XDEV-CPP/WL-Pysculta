"""Operators: bevel, shell/solidify, subsurf, extrude, inset, mirror, patterns,
decimate, deform, bisect, remesh, plus placement helpers and curve sampling."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .csg import difference, union
from .mesh import DEFAULT_MATERIAL, Mesh, clip_halfspace, newell_normal, polygon_area
from .selectors import edge_table, select_edges, select_faces
from .util import as_vec2, as_vec3, as_vec_list, normalize, rotation_matrix


# --------------------------------------------------------------------------- #
# transforms & placement
# --------------------------------------------------------------------------- #


def move(mesh: Mesh, x: float, y: float, z: float) -> Mesh:
    return mesh.translated(np.array([float(x), float(y), float(z)]))


def rotate(mesh: Mesh, rx: float, ry: float, rz: float) -> Mesh:
    return mesh.transformed(rotation_matrix(float(rx), float(ry), float(rz)))


def scale(mesh: Mesh, sx: float, sy: float | None = None, sz: float | None = None) -> Mesh:
    sx = float(sx)
    sy = sx if sy is None else float(sy)
    sz = sx if sz is None else float(sz)
    if sx == 0 or sy == 0 or sz == 0:
        raise ValueError("scale: factors must be non-zero")
    out = mesh.copy()
    out.verts = out.verts * np.array([sx, sy, sz])
    if sx * sy * sz < 0:
        out = out.flipped()
    return out


def align_z0(mesh: Mesh, z: float) -> Mesh:
    lo, _hi = mesh.bbox()
    return mesh.translated(np.array([0.0, 0.0, float(z) - lo[2]]))


def align(mesh: Mesh, axis, mode, value: float) -> Mesh:
    axis_index = {"x": 0, "y": 1, "z": 2}.get(str(axis).strip().lower())
    if axis_index is None:
        raise ValueError(f"align: unknown axis '{axis}'")
    mode = str(mode).strip().lower()
    lo, hi = mesh.bbox()
    if mode in ("min", "start"):
        current = lo[axis_index]
    elif mode in ("max", "end"):
        current = hi[axis_index]
    elif mode in ("center", "centre", "mid"):
        current = (lo[axis_index] + hi[axis_index]) / 2.0
    else:
        raise ValueError(f"align: unknown mode '{mode}' (use min|center|max)")
    delta = np.zeros(3)
    delta[axis_index] = float(value) - current
    return mesh.translated(delta)


def on(mesh: Mesh, base: Mesh, gap: float = 0.0) -> Mesh:
    _blo, bhi = base.bbox()
    lo, _hi = mesh.bbox()
    return mesh.translated(np.array([0.0, 0.0, bhi[2] + float(gap) - lo[2]]))


def mirror(mesh: Mesh, axis="x") -> Mesh:
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"mirror: unknown axis '{axis}'")
    factor = np.array([1.0, 1.0, 1.0])
    factor["xyz".index(key)] = -1.0
    copy = mesh.copy()
    copy.verts = copy.verts * factor
    copy = copy.flipped()
    return union(mesh, copy)


def pattern_linear(mesh: Mesh, n: int, step=(1.0, 0.0, 0.0)) -> Mesh:
    n = int(n)
    if n < 1:
        raise ValueError("pattern_linear: n must be >= 1")
    step_v = as_vec3(step, "pattern_linear step")
    result = mesh
    for i in range(1, n):
        result = union(result, mesh.translated(step_v * i))
    return result


def pattern_radial(mesh: Mesh, n: int, r: float = 0.0, axis="z") -> Mesh:
    n = int(n)
    if n < 1:
        raise ValueError("pattern_radial: n must be >= 1")
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"pattern_radial: unknown axis '{axis}'")
    result = mesh
    base = mesh.translated(np.array([float(r), 0.0, 0.0]))
    for i in range(1, n):
        angle = 360.0 * i / n
        rot = rotation_matrix(0, 0, angle) if key == "z" else (
            rotation_matrix(angle, 0, 0) if key == "x" else rotation_matrix(0, angle, 0))
        result = union(result, base.transformed(rot))
    return result


def pivot(mesh: Mesh, value) -> Mesh:
    out = mesh.copy()
    if isinstance(value, str):
        key = value.strip().lower()
        lo, hi = mesh.bbox()
        if key == "origin":
            out.tags["pivot"] = [0.0, 0.0, 0.0]
        elif key == "center":
            out.tags["pivot"] = [float(x) for x in (lo + hi) / 2.0]
        elif key == "base":
            out.tags["pivot"] = [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(lo[2])]
        else:
            raise ValueError(f"pivot: unknown value '{value}' (use origin|center|base)")
    else:
        out.tags["pivot"] = [float(x) for x in as_vec3(value, "pivot")]
    return out


def smooth(mesh: Mesh, angle: float = 35.0) -> Mesh:
    out = mesh.copy()
    out.tags["smooth_angle"] = float(angle)
    return out


def flat(mesh: Mesh) -> Mesh:
    out = mesh.copy()
    out.tags["smooth_angle"] = 0.0
    return out


# --------------------------------------------------------------------------- #
# vertex colours & skin weights
# --------------------------------------------------------------------------- #


def _rgba(color) -> np.ndarray:
    if isinstance(color, str):
        table = {
            "red": (1, 0, 0), "green": (0, 0.6, 0), "blue": (0, 0, 1),
            "yellow": (1, 0.85, 0), "orange": (1, 0.5, 0), "white": (1, 1, 1),
            "black": (0, 0, 0), "grey": (0.5, 0.5, 0.5), "gray": (0.5, 0.5, 0.5),
        }
        key = color.strip().lower()
        if key not in table:
            raise ValueError(f"vcolor: unknown colour name '{color}'")
        return np.array([*table[key], 1.0], dtype=float)
    if isinstance(color, (list, tuple)):
        vals = [float(c) for c in color]
        if len(vals) == 3:
            vals.append(1.0)
        if len(vals) != 4:
            raise ValueError("vcolor: colour needs 3 or 4 numbers")
        return np.array(vals, dtype=float)
    value = float(color)
    return np.array([value, value, value, 1.0], dtype=float)


def set_vcolor(mesh: Mesh, color, name: str = "Col", faces=None) -> Mesh:
    """Paint a colour layer; without `faces` every vertex is filled."""
    out = mesh.copy()
    rgba = _rgba(color)
    base = out.vcolors.get(name)
    if base is None:
        layer = np.tile(np.array([1.0, 1.0, 1.0, 1.0]), (len(out.verts), 1))
    else:
        layer = np.asarray(base, dtype=float).copy().reshape(-1, 4)
    if len(layer) != len(out.verts):
        layer = np.tile(np.array([1.0, 1.0, 1.0, 1.0]), (len(out.verts), 1))
    if faces is None:
        layer[:] = rgba
    else:
        indices = select_faces(out, faces)
        if not indices:
            raise ValueError("vcolor: no faces matched the selector")
        verts = sorted({int(v) for fi in indices for v in out.faces[fi]})
        if verts:
            layer[verts] = rgba
    out.vcolors[name] = layer
    return out


def assign_weights(mesh: Mesh, bone: str, weight: float = 1.0, name: str = "skin",
                   faces=None, radius=None) -> Mesh:
    """Assign skin weight for one bone.

    With `faces` the weight lands on that face region's vertices.  With `radius`
    it falls off smoothly from the part's lowest point, which is a cheap stand-in
    for heat-diffusion auto weights.
    """
    out = mesh.copy()
    layer = {vi: dict(w) for vi, w in out.weights.get(name, {}).items()}
    value = float(weight)
    if not 0.0 <= value <= 1.0:
        raise ValueError("skin: weight must be within 0..1")
    if faces is not None:
        indices = select_faces(out, faces)
        if not indices:
            raise ValueError("skin: no faces matched the selector")
        targets = sorted({int(v) for fi in indices for v in out.faces[fi]})
        for vi in targets:
            slot = layer.setdefault(vi, {})
            slot[bone] = value
    elif radius is not None:
        r = float(radius)
        if r <= 0:
            raise ValueError("skin: radius must be positive")
        if len(out.verts) == 0:
            out.weights[name] = layer
            return out
        lo, hi = out.bbox()
        span = float(hi[2] - lo[2]) or 1.0
        falloff = max(1e-3, span / r)
        for vi, v in enumerate(out.verts):
            t = float(v[2] - lo[2]) / span          # 0 at the bottom, 1 at the top
            w = max(0.0, 1.0 - t) ** falloff
            if w <= 1e-6:
                continue
            slot = layer.setdefault(vi, {})
            slot[bone] = slot.get(bone, 0.0) + w * value
    else:
        for vi in range(len(out.verts)):
            slot = layer.setdefault(vi, {})
            slot[bone] = value
    # normalise so every vertex sums to <= 1
    for vi, slot in layer.items():
        total = sum(slot.values())
        if total > 1.0 + 1e-9:
            for bone_name in slot:
                slot[bone_name] /= total
    out.weights[name] = layer
    return out


# --------------------------------------------------------------------------- #
# bevel
# --------------------------------------------------------------------------- #


def bevel(mesh: Mesh, edges, w: float, segs: int = 1) -> Mesh:
    """Chamfer/round selected edges by clipping the solid with tangent planes.

    Works best on convex regions (boxes, cylinders, beveled enclosures); concave
    edges are skipped because clipping can only remove material.
    """
    w = float(w)
    segs = int(segs)
    if w <= 0:
        raise ValueError("bevel: width must be positive")
    if segs < 1:
        raise ValueError("bevel: segs must be >= 1")
    selected = select_edges(mesh, edges)
    if not selected:
        return mesh.copy()
    result = mesh
    skipped = 0
    guarded = 0
    for edge in selected:
        if len(edge["faces"]) != 2 or not edge["convex"]:
            skipped += 1
            continue
        n1, n2 = edge["normals"]
        d = edge["dir"]
        mid = edge["mid"]
        faces = edge["faces"]
        centers = [mesh.face_centers()[fi] for fi in faces]
        t1 = np.cross(n1, d)
        if float(np.dot(t1, centers[0] - mid)) < 0:
            t1 = -t1
        t2 = np.cross(n2, d)
        if float(np.dot(t2, centers[1] - mid)) < 0:
            t2 = -t2
        if float(np.linalg.norm(t1)) < 1e-9 or float(np.linalg.norm(t2)) < 1e-9:
            skipped += 1
            continue
        t1 = normalize(t1)
        t2 = normalize(t2)
        center = mid + t1 * w + t2 * w
        before = result
        before_vol = abs(before.volume())
        if segs == 1:
            m = normalize(n1 + n2)
            offset = float(np.dot(m, mid + t1 * w))
            candidate = clip_halfspace(before, m, offset)
        else:
            candidate = before
            for k in range(1, segs + 1):
                theta = k / (segs + 1.0)
                m = normalize(n1 * (1.0 - theta) + n2 * theta)
                offset = float(np.dot(m, center)) + w
                candidate = clip_halfspace(candidate, m, offset)
        # A chamfer is a local cut.  If one clip eats more than half the solid,
        # the plane is wrong (bad normal, inverted edge, degenerate face) and
        # applying it would silently destroy the part.
        after_vol = abs(candidate.volume())
        if candidate.is_empty() or (before_vol > 0 and after_vol < before_vol * 0.5):
            guarded += 1
            continue
        result = candidate
    if skipped:
        result.tags["bevel_skipped_edges"] = skipped
    if guarded:
        result.tags["bevel_rejected_clips"] = guarded
    return result


# --------------------------------------------------------------------------- #
# shell / solidify
# --------------------------------------------------------------------------- #


def _unique_planes(mesh: Mesh, tol: float) -> list[tuple[np.ndarray, float]]:
    planes: list[tuple[np.ndarray, float]] = []
    normals = mesh.face_normals()
    for fi, f in enumerate(mesh.faces):
        n = normals[fi]
        if float(np.linalg.norm(n)) < 0.5:
            continue
        d = float(np.dot(n, mesh.verts[f[0]]))
        duplicate = False
        for pn, pd in planes:
            if float(np.dot(pn, n)) > 1.0 - 1e-6 and abs(pd - d) <= tol:
                duplicate = True
                break
        if not duplicate:
            planes.append((n, d))
    return planes


def _is_convex(mesh: Mesh, planes: list[tuple[np.ndarray, float]], tol: float) -> bool:
    for n, d in planes:
        if float(np.max(mesh.verts @ n - d)) > tol:
            return False
    return True


def _box_bounds(mesh: Mesh, pad: float) -> Mesh:
    from .primitives import box
    lo, hi = mesh.bbox()
    size = np.maximum(hi - lo, 1e-6) + pad * 2
    center = (lo + hi) / 2.0
    return box(float(size[0]), float(size[1]), float(size[2])).translated(center)


def shell(mesh: Mesh, t: float, open_top: bool = True) -> Mesh:
    t = float(t)
    if t <= 0:
        raise ValueError("shell: thickness must be positive")
    tol = max(mesh.diag(), 1e-9) * 1e-5
    planes = _unique_planes(mesh, tol)
    if not planes:
        raise ValueError("shell: mesh has no usable faces")
    if _is_convex(mesh, planes, tol):
        inner = _box_bounds(mesh, t * 4.0 + 1e-3)
        top_index = max(range(len(planes)), key=lambda i: float(planes[i][0][2]))
        for i, (n, d) in enumerate(planes):
            offset = d - t
            if open_top and i == top_index and float(n[2]) > 0.9:
                offset = d + t * 10.0 + 1e-3
            inner = clip_halfspace(inner, n, offset)
        if inner.is_empty():
            raise ValueError("shell: thickness is too large for this part")
    else:
        inner = _offset_inward(mesh, t, open_top)
    result = difference(mesh, inner)
    if result.is_empty():
        raise ValueError("shell: thickness is too large for this part")
    return result


def _offset_inward(mesh: Mesh, t: float, open_top: bool) -> Mesh:
    normals = mesh.vertex_normals(35.0)
    lo, hi = mesh.bbox()
    out = mesh.copy()
    moved = out.verts - normals * t
    if open_top:
        # let the cavity pierce the top face so the part opens upwards
        top = hi[2]
        for i in range(len(moved)):
            if abs(mesh.verts[i][2] - top) <= max(mesh.diag(), 1e-9) * 1e-6:
                moved[i][2] = top + t * 10.0
    out.verts = moved
    return out


def solidify(mesh: Mesh, t: float, offset: float = -1.0, open_top: bool = False) -> Mesh:
    return shell(mesh, t, open_top=bool(open_top))


# --------------------------------------------------------------------------- #
# subdivision (Catmull-Clark)
# --------------------------------------------------------------------------- #


def subsurf(mesh: Mesh, levels: int = 1, crease: bool = False) -> Mesh:
    levels = int(levels)
    if levels < 0:
        raise ValueError("subsurf: levels must be >= 0")
    out = mesh
    for _ in range(levels):
        out = _catmull_clark(out, crease=bool(crease))
    return out


def _catmull_clark(mesh: Mesh, crease: bool = False) -> Mesh:
    if not mesh.faces:
        return mesh.copy()
    verts = mesh.verts
    nv = len(verts)
    face_points: list[np.ndarray] = []
    face_index = {fi: nv + fi for fi in range(len(mesh.faces))}
    for f in mesh.faces:
        face_points.append(verts[list(f)].mean(axis=0))
    edge_owner: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(mesh.faces):
        n = len(f)
        for i in range(n):
            a, b = f[i], f[(i + 1) % n]
            key = (a, b) if a < b else (b, a)
            edge_owner.setdefault(key, []).append(fi)
    edge_points: list[np.ndarray] = []
    edge_index: dict[tuple[int, int], int] = {}
    for key, faces in edge_owner.items():
        a, b = key
        idx = nv + len(mesh.faces) + len(edge_points)
        edge_index[key] = idx
        if len(faces) == 2 and not (crease and False):
            fp = (face_points[faces[0]] + face_points[faces[1]]) / 2.0
            edge_points.append((verts[a] + verts[b] + fp * 2.0) / 4.0)
        else:
            edge_points.append((verts[a] + verts[b]) / 2.0)

    new_vertex_positions: list[np.ndarray] = []
    for vi in range(nv):
        incident_faces: list[int] = []
        incident_edges: list[tuple[int, int]] = []
        for fi, f in enumerate(mesh.faces):
            if vi in f:
                incident_faces.append(fi)
        for key in edge_owner:
            if vi in key:
                incident_edges.append(key)
        boundary = [key for key in incident_edges if len(edge_owner[key]) != 2]
        if boundary or not incident_faces:
            if len(boundary) >= 2:
                mids = [(verts[a] + verts[b]) / 2.0 for a, b in boundary[:2]]
                new_vertex_positions.append((mids[0] + mids[1] + verts[vi] * 2.0) / 4.0)
            else:
                new_vertex_positions.append(verts[vi].copy())
            continue
        n = len(incident_faces)
        F = np.mean([face_points[fi] for fi in incident_faces], axis=0)
        R = np.mean([(verts[a] + verts[b]) / 2.0 for a, b in incident_edges], axis=0)
        new_vertex_positions.append((F + R * 2.0 + verts[vi] * (n - 3)) / n)

    new_verts = new_vertex_positions + face_points + edge_points
    new_faces: list[tuple[int, ...]] = []
    new_mats: list[int] = []
    for fi, f in enumerate(mesh.faces):
        n = len(f)
        for i in range(n):
            prev_v = f[(i - 1) % n]
            cur = f[i]
            nxt = f[(i + 1) % n]
            e_prev = edge_index[(min(prev_v, cur), max(prev_v, cur))]
            e_next = edge_index[(min(cur, nxt), max(cur, nxt))]
            new_faces.append((cur, e_next, face_index[fi], e_prev))
            new_mats.append(mesh.mats[fi])
    return Mesh(np.array(new_verts), new_faces, new_mats,
                [dict(m) for m in mesh.materials], dict(mesh.tags))


# --------------------------------------------------------------------------- #
# extrude / inset
# --------------------------------------------------------------------------- #


def _prism_from_polygon(points: np.ndarray, normal: np.ndarray, depth: float) -> Mesh:
    n = len(points)
    base = [p.copy() for p in points]
    top = [p + normal * depth for p in points]
    verts = base + top
    faces: list[tuple[int, ...]] = []
    faces.append(tuple(range(n - 1, -1, -1)))
    faces.append(tuple(range(n, 2 * n)))
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    return mesh if mesh.volume() > 0 else mesh.flipped()


def _region_boundary(mesh: Mesh, picked: set[int]) -> dict[tuple[int, int], int]:
    """Directed boundary edges of a face region -> owning face index.

    Edges interior to the region appear twice with opposite direction and cancel,
    so only the true rim survives, already wound with the region's outward sense.
    """
    edges: dict[tuple[int, int], int] = {}
    for fi in sorted(picked):
        f = mesh.faces[fi]
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            if (b, a) in edges:
                del edges[(b, a)]
            else:
                edges[(a, b)] = fi
    return edges


def _region_vertex_normals(mesh: Mesh, normals: np.ndarray, picked: set[int]):
    """Averaged face normal per vertex of the region."""
    acc: dict[int, list] = {}
    for fi in sorted(picked):
        for vi in mesh.faces[fi]:
            vi = int(vi)
            slot = acc.get(vi)
            if slot is None:
                acc[vi] = [normals[fi].copy(), fi]
            else:
                slot[0] = slot[0] + normals[fi]
    out: dict[int, np.ndarray] = {}
    for vi, (n, first) in acc.items():
        length = float(np.linalg.norm(n))
        out[vi] = normals[first] if length < 1e-12 else n / length
    return out


def extrude(mesh: Mesh, faces, d: float) -> Mesh:
    d = float(d)
    if d == 0:
        raise ValueError("extrude: distance must be non-zero")
    indices = select_faces(mesh, faces)
    if not indices:
        raise ValueError("extrude: no faces matched the selector")
    if d < 0:
        result = mesh
        normals = mesh.face_normals()
        eps = max(mesh.diag(), 1e-9) * 1e-4
        for fi in indices:
            pts = mesh.verts[list(mesh.faces[fi])]
            n = normals[fi]
            cutter = _prism_from_polygon(pts + n * eps, -n, abs(d) + eps)
            result = difference(result, cutter)
        return result

    # Region extrude.  The selected faces move as one connected shell: an edge
    # shared by two selected faces must not grow a side wall (that duplicates the
    # wall and breaks manifoldness), and a vertex touched by several selected
    # faces moves once along the averaged normal.
    out = mesh.copy()
    normals = mesh.face_normals()
    picked = {int(i) for i in indices}
    vnormals = _region_vertex_normals(out, normals, picked)
    verts = [v for v in out.verts]
    moved_of: dict[int, int] = {}
    for vi, n in vnormals.items():
        moved_of[vi] = len(verts)
        verts.append(out.verts[vi] + n * d)

    new_faces: list[tuple[int, ...]] = []
    new_mats: list[int] = []
    for fi, f in enumerate(out.faces):
        if fi in picked:
            new_faces.append(tuple(moved_of[int(v)] for v in f))
        else:
            new_faces.append(f)
        new_mats.append(out.mats[fi])
    wall_mat = out.mats[min(picked)]
    for a, b in _region_boundary(out, picked):
        new_faces.append((a, b, moved_of[b], moved_of[a]))
        new_mats.append(wall_mat)
    result = Mesh(np.array(verts), new_faces, new_mats,
                  [dict(m) for m in out.materials], dict(out.tags))
    return result.welded()


def inset(mesh: Mesh, faces, amt: float, depth: float = 0.0) -> Mesh:
    amt = float(amt)
    depth = float(depth)
    if amt <= 0:
        raise ValueError("inset: amount must be positive")
    indices = select_faces(mesh, faces)
    if not indices:
        raise ValueError("inset: no faces matched the selector")
    out = mesh.copy()
    normals = mesh.face_normals()
    picked = {int(i) for i in indices}
    rim = _region_boundary(out, picked)
    if not rim:
        # Closed region (e.g. `all`): there is no outer rim, so inset every face
        # on its own, which is what a per-face inset means.
        verts = [v for v in out.verts]
        new_faces: list[tuple[int, ...]] = []
        new_mats: list[int] = []
        for fi, f in enumerate(out.faces):
            if fi not in picked:
                new_faces.append(f)
                new_mats.append(out.mats[fi])
                continue
            pts = out.verts[list(f)]
            centroid = pts.mean(axis=0)
            radii = np.linalg.norm(pts - centroid, axis=1)
            avg = float(np.mean(radii))
            if avg <= amt:
                raise ValueError("inset: amount is larger than the face")
            factor = max(0.02, 1.0 - amt / avg)
            n = normals[fi]
            inner = []
            for p in pts:
                inner.append(len(verts))
                verts.append(centroid + (p - centroid) * factor + n * depth)
            new_faces.append(tuple(inner))
            new_mats.append(out.mats[fi])
            ring = [int(v) for v in f]
            for i in range(len(ring)):
                j = (i + 1) % len(ring)
                new_faces.append((ring[i], ring[j], inner[j], inner[i]))
                new_mats.append(out.mats[fi])
        per_face = Mesh(np.array(verts), new_faces, new_mats,
                        [dict(m) for m in out.materials], dict(out.tags))
        return per_face.welded()

    # Walk each rim edge: interior lies to the left of the directed edge, so the
    # inward in-plane direction is normal x edge.  Average per vertex, then clamp
    # by the shortest adjacent rim edge so the offset ring cannot self-intersect.
    inward: dict[int, np.ndarray] = {}
    shortest: dict[int, float] = {}
    for (a, b), fi in rim.items():
        e = out.verts[b] - out.verts[a]
        length = float(np.linalg.norm(e))
        if length < 1e-12:
            continue
        d_in = np.cross(normals[fi], e / length)
        for v in (a, b):
            inward[v] = inward.get(v, np.zeros(3)) + d_in
            shortest[v] = min(shortest.get(v, float("inf")), length)

    vnormals = _region_vertex_normals(out, normals, picked)
    verts = [v for v in out.verts]
    inner_of: dict[int, int] = {}
    for vi in vnormals:
        offset = np.zeros(3)
        if vi in inward:
            dir_vec = inward[vi]
            length = float(np.linalg.norm(dir_vec))
            if length > 1e-12:
                limit = 0.45 * shortest.get(vi, amt)
                offset = dir_vec / length * min(amt, limit)
        pos = out.verts[vi] + offset + vnormals[vi] * depth
        inner_of[vi] = len(verts)
        verts.append(pos)

    new_faces: list[tuple[int, ...]] = []
    new_mats: list[int] = []
    for fi, f in enumerate(out.faces):
        if fi in picked:
            new_faces.append(tuple(inner_of[int(v)] for v in f))
        else:
            new_faces.append(f)
        new_mats.append(out.mats[fi])
    wall_mat = out.mats[min(picked)]
    for a, b in rim:
        new_faces.append((a, b, inner_of[b], inner_of[a]))
        new_mats.append(wall_mat)
    result = Mesh(np.array(verts), new_faces, new_mats,
                  [dict(m) for m in out.materials], dict(out.tags))
    result = result.welded()
    inv = result.invariants()
    if inv["degenerate_faces"] or inv["volume"] <= 0:
        raise ValueError("inset: amount collapses the region")
    return result


# --------------------------------------------------------------------------- #
# decimation / remesh
# --------------------------------------------------------------------------- #


def _cluster(mesh: Mesh, cell: float) -> Mesh:
    if cell <= 0:
        return mesh.copy()
    keys = np.floor(mesh.verts / cell).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(unique), 3))
    counts = np.zeros(len(unique))
    np.add.at(sums, inverse, mesh.verts)
    np.add.at(counts, inverse, 1.0)
    verts = sums / counts[:, None]
    faces: list[tuple[int, ...]] = []
    mats: list[int] = []
    for f, m in zip(mesh.faces, mesh.mats):
        loop: list[int] = []
        for vi in f:
            j = int(inverse[vi])
            if not loop or loop[-1] != j:
                loop.append(j)
        while len(loop) > 1 and loop[0] == loop[-1]:
            loop.pop()
        if len(loop) >= 3 and polygon_area(verts[loop]) > 0:
            faces.append(tuple(loop))
            mats.append(m)
    return Mesh(verts, faces, mats, [dict(x) for x in mesh.materials], dict(mesh.tags))


def decimate(mesh: Mesh, ratio: float = 0.5, faces=None) -> Mesh:
    ratio = float(ratio)
    if not 0.0 < ratio <= 1.0:
        raise ValueError("decimate: ratio must be within (0, 1]")
    if ratio >= 0.999:
        return mesh.copy()
    target = max(8, int(len(mesh.faces) * ratio))
    lo, hi = mesh.bbox()
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    best = mesh
    cell_lo, cell_hi = diag * 1e-6, diag * 0.35
    for _ in range(12):
        cell = (cell_lo + cell_hi) / 2.0
        candidate = _cluster(mesh, cell)
        best = candidate
        if len(candidate.faces) > target:
            cell_lo = cell
        else:
            cell_hi = cell
        if abs(len(candidate.faces) - target) <= max(2, target * 0.08):
            break
    return best.cleaned()


def remesh(mesh: Mesh, voxel_size: float = 0.0) -> Mesh:
    if voxel_size and float(voxel_size) > 0:
        cell = float(voxel_size)
    else:
        diag = float(np.linalg.norm(mesh.size())) or 1.0
        cell = diag / 28.0
    out = _cluster(mesh, cell).cleaned()
    out.tags["remeshed"] = True
    return out


def bisect(mesh: Mesh, normal=(0.0, 0.0, 1.0), offset: float = 0.0, clear_inner: bool = False) -> Mesh:
    n = normalize(as_vec3(normal, "bisect normal"))
    kept = clip_halfspace(mesh, n, float(offset))
    if clear_inner:
        return kept
    return kept


# --------------------------------------------------------------------------- #
# deform
# --------------------------------------------------------------------------- #


def _linear_subdivide(mesh: Mesh, levels: int = 1) -> Mesh:
    """Split every n-gon into n quads (edge midpoints + face centre).

    Deformers need extra resolution to stay faithful: twisting a 4-sided box
    without subdivision collapses the silhouette far more than the continuous
    deformation would.  This is plain linear (not Catmull-Clark) subdivision, so
    the shape is unchanged when no deformation is applied.
    """
    out = mesh
    for _ in range(max(0, int(levels))):
        verts = [v.copy() for v in out.verts]
        mid: dict[tuple[int, int], int] = {}

        def edge_mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = mid.get(key)
            if idx is None:
                idx = len(verts)
                verts.append((out.verts[a] + out.verts[b]) / 2.0)
                mid[key] = idx
            return idx

        faces: list[tuple[int, ...]] = []
        mats: list[int] = []
        for fi, f in enumerate(out.faces):
            ring = [int(v) for v in f]
            n = len(ring)
            center = len(verts)
            verts.append(out.verts[ring].mean(axis=0))
            for i in range(n):
                a, b = ring[i], ring[(i + 1) % n]
                faces.append((a, edge_mid(a, b), center, edge_mid(ring[i - 1], a)))
                mats.append(out.mats[fi])
        out = Mesh(np.array(verts), faces, mats,
                   [dict(m) for m in out.materials], dict(out.tags))
    return out


def deform(mesh: Mesh, kind: str, axis="z", angle: float = 0.0, factor: float = 0.0,
           subdivs: int = 0, corners=None, path=None) -> Mesh:
    kind = str(kind).strip().lower()
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"deform: unknown axis '{axis}'")
    ax = "xyz".index(key)
    if subdivs and kind in ("twist", "bend", "taper", "curve"):
        mesh = _linear_subdivide(mesh, subdivs)
    out = mesh.copy()
    verts = out.verts
    lo, hi = mesh.bbox()
    span = float(hi[ax] - lo[ax]) or 1.0
    if kind == "twist":
        for i, v in enumerate(verts):
            t = (v[ax] - lo[ax]) / span
            theta = math.radians(angle) * t
            others = [j for j in range(3) if j != ax]
            c, s = math.cos(theta), math.sin(theta)
            x, y = v[others[0]], v[others[1]]
            verts[i][others[0]] = x * c - y * s
            verts[i][others[1]] = x * s + y * c
    elif kind == "taper":
        end = 1.0 + float(factor)
        for i, v in enumerate(verts):
            t = (v[ax] - lo[ax]) / span
            k = 1.0 + (end - 1.0) * t
            for j in range(3):
                if j != ax:
                    verts[i][j] *= k
    elif kind == "bend":
        for i, v in enumerate(verts):
            t = (v[ax] - lo[ax]) / span
            theta = math.radians(angle) * t
            others = [j for j in range(3) if j != ax]
            radius = span / max(math.radians(abs(angle)), 1e-6)
            r = radius - v[others[0]]
            verts[i][others[0]] = radius - r * math.cos(theta)
            verts[i][ax] = v[ax] + r * math.sin(theta)
    elif kind == "lattice":
        if corners is None or len(corners) != 8:
            raise ValueError("deform: lattice needs 8 corner points")
        pts = np.array([as_vec3(c, "lattice corner") for c in corners])
        lo3, hi3 = mesh.bbox()
        size = np.maximum(hi3 - lo3, 1e-9)
        for i, v in enumerate(verts):
            t = (v - lo3) / size
            def lerp(a, b, w):
                return a * (1 - w) + b * w
            x0 = lerp(pts[0], pts[1], t[0]); x1 = lerp(pts[3], pts[2], t[0])
            x2 = lerp(pts[4], pts[5], t[0]); x3 = lerp(pts[7], pts[6], t[0])
            y0 = lerp(x0, x1, t[1]); y1 = lerp(x2, x3, t[1])
            verts[i] = lerp(y0, y1, t[2])
    elif kind == "curve":
        if path is None:
            raise ValueError("deform: curve needs a path")
        path_pts = as_vec_list(path, "deform path")
        if len(path_pts) < 2:
            raise ValueError("deform: path needs at least 2 points")
        for i, v in enumerate(verts):
            t = (v[ax] - lo[ax]) / span
            idx = min(int(t * (len(path_pts) - 1)), len(path_pts) - 2)
            frac = t * (len(path_pts) - 1) - idx
            offset = path_pts[idx] * (1 - frac) + path_pts[idx + 1] * frac
            verts[i] = v + offset
    else:
        raise ValueError(f"deform: unknown kind '{kind}' (bend|twist|taper|curve|lattice)")
    return out


# --------------------------------------------------------------------------- #
# curves & sweeps
# --------------------------------------------------------------------------- #


def bezier(points, segs: int = 24) -> list[np.ndarray]:
    pts = as_vec_list(points, "bezier points")
    if len(pts) < 2:
        raise ValueError("bezier: need at least 2 control points")
    segs = int(segs)
    out = []
    for i in range(segs + 1):
        t = i / segs
        work = [p.copy() for p in pts]
        while len(work) > 1:
            work = [work[j] * (1 - t) + work[j + 1] * t for j in range(len(work) - 1)]
        out.append(work[0])
    return out


def _nurbs_basis(i: int, p: int, u: float, knots: np.ndarray) -> float:
    if p == 0:
        return 1.0 if knots[i] <= u < knots[i + 1] else 0.0
    left = 0.0
    right = 0.0
    d1 = knots[i + p] - knots[i]
    if d1 > 0:
        left = (u - knots[i]) / d1 * _nurbs_basis(i, p - 1, u, knots)
    d2 = knots[i + p + 1] - knots[i + 1]
    if d2 > 0:
        right = (knots[i + p + 1] - u) / d2 * _nurbs_basis(i + 1, p - 1, u, knots)
    return left + right


def nurbs(points, degree: int = 3, segs: int = 32, weights=None) -> list[np.ndarray]:
    pts = as_vec_list(points, "nurbs points")
    n = len(pts)
    if n < 2:
        raise ValueError("nurbs: need at least 2 control points")
    p = min(int(degree), n - 1)
    w = np.ones(n) if weights is None else np.array([float(x) for x in weights])
    knots = np.concatenate([np.zeros(p + 1), np.linspace(0, 1, n - p + 1), np.ones(p + 1)])
    out = []
    for i in range(int(segs) + 1):
        u = min(0.999999, i / int(segs))
        num = np.zeros(3)
        den = 0.0
        for j in range(n):
            b = _nurbs_basis(j, p, u, knots) * w[j]
            num += pts[j] * b
            den += b
        out.append(num / den if den > 0 else pts[-1])
    return out


def sweep(profile2d, path3d, scale_end: float = 1.0, twist: float = 0.0, closed: bool = False) -> Mesh:
    from .primitives import _perp_basis

    profile = [as_vec2(p, "sweep profile") for p in profile2d]
    path = as_vec_list(path3d, "sweep path")
    if len(profile) < 3:
        raise ValueError("sweep: profile needs at least 3 points")
    if len(path) < 2:
        raise ValueError("sweep: path needs at least 2 points")
    n = len(path)
    tangents = []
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
        f = i / (n - 1)
        s = 1.0 + (float(scale_end) - 1.0) * f
        ang = math.radians(float(twist)) * f
        ca, sa = math.cos(ang), math.sin(ang)
        row = []
        for x, y in profile:
            xr = x * ca - y * sa
            yr = x * sa + y * ca
            row.append(len(verts))
            verts.append(p + u * (xr * s) + v * (yr * s))
        grid.append(row)
    faces: list[tuple[int, ...]] = []
    cols = len(profile)
    for i in range(n - 1):
        for j in range(cols):
            j2 = (j + 1) % cols
            faces.append((grid[i][j], grid[i][j2], grid[i + 1][j2], grid[i + 1][j]))
    faces.append(tuple(reversed(grid[0])))
    faces.append(tuple(grid[-1]))
    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    return mesh if mesh.volume() > 0 else mesh.flipped()
