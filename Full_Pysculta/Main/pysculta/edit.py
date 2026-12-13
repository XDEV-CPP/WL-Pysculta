"""Mesh edit-mode operators: loop cut, bridge, slide, delete, split, edge split.

These are the topological tools that Blender's Edit Mode exposes.  Everything
here must preserve the kernel's invariants (watertight, edge-manifold) or say
clearly when it cannot -- a loop cut that quietly leaves a T-junction is worse
than one that refuses.
"""

from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh, newell_normal, polygon_area


# --------------------------------------------------------------------------- #
# adjacency helpers
# --------------------------------------------------------------------------- #


def edge_faces(mesh: Mesh) -> dict[tuple[int, int], list[int]]:
    """Undirected edge -> adjacent face indices."""
    out: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(mesh.faces):
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            key = (a, b) if a < b else (b, a)
            out.setdefault(key, []).append(fi)
    return out


def vertex_faces(mesh: Mesh) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for fi, f in enumerate(mesh.faces):
        for v in f:
            out.setdefault(int(v), []).append(fi)
    return out


def vertex_neighbors(mesh: Mesh) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for f in mesh.faces:
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            out.setdefault(a, []).append(b)
            out.setdefault(b, []).append(a)
    return {k: sorted(set(v)) for k, v in out.items()}


def boundary_loops(mesh: Mesh) -> list[list[int]]:
    """Open boundary loops as ordered vertex cycles (empty when closed)."""
    counts: dict[tuple[int, int], int] = {}
    directed: list[tuple[int, int]] = []
    for f in mesh.faces:
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1
            directed.append((a, b))
    nxt: dict[int, list[int]] = {}
    for a, b in directed:
        key = (a, b) if a < b else (b, a)
        if counts[key] == 1:
            nxt.setdefault(a, []).append(b)
    loops: list[list[int]] = []
    used: set[tuple[int, int]] = set()
    for start in list(nxt):
        for first in nxt.get(start, []):
            if (start, first) in used:
                continue
            loop = [start]
            prev, cur = start, first
            used.add((start, first))
            while cur != start and len(loop) < 100000:
                loop.append(cur)
                options = [v for v in nxt.get(cur, []) if (cur, v) not in used]
                if not options:
                    break
                nv = options[0]
                used.add((cur, nv))
                prev, cur = cur, nv
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def _opposite_in_quad(face: tuple[int, ...], edge: tuple[int, int]) -> tuple[int, int] | None:
    """For a quad, the edge that shares no vertex with `edge`."""
    if len(face) != 4:
        return None
    f = [int(v) for v in face]
    for i in range(4):
        a, b = f[i], f[(i + 1) % 4]
        if {a, b} == set(edge):
            c, d = f[(i + 2) % 4], f[(i + 3) % 4]
            return (c, d) if c < d else (d, c)
    return None


# --------------------------------------------------------------------------- #
# loop cut
# --------------------------------------------------------------------------- #


def edge_ring(mesh: Mesh, edge, limit: int = 4096) -> list[tuple[int, int]]:
    """Walk the quad ring starting at `edge`, crossing faces to opposite edges."""
    ef = edge_faces(mesh)
    a, b = int(edge[0]), int(edge[1])
    start = (a, b) if a < b else (b, a)
    if start not in ef:
        raise ValueError(f"loop_cut: edge {start} is not part of the mesh")
    ring = [start]
    seen = {start}
    queue = [start]
    while queue and len(ring) < limit:
        cur = queue.pop(0)
        for fi in ef.get(cur, []):
            opp = _opposite_in_quad(mesh.faces[fi], cur)
            if opp is None or opp in seen:
                continue
            seen.add(opp)
            ring.append(opp)
            queue.append(opp)
    return ring


def loop_cut(mesh: Mesh, edge=None, cuts: int = 1, factor: float = 0.5) -> Mesh:
    """Insert `cuts` parallel edge loops across the quad ring through `edge`.

    Each affected face gains the new vertices on its boundary and is then split
    into `cuts + 1` strips, so the result stays watertight instead of leaving
    T-junctions behind.  `factor` is ignored when `cuts > 1` (the loops are spread
    evenly, which is what Blender does).
    """
    cuts = int(cuts)
    if cuts < 1:
        raise ValueError("loop_cut: cuts must be >= 1")
    if not mesh.faces:
        raise ValueError("loop_cut: empty mesh")
    if edge is None:
        edge = mesh.edges()[0]
    ring = edge_ring(mesh, edge)
    if len(ring) < 2:
        raise ValueError("loop_cut: ring is too short (no quad strip through this edge)")

    if cuts == 1:
        params = [float(factor)]
    else:
        params = [(k + 1) / (cuts + 1) for k in range(cuts)]

    verts = [v.copy() for v in mesh.verts]
    on_edge: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for a, b in ring:
        if float(np.linalg.norm(mesh.verts[a] - mesh.verts[b])) < 1e-12:
            continue
        entries = []
        for t in params:
            idx = len(verts)
            verts.append(mesh.verts[a] * (1.0 - t) + mesh.verts[b] * t)
            entries.append((t, idx))
        on_edge[(a, b)] = entries

    # inject every new vertex into the faces that own the cut edge
    injected: list[list[int]] = []
    fresh_marks: list[list[int]] = []
    for f in mesh.faces:
        ring_v = [int(v) for v in f]
        out: list[int] = []
        marks: list[int] = []
        n = len(ring_v)
        for i in range(n):
            a, b = ring_v[i], ring_v[(i + 1) % n]
            out.append(a)
            marks.append(0)
            entries = on_edge.get((a, b) if a < b else (b, a))
            if entries:
                # `t` is measured from the lower index; flip when this corner
                # runs the other way so the loops stay parallel
                ordered = entries if a < b else [(1.0 - t, idx) for t, idx in reversed(entries)]
                for _t, idx in ordered:
                    out.append(idx)
                    marks.append(1)
        injected.append(out)
        fresh_marks.append(marks)

    new_faces: list[tuple[int, ...]] = []
    new_mats: list[int] = []
    for fi, corners in enumerate(injected):
        marks = fresh_marks[fi]
        positions = [i for i, m in enumerate(marks) if m]
        k = cuts
        if len(positions) != 2 * k:
            # the ring ended inside this face: it simply keeps the extra corners
            new_faces.append(tuple(corners))
            new_mats.append(mesh.mats[fi])
            continue
        g1_pos, g2_pos = positions[:k], positions[k:]
        g1 = [corners[p] for p in g1_pos]
        g2 = [corners[p] for p in g2_pos]
        prefix = corners[:g1_pos[0] + 1]
        suffix = corners[g2_pos[-1] + 1:]
        middle = corners[g1_pos[-1] + 1:g2_pos[0]]

        pieces: list[list[int]] = []
        first = list(prefix) + [g2[k - 1]] + list(suffix)
        pieces.append(first)
        for i in range(1, k):
            pieces.append([g1[i - 1], g1[i], g2[k - 1 - i], g2[k - i]])
        pieces.append([g1[k - 1]] + list(middle) + [g2[0]])

        for piece in pieces:
            if len(piece) < 3:
                continue
            pts = np.array([verts[v] for v in piece])
            if polygon_area(pts) <= 1e-14:
                continue
            new_faces.append(tuple(piece))
            new_mats.append(mesh.mats[fi])

    out_mesh = Mesh(np.array(verts), new_faces, new_mats,
                    [dict(m) for m in mesh.materials], dict(mesh.tags))
    return out_mesh.welded()


# --------------------------------------------------------------------------- #
# bridge
# --------------------------------------------------------------------------- #


def _loop_length(loop: list[int]) -> int:
    return len(loop)


def _best_offset(a: list[int], b: list[int], verts: np.ndarray) -> tuple[int, bool]:
    """Rotation + direction that pairs the two loops with the least travel."""
    n = len(a)
    best = (0, False, float("inf"))
    for reverse in (False, True):
        bb = list(reversed(b)) if reverse else list(b)
        for off in range(n):
            cost = 0.0
            for i in range(n):
                cost += float(np.linalg.norm(verts[a[i]] - verts[bb[(i + off) % n]]))
            if cost < best[2]:
                best = (off, reverse, cost)
    return best[0], best[1]


def bridge(mesh: Mesh, loop_a, loop_b, flip: bool = False) -> Mesh:
    """Stitch two equal-length vertex loops with a quad band."""
    a = [int(v) for v in loop_a]
    b = [int(v) for v in loop_b]
    if len(a) < 3 or len(b) < 3:
        raise ValueError("bridge: each loop needs at least 3 vertices")
    if len(a) != len(b):
        raise ValueError(f"bridge: loops differ in length ({len(a)} vs {len(b)})")
    n = len(a)
    off, reverse = _best_offset(a, b, mesh.verts)
    bb = [b[(i + off) % n] for i in range(n)]
    if reverse:
        bb = list(reversed(bb))
    if flip:
        bb = list(reversed(bb))

    faces = [tuple(int(v) for v in f) for f in mesh.faces]
    mats = list(mesh.mats)
    band: list[tuple[int, int, int, int]] = []
    for i in range(n):
        j = (i + 1) % n
        band.append((a[i], a[j], bb[j], bb[i]))

    base = Mesh(mesh.verts.copy(), faces, mats,
                [dict(m) for m in mesh.materials], dict(mesh.tags))
    # pick the winding that gives a positive volume contribution: bridging a hole
    # in a closed solid must not turn the patch inside out
    best_vol = None
    best_band = band
    for candidate in (band, [tuple(reversed(q)) for q in band]):
        trial = Mesh(base.verts.copy(), faces + candidate, mats + [0] * len(candidate),
                     [dict(m) for m in mesh.materials], dict(mesh.tags))
        vol = trial.volume()
        if best_vol is None or vol > best_vol:
            best_vol = vol
            best_band = candidate
    out = Mesh(base.verts.copy(), faces + best_band, mats + [0] * len(best_band),
               [dict(m) for m in mesh.materials], dict(mesh.tags))
    return out.welded()


# --------------------------------------------------------------------------- #
# slide / proportional
# --------------------------------------------------------------------------- #


def slide(mesh: Mesh, verts=None, factor: float = 0.5, axis=None) -> Mesh:
    """Slide vertices along their averaged edge direction.

    `factor` is a fraction of the average incident edge length, so the move
    scales with local topology instead of absolute units.
    """
    out = mesh.copy()
    targets = range(len(out.verts)) if verts is None else [int(v) for v in verts]
    neigh = vertex_neighbors(out)
    direction = None
    if axis is not None:
        direction = np.asarray(axis, dtype=float).reshape(3)
        length = float(np.linalg.norm(direction))
        direction = direction / length if length > 1e-12 else None
    for vi in targets:
        if vi < 0 or vi >= len(out.verts):
            continue
        nbrs = neigh.get(vi, [])
        if not nbrs:
            continue
        if direction is None:
            acc = np.zeros(3)
            total_len = 0.0
            for nb in nbrs:
                d = out.verts[nb] - out.verts[vi]
                length = float(np.linalg.norm(d))
                if length < 1e-12:
                    continue
                acc += d
                total_len += length
            if total_len <= 0:
                continue
            step = acc / max(1, len(nbrs))
            norm = float(np.linalg.norm(step))
            if norm < 1e-12:
                continue
            step = step / norm * (total_len / len(nbrs)) * float(factor)
        else:
            avg = float(np.mean([float(np.linalg.norm(out.verts[nb] - out.verts[vi]))
                                 for nb in nbrs]))
            step = direction * avg * float(factor)
        out.verts[vi] = out.verts[vi] + step
    return out


def proportional(mesh: Mesh, center, delta, radius: float, falloff: str = "smooth") -> Mesh:
    """Displace vertices with a radial falloff (Blender's proportional edit)."""
    out = mesh.copy()
    c = np.asarray(center, dtype=float).reshape(3)
    d = np.asarray(delta, dtype=float).reshape(3)
    r = float(radius)
    if r <= 0:
        raise ValueError("proportional: radius must be positive")
    key = str(falloff).strip().lower()
    for vi, v in enumerate(out.verts):
        t = float(np.linalg.norm(v - c)) / r
        if t >= 1.0:
            continue
        if key in ("smooth", "smoothstep"):
            w = (1.0 - t * t) ** 2
        elif key in ("linear", "lin"):
            w = 1.0 - t
        elif key in ("sharp", "spike"):
            w = (1.0 - t) ** 3
        elif key in ("constant", "flat"):
            w = 1.0
        elif key in ("sphere", "root"):
            w = math.sqrt(max(0.0, 1.0 - t * t))
        else:
            raise ValueError(f"proportional: unknown falloff '{falloff}' "
                             "(smooth|linear|sharp|constant|sphere)")
        out.verts[vi] = v + d * w
    return out


# --------------------------------------------------------------------------- #
# delete / split / join
# --------------------------------------------------------------------------- #


def delete_faces(mesh: Mesh, faces, keep_verts: bool = False) -> Mesh:
    """Remove selected faces; optionally drop the vertices they leave orphaned."""
    from .selectors import select_faces

    indices = select_faces(mesh, faces)
    if not indices:
        raise ValueError("delete: no faces matched the selector")
    drop = set(int(i) for i in indices)
    kept_faces = [tuple(int(v) for v in f) for fi, f in enumerate(mesh.faces) if fi not in drop]
    kept_mats = [m for fi, m in enumerate(mesh.mats) if fi not in drop]
    out = Mesh(mesh.verts.copy(), kept_faces, kept_mats,
               [dict(m) for m in mesh.materials], dict(mesh.tags))
    return out if keep_verts else out.compact()


def close_holes(mesh: Mesh, max_sides: int = 512) -> Mesh:
    """Cap every open boundary loop with a flat n-gon.

    The loops come back wound the same way as the faces that own them, so the
    cap has to run the other way round -- otherwise the patch is inside out and
    the volume comes out wrong even though the mesh is watertight.
    """
    loops = boundary_loops(mesh)
    if not loops:
        return mesh.copy()
    faces = [tuple(int(v) for v in f) for f in mesh.faces]
    mats = list(mesh.mats)
    for loop in loops:
        if len(loop) < 3 or len(loop) > int(max_sides):
            continue
        faces.append(tuple(reversed(loop)))
        mats.append(0)
    out = Mesh(mesh.verts.copy(), faces, mats,
               [dict(m) for m in mesh.materials], dict(mesh.tags)).welded()
    if out.volume() < 0:
        out = out.flipped()
    return out


def split_parts(mesh: Mesh, by: str = "loose") -> list[Mesh]:
    """Split a mesh into connected components, or one part per material."""
    key = str(by).strip().lower()
    if key in ("loose", "component", "islands"):
        parent = list(range(len(mesh.faces)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        owner: dict[tuple[int, int], int] = {}
        for fi, f in enumerate(mesh.faces):
            n = len(f)
            for i in range(n):
                a, b = int(f[i]), int(f[(i + 1) % n])
                k = (a, b) if a < b else (b, a)
                other = owner.get(k)
                if other is None:
                    owner[k] = fi
                else:
                    union(other, fi)
        groups: dict[int, list[int]] = {}
        for fi in range(len(mesh.faces)):
            groups.setdefault(find(fi), []).append(fi)
        return [_subset(mesh, sorted(g)) for g in groups.values()]
    if key in ("material", "mat"):
        groups = {}
        for fi, m in enumerate(mesh.mats):
            groups.setdefault(int(m), []).append(fi)
        return [_subset(mesh, sorted(g)) for g in groups.values()]
    raise ValueError(f"split: unknown mode '{by}' (loose|material)")


def _subset(mesh: Mesh, face_ids: list[int]) -> Mesh:
    used = sorted({int(v) for fi in face_ids for v in mesh.faces[fi]})
    remap = {old: new for new, old in enumerate(used)}
    verts = mesh.verts[used] if used else np.zeros((0, 3))
    faces = [tuple(remap[int(v)] for v in mesh.faces[fi]) for fi in face_ids]
    mats = [mesh.mats[fi] for fi in face_ids]
    return Mesh(verts, faces, mats, [dict(m) for m in mesh.materials], dict(mesh.tags))


def join(meshes) -> Mesh:
    """Concatenate meshes into one, remapping material slots."""
    parts = [m for m in meshes if m is not None and len(m.faces) > 0]
    if not parts:
        return Mesh()
    verts: list[np.ndarray] = []
    faces: list[tuple[int, ...]] = []
    mats: list[int] = []
    materials: list[dict] = []
    slot: dict[str, int] = {}
    for part in parts:
        base = len(verts)
        verts.extend(v.copy() for v in part.verts)
        local_slot: dict[int, int] = {}
        for i, mat in enumerate(part.materials):
            name = str(mat.get("name", f"mat{i}"))
            key = f"{name}|{mat.get('color')}"
            if key not in slot:
                slot[key] = len(materials)
                materials.append(dict(mat))
            local_slot[i] = slot[key]
        for f, m in zip(part.faces, part.mats):
            faces.append(tuple(base + int(v) for v in f))
            mats.append(local_slot.get(int(m), 0))
    if not materials:
        materials = [dict(part.materials[0]) for part in parts[:1]]
    return Mesh(np.array(verts), faces, mats, materials, {})


# --------------------------------------------------------------------------- #
# edge split / triangulate
# --------------------------------------------------------------------------- #


def edge_split(mesh: Mesh, angle: float = 30.0) -> Mesh:
    """Split vertices across sharp edges so shading breaks there.

    Geometry is unchanged; only vertex sharing is broken, which is exactly what
    Blender's Edge Split modifier does (it affects normals, not the silhouette).
    """
    if not mesh.faces:
        return mesh.copy()
    ef = edge_faces(mesh)
    normals = mesh.face_normals()
    limit = math.radians(float(angle))
    # union-find over face corners; corners merge unless the shared edge is sharp
    corner_id: dict[tuple[int, int], int] = {}
    corners: list[tuple[int, int]] = []
    for fi, f in enumerate(mesh.faces):
        for local, v in enumerate(f):
            corner_id[(fi, local)] = len(corners)
            corners.append((fi, int(v)))
    parent = list(range(len(corners)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for (a, b), faces in ef.items():
        if len(faces) != 2:
            continue
        f0, f1 = faces
        dot = float(np.clip(np.dot(normals[f0], normals[f1]), -1.0, 1.0))
        dihedral = math.acos(dot)
        if dihedral > limit:
            continue
        for vert in (a, b):
            c0 = _corner_of(mesh, f0, vert)
            c1 = _corner_of(mesh, f1, vert)
            if c0 is not None and c1 is not None:
                union(corner_id[(f0, c0)], corner_id[(f1, c1)])

    remap: dict[int, int] = {}
    verts: list[np.ndarray] = []
    faces: list[tuple[int, ...]] = []
    for fi, f in enumerate(mesh.faces):
        ring = []
        for local, v in enumerate(f):
            root = find(corner_id[(fi, local)])
            idx = remap.get(root)
            if idx is None:
                idx = len(verts)
                verts.append(mesh.verts[int(v)].copy())
                remap[root] = idx
            ring.append(idx)
        faces.append(tuple(ring))
    out = Mesh(np.array(verts), faces, list(mesh.mats),
               [dict(m) for m in mesh.materials], dict(mesh.tags))
    return out.compact()


def _corner_of(mesh: Mesh, fi: int, vert: int) -> int | None:
    for local, v in enumerate(mesh.faces[fi]):
        if int(v) == int(vert):
            return local
    return None


def triangulate(mesh: Mesh, method: str = "fan") -> Mesh:
    """Convert every face to triangles (fan or ear-clipped)."""
    key = str(method).strip().lower()
    if key not in ("fan", "ear", "earcut", "beauty"):
        raise ValueError(f"triangulate: unknown method '{method}' (fan|ear)")
    faces: list[tuple[int, ...]] = []
    mats: list[int] = []
    for fi, f in enumerate(mesh.faces):
        ring = [int(v) for v in f]
        n = len(ring)
        if n < 3:
            continue
        if n == 3:
            faces.append((ring[0], ring[1], ring[2]))
            mats.append(mesh.mats[fi])
            continue
        if key == "fan":
            for k in range(1, n - 1):
                faces.append((ring[0], ring[k], ring[k + 1]))
                mats.append(mesh.mats[fi])
            continue
        # ear clipping in the face plane
        pts = mesh.verts[ring]
        normal = newell_normal(pts)
        length = float(np.linalg.norm(normal))
        if length < 1e-12:
            continue
        normal = normal / length
        ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        u = np.cross(normal, ref)
        u = u / max(1e-12, float(np.linalg.norm(u)))
        v = np.cross(normal, u)
        flat = np.stack([pts @ u, pts @ v], axis=1)
        for tri in _ear_clip(flat):
            faces.append((ring[tri[0]], ring[tri[1]], ring[tri[2]]))
            mats.append(mesh.mats[fi])
    out = Mesh(mesh.verts.copy(), faces, mats,
               [dict(m) for m in mesh.materials], dict(mesh.tags))
    return out.compact()


def _ear_clip(poly: np.ndarray) -> list[tuple[int, int, int]]:
    """Simple ear clipping for a 2D polygon given counter-clockwise."""
    n = len(poly)
    idx = list(range(n))
    if _area2(poly) < 0:
        idx.reverse()
    out: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        clipped = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if cross <= 1e-14:
                continue
            inside = False
            for other in idx:
                if other in (i0, i1, i2):
                    continue
                if _point_in_tri(poly[other], a, b, c):
                    inside = True
                    break
            if inside:
                continue
            out.append((i0, i1, i2))
            idx.pop(k)
            clipped = True
            break
        if not clipped:
            break
    if len(idx) == 3:
        out.append((idx[0], idx[1], idx[2]))
    return out


def _area2(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _point_in_tri(p, a, b, c) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = d1 < -1e-14 or d2 < -1e-14 or d3 < -1e-14
    has_pos = d1 > 1e-14 or d2 > 1e-14 or d3 > 1e-14
    return not (has_neg and has_pos)


# --------------------------------------------------------------------------- #
# screw
# --------------------------------------------------------------------------- #


def screw(profile, axis: str = "z", turns: float = 1.0, height: float = 0.0,
          segs: int = 32, cap: bool = True) -> Mesh:
    """Sweep a 2D (r, z) profile around `axis`, advancing along it per turn.

    `height = 0` is a plain lathe (the last ring welds onto the first).
    Any non-zero height makes a helix, and the two ends are capped so the result
    is a closed solid -- an open helix is almost never what you want.
    """
    from .mesh import DEFAULT_MATERIAL
    from .primitives import revolve

    pts = [(float(p[0]), float(p[1])) for p in profile]
    if len(pts) < 3:
        raise ValueError("screw: profile needs at least 3 points")
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"screw: unknown axis '{axis}'")
    if abs(height) < 1e-12:
        return revolve(pts, max(3, int(round(segs * max(1e-6, abs(turns))))))

    steps = max(3, int(round(segs * max(1e-6, abs(turns)))))
    # the profile is a closed loop, so drop a repeated last point
    if abs(pts[0][0] - pts[-1][0]) < 1e-12 and abs(pts[0][1] - pts[-1][1]) < 1e-12:
        pts = pts[:-1]
    n = len(pts)
    verts: list[np.ndarray] = []
    grid: list[list[int]] = []
    for k in range(steps + 1):
        frac = k / steps
        ang = 2.0 * math.pi * turns * frac
        dz = float(height) * frac
        c, s = math.cos(ang), math.sin(ang)
        row = []
        for r, z in pts:
            x, y = r * c, r * s
            if key == "z":
                p = np.array([x, y, z + dz])
            elif key == "x":
                p = np.array([z + dz, x, y])
            else:
                p = np.array([y, z + dz, x])
            row.append(len(verts))
            verts.append(p)
        grid.append(row)

    faces: list[tuple[int, ...]] = []
    for k in range(steps):
        for j in range(n):
            j2 = (j + 1) % n
            quad = (grid[k][j], grid[k + 1][j], grid[k + 1][j2], grid[k][j2])
            dedup: list[int] = []
            for v in quad:
                if not dedup or dedup[-1] != v:
                    dedup.append(v)
            while len(dedup) > 1 and dedup[0] == dedup[-1]:
                dedup.pop()
            if len(dedup) >= 3:
                faces.append(tuple(dedup))

    if cap:
        start_cap = tuple(reversed(grid[0]))
        end_cap = tuple(grid[-1])
        # choose windings so both caps face away from the sweep direction
        probe = Mesh(np.array(verts), faces + [start_cap, end_cap],
                     [0] * (len(faces) + 2), [dict(DEFAULT_MATERIAL)])
        if probe.volume() < 0:
            start_cap = tuple(reversed(start_cap))
            end_cap = tuple(reversed(end_cap))
        faces.extend([start_cap, end_cap])

    mesh = Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)])
    return mesh.welded()
