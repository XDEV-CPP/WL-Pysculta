"""UV unwrapping: projections, LSCM conformal unwrap, smart projection, packing.

Everything writes into ``Mesh.uv_layers`` as per-corner UVs shaped
``(n_corners, 2)``, corners ordered face by face.  That layout is what lets a
seam carry two UVs for one vertex; vertex-keyed UVs cannot express a cut.
"""

from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _corner_vertex_list(mesh: Mesh) -> list[int]:
    out: list[int] = []
    for f in mesh.faces:
        out.extend(int(i) for i in f)
    return out


def _loop_triangles_local(mesh: Mesh):
    """(tri verts, tri corner offsets) matching `Mesh.triangulate`."""
    tris: list[tuple[int, int, int]] = []
    corners: list[tuple[int, int, int]] = []
    cursor = 0
    for f in mesh.faces:
        n = len(f)
        for k in range(1, n - 1):
            tris.append((int(f[0]), int(f[k]), int(f[k + 1])))
            corners.append((cursor, cursor + k, cursor + k + 1))
        cursor += n
    return tris, corners


def _dominant_axis(n: np.ndarray) -> int:
    return int(np.argmax(np.abs(n)))


def _signed_area_2d(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def store_uv(mesh: Mesh, uvs, name: str = "UVMap") -> Mesh:
    """Attach a per-corner UV array and return the mesh."""
    uvs = np.asarray(uvs, dtype=float).reshape(-1, 2)
    out = mesh.copy()
    out.uv_layers[name] = uvs
    return out


def get_uv(mesh: Mesh, name: str = "UVMap"):
    arr = mesh.uv_layers.get(name)
    if arr is None:
        return None
    return np.asarray(arr, dtype=float).reshape(-1, 2)


def has_uv(mesh: Mesh, name: str = "UVMap") -> bool:
    return name in mesh.uv_layers


# --------------------------------------------------------------------------- #
# planar projections
# --------------------------------------------------------------------------- #


def project_planar(mesh: Mesh, axis: str = "z", name: str = "UVMap",
                   scale: float = 1.0, offset=(0.0, 0.0)) -> Mesh:
    """Drop one axis and use the other two as UV, normalised to the bbox."""
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"uv: unknown axis '{axis}'")
    drop = "xyz".index(key)
    keep = [i for i in range(3) if i != drop]
    if len(mesh.verts) == 0:
        return store_uv(mesh, np.zeros((0, 2)), name)
    corners = _corner_vertex_list(mesh)
    co = mesh.verts[corners][:, keep]
    lo = co.min(axis=0)
    span = np.maximum(co.max(axis=0) - lo, 1e-12)
    uvs = (co - lo) / span * float(scale) + np.array(offset, dtype=float)
    return store_uv(mesh, uvs, name)


def project_cube(mesh: Mesh, scale: float = 1.0, name: str = "UVMap",
                 margin: float = 0.02) -> Mesh:
    """Box projection: each face uses the axis it points at most.

    The six directions go into a 3x2 atlas grid so opposite sides of the box do
    not land on top of each other.
    """
    if len(mesh.verts) == 0:
        return store_uv(mesh, np.zeros((0, 2)), name)
    normals = mesh.face_normals()
    lo, hi = mesh.bbox()
    size = np.maximum(hi - lo, 1e-12)
    total = sum(len(f) for f in mesh.faces)
    uvs = np.zeros((total, 2))
    cell_of = {
        (0, +1): (0, 0), (0, -1): (1, 0),
        (1, +1): (2, 0), (1, -1): (0, 1),
        (2, +1): (1, 1), (2, -1): (2, 1),
    }
    cursor = 0
    for fi, f in enumerate(mesh.faces):
        ax = _dominant_axis(normals[fi])
        dirn = 1 if normals[fi][ax] >= 0 else -1
        cx, cy = cell_of[(ax, dirn)]
        keep = [i for i in range(3) if i != ax]
        pts = mesh.verts[list(f)][:, keep]
        u = (pts[:, 0] - lo[keep[0]]) / size[keep[0]]
        v = (pts[:, 1] - lo[keep[1]]) / size[keep[1]]
        # mirror so the projected patch is not handed-flipped
        if dirn < 0:
            u = 1.0 - u
        w = 1.0 / 3.0
        h = 1.0 / 2.0
        n = len(f)
        uvs[cursor:cursor + n, 0] = (cx + margin + u * (1.0 - 2 * margin)) * w
        uvs[cursor:cursor + n, 1] = (cy + margin + v * (1.0 - 2 * margin)) * h
        cursor += n
    return store_uv(mesh, uvs * float(scale), name)


def project_cylindrical(mesh: Mesh, axis: str = "z", name: str = "UVMap",
                        scale: float = 1.0, seam: float = 0.0) -> Mesh:
    """Wrap around `axis`: u = angle/2pi, v = height along the axis."""
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"uv: unknown axis '{axis}'")
    ax = "xyz".index(key)
    keep = [i for i in range(3) if i != ax]
    corners = _corner_vertex_list(mesh)
    if not corners:
        return store_uv(mesh, np.zeros((0, 2)), name)
    co = mesh.verts[corners]
    ang = np.arctan2(co[:, keep[1]], co[:, keep[0]]) / (2.0 * math.pi) + 0.5 + float(seam)
    ang = ang % 1.0
    lo, hi = mesh.bbox()
    span = float(hi[ax] - lo[ax]) or 1e-12
    height = (co[:, ax] - lo[ax]) / span
    uvs = np.stack([ang, height], axis=1) * float(scale)
    # fix the wrap: a face whose corners straddle the 0/1 seam must not stretch
    cursor = 0
    for f in mesh.faces:
        n = len(f)
        block = uvs[cursor:cursor + n, 0]
        if len(block) >= 2 and float(block.max() - block.min()) > 0.5:
            uvs[cursor:cursor + n, 0] = np.where(block < 0.5, block + 1.0, block)
        cursor += n
    return store_uv(mesh, uvs, name)


def project_spherical(mesh: Mesh, name: str = "UVMap", scale: float = 1.0,
                      axis: str = "z") -> Mesh:
    """u = longitude, v = latitude (both 0..1)."""
    key = str(axis).strip().lower()
    if key not in ("x", "y", "z"):
        raise ValueError(f"uv: unknown axis '{axis}'")
    ax = "xyz".index(key)
    keep = [i for i in range(3) if i != ax]
    corners = _corner_vertex_list(mesh)
    if not corners:
        return store_uv(mesh, np.zeros((0, 2)), name)
    co = mesh.verts[corners]
    center = (mesh.bbox()[0] + mesh.bbox()[1]) / 2.0
    d = co - center
    radius = float(np.linalg.norm(d, axis=1).max()) or 1e-12
    lon = np.arctan2(d[:, keep[1]], d[:, keep[0]]) / (2.0 * math.pi) + 0.5
    lat = np.arcsin(np.clip(d[:, ax] / radius, -1.0, 1.0)) / math.pi + 0.5
    uvs = np.stack([lon % 1.0, lat], axis=1) * float(scale)
    cursor = 0
    for f in mesh.faces:
        n = len(f)
        block = uvs[cursor:cursor + n, 0]
        if len(block) >= 2 and float(block.max() - block.min()) > 0.5:
            uvs[cursor:cursor + n, 0] = np.where(block < 0.5, block + 1.0, block)
        cursor += n
    return store_uv(mesh, uvs, name)


# --------------------------------------------------------------------------- #
# LSCM conformal unwrap
# --------------------------------------------------------------------------- #


def _chart_faces(mesh: Mesh, faces=None) -> list[int]:
    if faces is None:
        return list(range(len(mesh.faces)))
    from .selectors import select_faces
    return list(select_faces(mesh, faces))


def _chart_loops(mesh: Mesh, chart: list[int]) -> list[list[int]]:
    """Boundary loops of a face subset, as vertex index cycles."""
    edge_count: dict[tuple[int, int], int] = {}
    directed: dict[tuple[int, int], None] = {}
    for fi in chart:
        f = mesh.faces[fi]
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            key = (a, b) if a < b else (b, a)
            edge_count[key] = edge_count.get(key, 0) + 1
    for fi in chart:
        f = mesh.faces[fi]
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            key = (a, b) if a < b else (b, a)
            if edge_count[key] == 1:
                directed[(a, b)] = None
    nxt: dict[int, int] = {}
    for a, b in directed:
        nxt[a] = b
    loops: list[list[int]] = []
    seen: set[int] = set()
    for start in list(nxt):
        if start in seen or start not in nxt:
            continue
        loop = []
        cur = start
        while cur not in seen and cur in nxt:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def lscm(mesh: Mesh, faces=None, name: str = "UVMap") -> Mesh:
    """Least-squares conformal map of one chart, boundary pinned to a circle.

    Solves the standard LSCM system: for each triangle, the conformal energy is
    linear in the unknown UVs once the triangle is expressed in a local 2D frame,
    and pinning two boundary vertices fixes the free rotation/scale.
    """
    chart = _chart_faces(mesh, faces)
    if not chart:
        raise ValueError("unwrap: no faces selected")
    chart_set = set(chart)
    loops = _chart_loops(mesh, chart_set)
    if not loops:
        raise ValueError("unwrap: chart is closed; add a seam first")
    boundary = max(loops, key=len)

    used = sorted({int(v) for fi in chart for v in mesh.faces[fi]})
    index = {v: i for i, v in enumerate(used)}
    n = len(used)
    if n < 3:
        raise ValueError("unwrap: chart too small")
    pinned = {boundary[0], boundary[len(boundary) // 2]} if len(boundary) >= 3 else {boundary[0]}
    if len(pinned) < 2:
        pinned = set(boundary[:2])

    tris, _corners = _loop_triangles_local(
        Mesh(mesh.verts, [mesh.faces[fi] for fi in chart], [0] * len(chart),
             [dict(mesh.materials[0])]))
    tri_verts = [[index[v] for v in t] for t in tris]

    free = [i for i in range(n) if used[i] not in pinned]
    col = {v: i for i, v in enumerate(free)}
    rows: list[dict[int, float]] = []
    rhs: list[float] = []

    # circle initialisation for the pinned vertices
    circ: dict[int, tuple[float, float]] = {}
    for k, vi in enumerate(pinned):
        ang = 2.0 * math.pi * k / max(1, len(pinned))
        circ[vi] = (0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang))

    verts = mesh.verts
    for tri in tri_verts:
        p = [verts[used[i]] for i in tri]
        # local 2D frame of the triangle
        e1 = p[1] - p[0]
        n1 = float(np.linalg.norm(e1))
        if n1 < 1e-12:
            continue
        x_axis = e1 / n1
        e2 = p[2] - p[0]
        y_axis = e2 - x_axis * float(np.dot(e2, x_axis))
        n2 = float(np.linalg.norm(y_axis))
        if n2 < 1e-12:
            continue
        y_axis = y_axis / n2
        local = [(0.0, 0.0), (n1, 0.0),
                 (float(np.dot(e2, x_axis)), float(np.dot(e2, y_axis)))]
        area2 = (local[1][0] - local[0][0]) * (local[2][1] - local[0][1]) \
              - (local[2][0] - local[0][0]) * (local[1][1] - local[0][1])
        if abs(area2) < 1e-14:
            continue
        # Conformal energy of one triangle, written per vertex.
        # For local coords (x_j, y_j) and unknown U_j = (u_j, v_j) the
        # Cauchy-Riemann residuals are
        #   Re = sum_j (dY_j * u_j - dX_j * v_j) / sqrt(2A)
        #   Im = sum_j (dX_j * u_j + dY_j * v_j) / sqrt(2A)
        # where dX/dY are the edge differences of the opposite edge.
        denom = math.sqrt(2.0 * abs(area2)) or 1.0
        for axis in (0, 1):
            row: dict[int, float] = {}
            const = 0.0
            for slot in range(3):
                xj, yj = local[slot]
                # edge opposite to this vertex, in local 2D
                x1, y1 = local[(slot + 1) % 3]
                x2, y2 = local[(slot + 2) % 3]
                d_x = x1 - x2
                d_y = y1 - y2
                if axis == 0:
                    coef_u, coef_v = d_y, -d_x
                else:
                    coef_u, coef_v = d_x, d_y
                coef_u /= denom
                coef_v /= denom
                vi = tri[slot]
                if used[vi] in pinned:
                    px, py = circ[used[vi]]
                    const -= coef_u * px + coef_v * py
                else:
                    c = col[used[vi]]
                    row[c * 2 + 0] = row.get(c * 2 + 0, 0.0) + coef_u
                    row[c * 2 + 1] = row.get(c * 2 + 1, 0.0) + coef_v
            rows.append(row)
            rhs.append(const)

    m = len(free) * 2
    if m == 0:
        uvs = np.zeros((sum(len(mesh.faces[fi]) for fi in chart), 2))
    else:
        a = np.zeros((len(rows), m))
        b = np.zeros(len(rows))
        for r, (row, val) in enumerate(zip(rows, rhs)):
            for c, coef in row.items():
                a[r, c] = coef
            b[r] = val
        # normal equations: LSCM is a least-squares problem, and the sparse system
        # is small enough that a dense solve is fine for chart sizes we produce
        ata = a.T @ a
        atb = a.T @ b
        ata += np.eye(m) * 1e-9  # tiny ridge keeps degenerate charts solvable
        sol = np.linalg.lstsq(ata, atb, rcond=None)[0]
        full = np.zeros((n, 2))
        for vi, p in circ.items():
            full[index[vi]] = p
        for vi, c in col.items():
            full[index[vi]] = (sol[c * 2], sol[c * 2 + 1])
        uvs = np.zeros((sum(len(mesh.faces[fi]) for fi in chart), 2))
        cursor = 0
        for fi in chart:
            for v in mesh.faces[fi]:
                uvs[cursor] = full[index[int(v)]]
                cursor += 1

    # write back only the chart corners, leaving other faces untouched
    out = mesh.copy()
    total = sum(len(f) for f in mesh.faces)
    layer = np.array(out.uv_layers.get(name, np.zeros((total, 2))), dtype=float)
    if layer.shape != (total, 2):
        layer = np.zeros((total, 2))
    cursor = 0
    src = 0
    chart_set_local = set(chart)
    for fi, f in enumerate(mesh.faces):
        nf = len(f)
        if fi in chart_set_local:
            layer[cursor:cursor + nf] = uvs[src:src + nf]
            src += nf
        cursor += nf
    out.uv_layers[name] = layer
    return out


# --------------------------------------------------------------------------- #
# smart projection + packing
# --------------------------------------------------------------------------- #


def _cluster_by_normal(mesh: Mesh, angle_deg: float) -> list[list[int]]:
    """Greedy normal clustering -> one chart per cluster."""
    normals = mesh.face_normals()
    limit = math.cos(math.radians(max(1.0, float(angle_deg))))
    clusters: list[dict] = []
    for fi in range(len(mesh.faces)):
        n = normals[fi]
        placed = False
        for c in clusters:
            if float(np.dot(c["n"], n)) >= limit:
                c["faces"].append(fi)
                acc = c["n"] * len(c["faces"]) + n
                length = float(np.linalg.norm(acc))
                if length > 1e-12:
                    c["n"] = acc / length
                placed = True
                break
        if not placed:
            clusters.append({"n": n.copy(), "faces": [fi]})
    return [c["faces"] for c in clusters]


def smart_project(mesh: Mesh, angle: float = 66.0, name: str = "UVMap") -> Mesh:
    """Cluster faces by normal, then planar-project each cluster onto its plane."""
    if len(mesh.faces) == 0:
        return store_uv(mesh, np.zeros((0, 2)), name)
    clusters = _cluster_by_normal(mesh, angle)
    total = sum(len(f) for f in mesh.faces)
    layer = np.zeros((total, 2))
    offsets: dict[int, int] = {}
    cursor = 0
    for fi, f in enumerate(mesh.faces):
        offsets[fi] = cursor
        cursor += len(f)
    normals = mesh.face_normals()
    for faces in clusters:
        acc = np.zeros(3)
        for fi in faces:
            acc = acc + normals[fi]
        length = float(np.linalg.norm(acc))
        n = acc / length if length > 1e-12 else normals[faces[0]]
        ax = _dominant_axis(n)
        keep = [i for i in range(3) if i != ax]
        # faces in one cluster can have different vertex counts (sphere poles are
        # triangles, the rest quads), so build the normalisation from the flat
        # set of corners instead of one array per face
        all_co = np.array([mesh.verts[int(v)][keep] for fi in faces for v in mesh.faces[fi]],
                          dtype=float)
        lo = all_co.min(axis=0)
        span = np.maximum(all_co.max(axis=0) - lo, 1e-12)
        norm = (all_co - lo) / span
        cursor2 = 0
        for fi in faces:
            nf = len(mesh.faces[fi])
            layer[offsets[fi]:offsets[fi] + nf] = norm[cursor2:cursor2 + nf]
            cursor2 += nf
    return store_uv(mesh, layer, name)


def pack_islands(mesh: Mesh, name: str = "UVMap", margin: float = 0.01,
                 size: float = 1.0) -> Mesh:
    """Scale and arrange UV islands into a square atlas (skyline rows)."""
    uvs = get_uv(mesh, name)
    if uvs is None or len(uvs) == 0:
        raise ValueError("pack: mesh has no UV layer")
    # split corners into islands by face connectivity through shared UV positions
    cursor = 0
    face_span: list[tuple[int, int, int]] = []
    for fi, f in enumerate(mesh.faces):
        face_span.append((fi, cursor, cursor + len(f)))
        cursor += len(f)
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

    seen: dict[tuple[int, int], int] = {}
    for fi, f in enumerate(mesh.faces):
        for i in range(len(f)):
            a, b = int(f[i]), int(f[(i + 1) % len(f)])
            key = (a, b) if a < b else (b, a)
            other = seen.get(key)
            if other is None:
                seen[key] = fi
            else:
                union(other, fi)

    groups: dict[int, list[int]] = {}
    for fi, start, end in face_span:
        groups.setdefault(find(fi), []).append(fi)

    islands: list[tuple[float, float, np.ndarray]] = []  # w, h, corner indices
    for root, faces in groups.items():
        idx = [c for fi in faces for c in range(face_span[fi][1], face_span[fi][2])]
        block = uvs[idx]
        lo = block.min(axis=0)
        hi = block.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-9)
        h = max(float(hi[1] - lo[1]), 1e-9)
        islands.append((w, h, np.array(idx, dtype=np.int64)))
    islands.sort(key=lambda it: it[1], reverse=True)  # tall first, skyline-ish

    inner = max(1e-6, float(size) - margin * 2.0)
    # Start from the scale whose total island area fills the atlas, so packing
    # actually uses the sheet instead of leaving it mostly empty.  Then shrink
    # until the row packer succeeds.
    total_area = sum(w * h for w, h, _ in islands)
    scale = math.sqrt((inner * inner * 0.72) / total_area) if total_area > 0 else 1.0
    scale = min(scale, 1.0)
    x = y = float(margin)
    row_h = 0.0
    placed: list[tuple[np.ndarray, float, float, float]] = []
    for attempt in range(40):
        x = y = float(margin)
        row_h = 0.0
        placed = []
        ok = True
        for w, h, idx in islands:
            sw = w * scale
            sh = h * scale
            if sw > inner or sh > inner:
                ok = False
                break
            if x + sw > float(size) - margin:
                x = float(margin)
                y += row_h + margin
                row_h = 0.0
            if y + sh > float(size) - margin:
                ok = False
                break
            placed.append((idx, x, y, scale))
            x += sw + margin
            row_h = max(row_h, sh)
        if ok:
            break
        scale *= 0.9

    layer = uvs.copy()
    for idx, ox, oy, sc in placed:
        block = uvs[idx]
        lo = block.min(axis=0)
        moved = (block - lo) * sc
        moved[:, 0] += ox
        moved[:, 1] += oy
        layer[idx] = moved
    return store_uv(mesh, layer, name)


def unwrap(mesh: Mesh, method: str = "lscm", faces=None, name: str = "UVMap",
           angle: float = 66.0, scale: float = 1.0) -> Mesh:
    """Dispatch: lscm | cube | cylinder | cylinder-x | sphere | smart | planar`.

    Charts that cannot be unwrapped (closed, no boundary) fall back to
    `smart_project` instead of failing the whole operation.
    """
    method = str(method).strip().lower()
    if method in ("cube", "box"):
        return project_cube(mesh, scale=scale, name=name)
    if method.startswith("cyl"):
        axis = method.split("-")[1] if "-" in method else "z"
        return project_cylindrical(mesh, axis=axis, name=name, scale=scale)
    if method.startswith("sphere"):
        axis = method.split("-")[1] if "-" in method else "z"
        return project_spherical(mesh, name=name, scale=scale, axis=axis)
    if method.startswith("planar"):
        axis = method.split("-")[1] if "-" in method else "z"
        return project_planar(mesh, axis=axis, name=name, scale=scale)
    if method == "smart":
        return smart_project(mesh, angle=angle, name=name)
    if method == "lscm":
        try:
            return lscm(mesh, faces=faces, name=name)
        except ValueError as exc:
            if "closed" not in str(exc):
                raise
            out = smart_project(mesh, angle=angle, name=name)
            out.tags["uv_fallback"] = "smart (chart had no boundary)"
            return out
    raise ValueError(f"unwrap: unknown method '{method}' "
                     "(lscm|cube|cyl|sphere|planar|smart)")


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #


def uv_report(name: str, mesh: Mesh, layer: str = "UVMap") -> str:
    """One-line UV summary: island count, UV/3D area ratio, overlap, texel usage."""
    uvs = get_uv(mesh, layer)
    if uvs is None:
        return f"uv({name}) = none (layers: {', '.join(mesh.uv_layers) or '-'})"
    tris, corners = mesh.loop_triangles()
    uv_area = 0.0
    for cor in corners:
        p = uvs[cor]
        uv_area += 0.5 * abs((p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                             - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]))
    area3d = mesh.surface_area()
    lo = uvs.min(axis=0)
    hi = uvs.max(axis=0)
    span = hi - lo
    ratio = (uv_area / area3d) if area3d > 0 else 0.0
    # island count = connected components of faces in UV space
    cursor = 0
    face_uv_boxes = []
    for f in mesh.faces:
        n = len(f)
        block = uvs[cursor:cursor + n]
        face_uv_boxes.append(block)
        cursor += n
    islands = _count_islands(mesh, uvs, face_uv_boxes)
    outside = bool(lo.min() < -1e-9 or hi.max() > 1.0 + 1e-9)
    return (f"uv({name}) = {len(uvs)} corners, islands {islands}, "
            f"area {uv_area:.4f} vs 3d {area3d:.4f} (ratio {ratio:.3f}), "
            f"range ({lo[0]:.3f},{lo[1]:.3f})..({hi[0]:.3f},{hi[1]:.3f}), "
            f"span {span[0]:.3f}x{span[1]:.3f}"
            + (", outside 0..1" if outside else ""))


def _count_islands(mesh: Mesh, uvs: np.ndarray, face_boxes: list) -> int:
    """Islands = faces connected through geometrically coincident UV corners."""
    import numpy as _np
    corner_of_face: list[list[int]] = []
    cursor = 0
    for f in mesh.faces:
        corner_of_face.append(list(range(cursor, cursor + len(f))))
        cursor += len(f)
    key: dict[tuple[int, int], int] = {}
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

    q = 1e-6
    for fi, corners in enumerate(corner_of_face):
        for c in corners:
            k = (int(round(uvs[c][0] / q)), int(round(uvs[c][1] / q)))
            other = key.get(k)
            if other is None:
                key[k] = fi
            else:
                union(other, fi)
    return len({find(i) for i in range(len(mesh.faces))})
