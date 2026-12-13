"""Polyhedral mesh kernel: topology, invariants, welding, plane clipping.

The kernel stores polygons (n-gons), not triangles, so CSG results keep clean
planar faces.  Triangles are produced on demand for export and rendering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .util import normalize

DEFAULT_MATERIAL: dict = {
    "name": "default",
    "color": (0.78, 0.78, 0.80, 1.0),
    "metallic": 0.0,
    "roughness": 0.5,
    "alpha": 1.0,
    "emissive": (0.0, 0.0, 0.0),
    "emissive_strength": 1.0,
    "transmission": 0.0,
    "ior": 1.5,
    "double_sided": False,
}


def make_material(**kwargs) -> dict:
    mat = dict(DEFAULT_MATERIAL)
    for key, value in kwargs.items():
        if value is not None:
            mat[key] = value
    return mat


def newell_normal(points: np.ndarray) -> np.ndarray:
    """Polygon normal (area vector) via the edge cross-product sum."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return np.zeros(3)
    px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
    qx = np.empty_like(px)
    qy = np.empty_like(py)
    qz = np.empty_like(pz)
    qx[:-1], qy[:-1], qz[:-1] = px[1:], py[1:], pz[1:]
    qx[-1], qy[-1], qz[-1] = px[0], py[0], pz[0]
    return np.array([
        float(np.sum(py * qz - pz * qy)),
        float(np.sum(pz * qx - px * qz)),
        float(np.sum(px * qy - py * qx)),
    ])


def polygon_area(points: np.ndarray) -> float:
    n = newell_normal(points)
    return 0.5 * float(np.sqrt(float(np.dot(n, n))))


class MeshError(ValueError):
    pass


@dataclass
class Mesh:
    verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    faces: list[tuple[int, ...]] = field(default_factory=list)
    mats: list[int] = field(default_factory=list)
    materials: list[dict] = field(default_factory=lambda: [dict(DEFAULT_MATERIAL)])
    tags: dict = field(default_factory=dict)
    # Per-face-corner UVs: name -> array shaped (n_corners, 2), corners in face
    # order.  Storing by corner (not by vertex) is what lets a seam carry two
    # different UVs for the same vertex, which is mandatory for real unwrapping.
    uv_layers: dict = field(default_factory=dict)
    # Per-vertex colour: name -> array shaped (n_verts, 4), linear RGBA.
    vcolors: dict = field(default_factory=dict)
    # Skin weights: name -> {vertex_index: {bone: weight}}.
    weights: dict = field(default_factory=dict)

    # -- construction ------------------------------------------------------ #
    def __post_init__(self):
        self.verts = np.asarray(self.verts, dtype=float).reshape(-1, 3)
        self.faces = [tuple(int(i) for i in f) for f in self.faces]
        if not self.mats:
            self.mats = [0] * len(self.faces)
        elif len(self.mats) != len(self.faces):
            raise MeshError("mats length must match faces length")
        self._check_layers()

    def _corner_count(self) -> int:
        return sum(len(f) for f in self.faces)

    def _check_layers(self) -> None:
        """Fail loudly on a mis-sized attribute layer.

        Silently keeping a layer whose length no longer matches the topology is
        far worse than raising: every later read would be shifted by one corner
        and the model would just look subtly wrong.
        """
        corners = self._corner_count()
        for name, arr in list(self.uv_layers.items()):
            uvs = np.asarray(arr, dtype=float).reshape(-1, 2)
            if len(uvs) != corners:
                raise MeshError(
                    f"uv layer '{name}' has {len(uvs)} corners, mesh has {corners}")
            self.uv_layers[name] = uvs
        for name, arr in list(self.vcolors.items()):
            cols = np.asarray(arr, dtype=float)
            if cols.ndim == 1:
                cols = cols.reshape(1, -1)
            if cols.shape[1] == 3:
                cols = np.hstack([cols, np.ones((len(cols), 1))])
            if len(cols) != len(self.verts):
                raise MeshError(
                    f"color layer '{name}' has {len(cols)} entries, mesh has {len(self.verts)} verts")
            self.vcolors[name] = cols.reshape(-1, 4)

    @classmethod
    def empty(cls) -> "Mesh":
        return cls()

    @classmethod
    def from_polygons(cls, polys: Iterable[tuple[list, int, dict]], tol: float = 0.0) -> "Mesh":
        """Build a mesh from (points, material_index, material) polygons."""
        verts: list[np.ndarray] = []
        faces: list[tuple[int, ...]] = []
        mats: list[int] = []
        materials: list[dict] = [dict(DEFAULT_MATERIAL)]
        mat_index: dict[int, int] = {}
        for points, mat_id, material in polys:
            if len(points) < 3:
                continue
            idx = []
            for p in points:
                idx.append(len(verts))
                verts.append(np.asarray(p, dtype=float))
            faces.append(tuple(idx))
            if mat_id not in mat_index:
                mat_index[mat_id] = len(materials)
                materials.append(dict(material))
            mats.append(mat_index[mat_id])
        mesh = cls(np.array(verts) if verts else np.zeros((0, 3)), faces, mats, materials)
        if tol > 0:
            mesh = mesh.welded(tol)
        return mesh

    @classmethod
    def from_arrays(cls, verts, tris, material: dict | None = None) -> "Mesh":
        verts = np.asarray(verts, dtype=float).reshape(-1, 3)
        faces = [tuple(int(i) for i in t) for t in tris]
        return cls(verts, faces, [0] * len(faces), [dict(material or DEFAULT_MATERIAL)])

    # -- basics ------------------------------------------------------------ #
    def copy(self) -> "Mesh":
        return Mesh(
            self.verts.copy(),
            list(self.faces),
            list(self.mats),
            [dict(m) for m in self.materials],
            dict(self.tags),
            {k: v.copy() for k, v in self.uv_layers.items()},
            {k: v.copy() for k, v in self.vcolors.items()},
            {k: {vi: dict(w) for vi, w in layer.items()} for k, layer in self.weights.items()},
        )

    def is_empty(self) -> bool:
        return len(self.faces) == 0

    @property
    def n_verts(self) -> int:
        return int(len(self.verts))

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.verts) == 0:
            return np.zeros(3), np.zeros(3)
        return self.verts.min(axis=0), self.verts.max(axis=0)

    def size(self) -> np.ndarray:
        lo, hi = self.bbox()
        return hi - lo

    def center(self) -> np.ndarray:
        lo, hi = self.bbox()
        return (lo + hi) / 2.0

    def diag(self) -> float:
        return float(np.linalg.norm(self.size()))

    def surface_area(self) -> float:
        total = 0.0
        for f in self.faces:
            if len(f) >= 3:
                total += polygon_area(self.verts[list(f)])
        return total

    def volume(self) -> float:
        """Signed volume through the divergence theorem (fan triangulation)."""
        vol = 0.0
        for f in self.faces:
            if len(f) < 3:
                continue
            p0 = self.verts[f[0]]
            for k in range(1, len(f) - 1):
                p1 = self.verts[f[k]]
                p2 = self.verts[f[k + 1]]
                vol += float(np.dot(p0, np.cross(p1, p2)))
        return vol / 6.0

    def face_normal(self, index: int) -> np.ndarray:
        n = newell_normal(self.verts[list(self.faces[index])])
        norm = float(np.linalg.norm(n))
        return n / norm if norm > 0 else n

    def face_normals(self) -> np.ndarray:
        return np.array([self.face_normal(i) for i in range(len(self.faces))]) if self.faces else np.zeros((0, 3))

    def face_centers(self) -> np.ndarray:
        return np.array([self.verts[list(f)].mean(axis=0) for f in self.faces]) if self.faces else np.zeros((0, 3))

    # -- transforms -------------------------------------------------------- #
    def transformed(self, matrix: np.ndarray | None = None, offset: np.ndarray | None = None) -> "Mesh":
        out = self.copy()
        if matrix is not None:
            out.verts = out.verts @ np.asarray(matrix, dtype=float).T
        if offset is not None:
            out.verts = out.verts + np.asarray(offset, dtype=float)
        return out

    def translated(self, offset) -> "Mesh":
        return self.transformed(None, np.asarray(offset, dtype=float))

    def flipped(self) -> "Mesh":
        out = self.copy()
        out.faces = [tuple(reversed(f)) for f in out.faces]
        return out

    # -- topology ---------------------------------------------------------- #
    def edges(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for f in self.faces:
            n = len(f)
            for i in range(n):
                out.append((f[i], f[(i + 1) % n]))
        return out

    def welded(self, tol: float | None = None) -> "Mesh":
        """Merge vertices closer than `tol` and drop degenerate faces."""
        if len(self.verts) == 0:
            return self.copy()
        if tol is None or tol <= 0:
            tol = max(self.diag(), 1e-9) * 1e-7
        key = np.round(self.verts / tol).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        new_verts = self.verts[first]
        new_faces: list[tuple[int, ...]] = []
        new_mats: list[int] = []
        # Flat list of surviving corner indices, so per-corner UVs can be rebuilt
        # in exactly the same order as the surviving faces.
        kept_corners: list[int] = []
        cursor = 0
        for f, m in zip(self.faces, self.mats):
            seen: list[int] = []
            seen_corners: list[int] = []
            for local, i in enumerate(f):
                j = int(inverse[i])
                if not seen or seen[-1] != j:
                    seen.append(j)
                    seen_corners.append(cursor + local)
            while len(seen) > 1 and seen[0] == seen[-1]:
                seen.pop()
                seen_corners.pop()
            cursor += len(f)
            if len(seen) < 3:
                continue
            pts = new_verts[seen]
            if polygon_area(pts) <= tol * tol:
                continue
            new_faces.append(tuple(seen))
            new_mats.append(m)
            kept_corners.extend(seen_corners)
        uv_layers = {}
        for name, arr in self.uv_layers.items():
            uvs = np.asarray(arr, dtype=float).reshape(-1, 2)
            uv_layers[name] = uvs[kept_corners] if kept_corners else np.zeros((0, 2))
        vcolors = {k: v[first] for k, v in self.vcolors.items()}
        weights = {}
        for name, layer in self.weights.items():
            merged: dict[int, dict[str, float]] = {}
            hits: dict[int, int] = {}
            for vi, w in layer.items():
                dst = int(inverse[vi])
                slot = merged.setdefault(dst, {})
                for bone, value in w.items():
                    slot[bone] = slot.get(bone, 0.0) + float(value)
                hits[dst] = hits.get(dst, 0) + 1
            # several old vertices landing on one new vertex must not stack up to
            # a total weight of 3.0 -- average them so the sum stays ~1.0
            for dst, slot in merged.items():
                n = hits.get(dst, 1)
                if n > 1:
                    for bone in slot:
                        slot[bone] /= n
            weights[name] = merged
        tags = dict(self.tags)
        if tags.pop("shape_keys", None) is not None:
            tags["shape_keys_dropped"] = "welded"
        return Mesh(new_verts, new_faces, new_mats, [dict(x) for x in self.materials],
                    tags, uv_layers, vcolors, weights)

    def repair_tjunctions(self, tol: float | None = None) -> "Mesh":
        """Insert vertices that lie on an existing edge (kills T-junctions)."""
        if len(self.verts) == 0 or not self.faces:
            return self.copy()
        if tol is None or tol <= 0:
            tol = max(self.diag(), 1e-9) * 1e-7
        verts = self.verts
        edges = self.edges()
        if not edges:
            return self.copy()
        # a closed, edge-manifold mesh cannot carry T-junctions
        seen: dict[tuple[int, int], int] = {}
        for a, b in edges:
            key = (a, b) if a < b else (b, a)
            seen[key] = seen.get(key, 0) + 1
        if all(count == 2 for count in seen.values()):
            return self.copy()
        targets = [key for key, count in seen.items() if count == 1]
        lengths = [float(np.linalg.norm(verts[a] - verts[b])) for a, b in targets[:5000]]
        avg = float(np.median(lengths)) if lengths else max(self.diag(), 1e-6)
        cell = max(avg * 0.6, tol * 8.0, 1e-9)
        grid: dict[tuple[int, int, int], list[int]] = {}
        keys = np.floor(verts / cell).astype(np.int64)
        for vi, (kx, ky, kz) in enumerate(keys):
            grid.setdefault((int(kx), int(ky), int(kz)), []).append(vi)

        inserts: dict[tuple[int, int], list[tuple[float, int]]] = {}
        for a, b in targets:
            pa, pb = verts[a], verts[b]
            seg = pb - pa
            seg_len = float(np.linalg.norm(seg))
            if seg_len <= tol * 2:
                continue
            direction = seg / seg_len
            steps = max(1, int(math.ceil(seg_len / (cell * 0.5))))
            candidates: set[int] = set()
            for s in range(steps + 1):
                p = pa + direction * (seg_len * s / steps)
                kx, ky, kz = (int(v) for v in np.floor(p / cell))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            bucket = grid.get((kx + dx, ky + dy, kz + dz))
                            if bucket:
                                candidates.update(bucket)
            for vi in candidates:
                if vi == a or vi == b:
                    continue
                t = float(np.dot(verts[vi] - pa, direction))
                if t <= tol or t >= seg_len - tol:
                    continue
                foot = pa + direction * t
                if float(np.linalg.norm(verts[vi] - foot)) > tol:
                    continue
                inserts.setdefault((a, b), []).append((t, vi, t / seg_len))

        if not inserts:
            return self.copy()

        new_faces: list[tuple[int, ...]] = []
        # Per-corner UV remapping: corner -> (source corner, extra interpolated
        # corners) so layers survive the injection without shifting.
        corner_plan: list[list] = []   # per new corner: ("copy", idx) or ("lerp", a_uv, b_uv, u)
        uv_arrays = {k: np.asarray(v, dtype=float).reshape(-1, 2).tolist()
                     for k, v in self.uv_layers.items()}
        new_uvs = {k: [] for k in uv_arrays}
        cursor = 0
        for f in self.faces:
            out: list[int] = []
            n = len(f)
            for i in range(n):
                a, b = f[i], f[(i + 1) % n]
                out.append(a)
                for name, table in uv_arrays.items():
                    new_uvs[name].append(table[cursor + i])
                extra = inserts.get((min(a, b), max(a, b)))
                if extra:
                    for _t, vi, s in sorted(extra, reverse=(a > b)):
                        if vi not in out:
                            out.append(vi)
                            # s is measured from the low index; flip it when this
                            # corner runs high -> low
                            u = s if a < b else 1.0 - s
                            for name, table in uv_arrays.items():
                                ua = table[cursor + i]
                                ub = table[cursor + (i + 1) % n]
                                new_uvs[name].append([
                                    ua[0] + (ub[0] - ua[0]) * u,
                                    ua[1] + (ub[1] - ua[1]) * u,
                                ])
            cursor += n
            new_faces.append(tuple(out))
        uv_layers = {k: np.array(v, dtype=float).reshape(-1, 2) for k, v in new_uvs.items()}
        return Mesh(self.verts.copy(), new_faces, list(self.mats),
                    [dict(m) for m in self.materials], dict(self.tags),
                    uv_layers,
                    {k: v.copy() for k, v in self.vcolors.items()},
                    {k: {vi: dict(w) for vi, w in layer.items()} for k, layer in self.weights.items()})

    def compact(self) -> "Mesh":
        """Drop vertices no face references (keeps euler/genus honest)."""
        used = sorted({i for f in self.faces for i in f})
        if len(used) == len(self.verts):
            return self
        remap = {old: new for new, old in enumerate(used)}
        verts = self.verts[used] if used else np.zeros((0, 3))
        faces = [tuple(remap[i] for i in f) for f in self.faces]
        vcolors = {k: v[used] if used else np.zeros((0, 4)) for k, v in self.vcolors.items()}
        weights = {
            k: {remap[vi]: dict(w) for vi, w in layer.items() if vi in remap}
            for k, layer in self.weights.items()
        }
        tags = dict(self.tags)
        if tags.pop("shape_keys", None) is not None:
            tags["shape_keys_dropped"] = "compacted"
        return Mesh(verts, faces, list(self.mats),
                    [dict(m) for m in self.materials], tags,
                    {k: v.copy() for k, v in self.uv_layers.items()}, vcolors, weights)

    def cleaned(self, tol: float | None = None) -> "Mesh":
        if tol is None or tol <= 0:
            tol = max(self.diag(), 1e-9) * 1e-7
        return self.welded(tol).repair_tjunctions(tol).welded(tol * 0.5)

    # -- triangulation ----------------------------------------------------- #
    def triangulate(self) -> np.ndarray:
        tris: list[tuple[int, int, int]] = []
        for f in self.faces:
            if len(f) == 3:
                tris.append((f[0], f[1], f[2]))
            elif len(f) > 3:
                for k in range(1, len(f) - 1):
                    tris.append((f[0], f[k], f[k + 1]))
        return np.array(tris, dtype=np.int64).reshape(-1, 3)

    def loop_triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """(triangle vertex indices, triangle corner offsets into uv arrays).

        Both arrays share the fan triangulation used by `triangulate`, so a
        per-corner UV layer can be indexed with the offsets and stays aligned
        with the exported triangles.
        """
        tris: list[tuple[int, int, int]] = []
        corners: list[tuple[int, int, int]] = []
        cursor = 0
        for f in self.faces:
            n = len(f)
            for k in range(1, n - 1):
                tris.append((f[0], f[k], f[k + 1]))
                corners.append((cursor, cursor + k, cursor + k + 1))
            cursor += n
        return (np.array(tris, dtype=np.int64).reshape(-1, 3),
                np.array(corners, dtype=np.int64).reshape(-1, 3))

    def tri_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (verts, tris, per-triangle material index)."""
        tris = self.triangulate()
        tri_mat = np.zeros(len(tris), dtype=np.int64)
        cursor = 0
        for f, m in zip(self.faces, self.mats):
            count = max(0, len(f) - 2)
            tri_mat[cursor:cursor + count] = m
            cursor += count
        return self.verts, tris, tri_mat

    # -- invariants -------------------------------------------------------- #
    def invariants(self) -> dict:
        verts = self.verts
        nan_verts = int(np.sum(~np.isfinite(verts))) if len(verts) else 0
        edges = self.edges()
        counts: dict[tuple[int, int], int] = {}
        oriented: dict[tuple[int, int], int] = {}
        degenerate = 0
        for f in self.faces:
            if len(f) < 3:
                degenerate += 1
                continue
            if polygon_area(self.verts[list(f)]) <= 1e-12:
                degenerate += 1
            n = len(f)
            for i in range(n):
                a, b = f[i], f[(i + 1) % n]
                key = (a, b) if a < b else (b, a)
                counts[key] = counts.get(key, 0) + 1
                oriented[(a, b)] = oriented.get((a, b), 0) + 1
        boundary = sum(1 for c in counts.values() if c == 1)
        non_manifold = sum(1 for c in counts.values() if c > 2)
        bad_winding = 0
        for (a, b), c in oriented.items():
            if c > 1:
                bad_winding += 1
            elif (b, a) not in oriented and counts.get((a, b) if a < b else (b, a), 0) == 2:
                bad_winding += 1
        V, E, F = len(verts), len(counts), len(self.faces)
        euler = V - E + F
        closed = boundary == 0 and non_manifold == 0
        vnm = self.vertex_non_manifold()
        comps = self.component_count()
        genus = int(round((2 * comps - euler) / 2)) if closed and vnm == 0 else 0
        vol = self.volume()
        area = self.surface_area()
        lo, hi = self.bbox()
        return {
            "verts": V,
            "edges": E,
            "faces": F,
            "tris": int(sum(max(0, len(f) - 2) for f in self.faces)),
            "watertight": bool(closed),
            "non_manifold_edges": int(non_manifold),
            "non_manifold_verts": int(vnm),
            "boundary_edges": int(boundary),
            "euler": int(euler),
            "genus": genus,
            "consistent_winding": bool(bad_winding == 0),
            "degenerate_faces": int(degenerate),
            "nan_verts": int(nan_verts),
            "components": comps,
            "signed_volume": float(vol),
            "volume": float(abs(vol)),
            "surface_area": float(area),
            "bbox_min": [float(x) for x in lo],
            "bbox_max": [float(x) for x in hi],
            "size": [float(x) for x in (hi - lo)],
            "tags": dict(self.tags),
        }

    def ok(self) -> bool:
        inv = self.invariants()
        return (
            inv["watertight"]
            and inv["non_manifold_edges"] == 0
            and inv["nan_verts"] == 0
            and inv["degenerate_faces"] == 0
            and inv["volume"] > 0
        )

    def vertex_non_manifold(self) -> int:
        """Count vertices whose incident faces form more than one fan."""
        incident: dict[int, list[int]] = {}
        links: dict[int, list[tuple[int, int]]] = {}
        for fi, f in enumerate(self.faces):
            for vi in f:
                incident.setdefault(vi, []).append(fi)
        for key, faces in self._edge_faces().items():
            if len(faces) == 2:
                a, b = key
                links.setdefault(a, []).append((faces[0], faces[1]))
                links.setdefault(b, []).append((faces[0], faces[1]))
        bad = 0
        for vi, faces in incident.items():
            if len(faces) <= 1:
                continue
            parent = {fi: fi for fi in faces}

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for f1, f2 in links.get(vi, []):
                r1, r2 = find(f1), find(f2)
                if r1 != r2:
                    parent[r2] = r1
            if len({find(fi) for fi in faces}) > 1:
                bad += 1
        return bad

    def _edge_faces(self) -> dict[tuple[int, int], list[int]]:
        owners: dict[tuple[int, int], list[int]] = {}
        for fi, f in enumerate(self.faces):
            n = len(f)
            for i in range(n):
                a, b = f[i], f[(i + 1) % n]
                key = (a, b) if a < b else (b, a)
                owners.setdefault(key, []).append(fi)
        return owners

    def component_count(self) -> int:
        parent = list(range(len(self.faces)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        edge_owner: dict[tuple[int, int], int] = {}
        for fi, f in enumerate(self.faces):
            n = len(f)
            for i in range(n):
                a, b = f[i], f[(i + 1) % n]
                key = (a, b) if a < b else (b, a)
                if key in edge_owner:
                    union(fi, edge_owner[key])
                else:
                    edge_owner[key] = fi
        return len({find(i) for i in range(len(self.faces))})

    # -- smoothing --------------------------------------------------------- #
    def vertex_normals(self, angle_deg: float = 35.0) -> np.ndarray:
        """Angle-weighted smooth normals (falls back to face normals per corner)."""
        normals = np.zeros_like(self.verts)
        if not self.faces:
            return normals
        cos_limit = math.cos(math.radians(angle_deg))
        face_normals = self.face_normals()
        incident: dict[int, list[int]] = {}
        for fi, f in enumerate(self.faces):
            for vi in f:
                incident.setdefault(vi, []).append(fi)
        for vi, faces in incident.items():
            own = face_normals[faces]
            acc = np.zeros(3)
            for fi in faces:
                n = face_normals[fi]
                if float(np.dot(n, own.mean(axis=0))) >= cos_limit or angle_deg <= 0:
                    acc = acc + n
                else:
                    acc = acc + n * 0.0
            length = float(np.linalg.norm(acc))
            normals[vi] = acc / length if length > 1e-12 else own.mean(axis=0)
        return normals

    # -- slicing ----------------------------------------------------------- #
    def section(self, z: float) -> tuple[int, float]:
        """Cross-section loops and area of the mesh at plane Z."""
        verts, tris, _ = self.tri_mesh()
        if len(tris) == 0:
            return 0, 0.0
        zs = verts[tris][:, :, 2]
        segs: list[tuple[np.ndarray, np.ndarray]] = []
        for i, tri in enumerate(tris):
            pts = []
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                za, zb = verts[a, 2], verts[b, 2]
                if (za - z) * (zb - z) < 0:
                    t = (z - za) / (zb - za)
                    pts.append(verts[a] + (verts[b] - verts[a]) * t)
                elif abs(za - z) < 1e-12 and abs(zb - z) < 1e-12:
                    pass
            if len(pts) == 2:
                segs.append((pts[0], pts[1]))
        if not segs:
            return 0, 0.0
        loops = _chain_segments(segs)
        if not loops:
            return 0, 0.0
        polys = [np.array(loop) for loop in loops if len(loop) >= 3]
        if not polys:
            return 0, 0.0
        signed = [0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
                  for p in polys]
        area = 0.0
        for i, poly in enumerate(polys):
            depth = 0
            probe = poly[0]
            for j, other in enumerate(polys):
                if i == j:
                    continue
                if _point_in_loop(probe[0], probe[1], other):
                    depth += 1
            area += abs(signed[i]) if depth % 2 == 0 else -abs(signed[i])
        return len(polys), abs(area)

    # -- combination ------------------------------------------------------- #
    def merged(self, other: "Mesh") -> "Mesh":
        offset = len(self.verts)
        verts = np.vstack([self.verts, other.verts]) if len(other.verts) else self.verts.copy()
        faces = list(self.faces) + [tuple(i + offset for i in f) for f in other.faces]
        mat_map = {0: 0}
        materials = [dict(m) for m in self.materials]
        for i, m in enumerate(other.materials):
            if i == 0:
                continue
            mat_map[i] = len(materials)
            materials.append(dict(m))
        mats = list(self.mats) + [mat_map.get(m, 0) for m in other.mats]
        return Mesh(verts, faces, mats, materials, dict(self.tags))


def _point_in_loop(x: float, y: float, poly: np.ndarray) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        if (y1 > y) != (y2 > y):
            t = (y - y1) / (y2 - y1) if y2 != y1 else 0.0
            if x < x1 + t * (x2 - x1):
                inside = not inside
    return inside


def _chain_segments(segs: list[tuple[np.ndarray, np.ndarray]], tol: float = 1e-9):
    """Chain unordered 2-point segments into closed loops."""
    remaining = [(a.copy(), b.copy()) for a, b in segs]
    loops: list[list[np.ndarray]] = []
    while remaining:
        a, b = remaining.pop()
        loop = [a, b]
        guard = 0
        while guard < 100000:
            guard += 1
            tail = loop[-1]
            found = None
            for i, (c, d) in enumerate(remaining):
                if np.linalg.norm(c - tail) <= tol:
                    found = (i, c, d, False)
                    break
                if np.linalg.norm(d - tail) <= tol:
                    found = (i, c, d, True)
                    break
            if found is None:
                break
            i, c, d, flip = found
            remaining.pop(i)
            loop.append(c if flip else d)
            if np.linalg.norm(loop[-1] - loop[0]) <= tol:
                loop.pop()
                break
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def clip_halfspace(mesh: Mesh, normal: np.ndarray, offset: float, eps: float | None = None) -> Mesh:
    """Keep the half-space {x : normal . x <= offset} and cap the cut."""
    if mesh.is_empty():
        return mesh.copy()
    n = normalize(np.asarray(normal, dtype=float))
    if eps is None or eps <= 0:
        eps = max(mesh.diag(), 1e-9) * 1e-9
    d = mesh.verts @ n - offset
    new_faces: list[tuple[int, ...]] = []
    new_mats: list[int] = []
    verts = [v for v in mesh.verts]
    seg_list: list[tuple[int, int]] = []
    vert_index: dict[tuple[int, int], int] = {}

    def add_point(p: np.ndarray) -> int:
        key = (int(round(p[0] / eps)), int(round(p[1] / eps)), int(round(p[2] / eps)))
        if key in vert_index:
            return vert_index[key]
        verts.append(p)
        idx = len(verts) - 1
        vert_index[key] = idx
        return idx

    for f, m in zip(mesh.faces, mesh.mats):
        dists = [float(d[i]) for i in f]
        sides = [1 if dv > eps else (-1 if dv < -eps else 0) for dv in dists]
        if all(s <= 0 for s in sides):
            # fully kept (or coplanar facing the kept side)
            if all(s == 0 for s in sides):
                fn = newell_normal(mesh.verts[list(f)])
                if float(np.dot(fn, n)) < 0:
                    continue
            new_faces.append(f)
            new_mats.append(m)
            continue
        if all(s > 0 for s in sides):
            continue
        kept: list[int] = []
        entry = exit_ = None
        poly = list(f)
        count = len(poly)
        for i in range(count):
            cur, nxt = poly[i], poly[(i + 1) % count]
            sc, sn = sides[i], sides[(i + 1) % count]
            dc, dn = dists[i], dists[(i + 1) % count]
            if sc <= 0:
                kept.append(cur)
            if sc <= 0 and sn > 0:
                # leaving the kept half-space
                if sc == 0:
                    idx = add_point(mesh.verts[cur])
                else:
                    t = dc / (dc - dn)
                    idx = add_point(mesh.verts[cur] + (mesh.verts[nxt] - mesh.verts[cur]) * t)
                kept.append(idx)
                exit_ = idx
            elif sc > 0 and sn <= 0:
                # re-entering the kept half-space
                if sn == 0:
                    idx = add_point(mesh.verts[nxt])
                else:
                    t = dc / (dc - dn)
                    idx = add_point(mesh.verts[cur] + (mesh.verts[nxt] - mesh.verts[cur]) * t)
                kept.append(idx)
                entry = idx
        # remove consecutive duplicates
        cleaned: list[int] = []
        for idx in kept:
            if not cleaned or cleaned[-1] != idx:
                cleaned.append(idx)
        while len(cleaned) > 2 and cleaned[0] == cleaned[-1]:
            cleaned.pop()
        if len(cleaned) >= 3:
            new_faces.append(tuple(cleaned))
            new_mats.append(m)
        if entry is not None and exit_ is not None and entry != exit_:
            seg_list.append((entry, exit_))

    if seg_list:
        loops = _chain_index_segments(seg_list)
        cap_material = mesh.materials[0] if mesh.materials else dict(DEFAULT_MATERIAL)
        cap_mat_index = 0
        for loop in loops:
            if len(loop) < 3:
                continue
            pts = np.array([verts[i] for i in loop])
            area = polygon_area(pts)
            if area <= (eps * eps):
                continue
            new_faces.append(tuple(loop))
            new_mats.append(cap_mat_index)
            cap_material = cap_material  # keep reference for clarity
    out = Mesh(np.array(verts) if verts else np.zeros((0, 3)), new_faces, new_mats,
               [dict(x) for x in mesh.materials], dict(mesh.tags))
    return out.compact()


def _chain_index_segments(segs: list[tuple[int, int]]) -> list[list[int]]:
    """Chain (entry -> exit) index segments into loops."""
    remaining = list(segs)
    loops: list[list[int]] = []
    while remaining:
        a, b = remaining.pop()
        loop = [a, b]
        guard = 0
        while guard < 100000:
            guard += 1
            tail = loop[-1]
            found = None
            for i, (c, d) in enumerate(remaining):
                if c == tail:
                    found = (i, c, d, False)
                    break
                if d == tail:
                    found = (i, c, d, True)
                    break
            if found is None:
                break
            i, c, d, flip = found
            remaining.pop(i)
            nxt = c if flip else d
            if nxt == loop[0]:
                break
            loop.append(nxt)
        if len(loop) >= 3:
            loops.append(loop)
    return loops
