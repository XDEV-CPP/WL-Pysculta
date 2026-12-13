"""Geometric feature extraction and deterministic craftsmanship lint."""

from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh
from .util import fmt_num


def _unique_planes(mesh: Mesh) -> list[tuple[np.ndarray, float, float]]:
    normals = mesh.face_normals()
    groups: list[tuple[np.ndarray, float, float]] = []
    tol = max(mesh.diag(), 1e-9) * 1e-5
    for fi, f in enumerate(mesh.faces):
        n = normals[fi]
        if float(np.linalg.norm(n)) < 0.5:
            continue
        d = float(np.dot(n, mesh.verts[f[0]]))
        area = 0.5 * float(np.linalg.norm(
            np.cross(mesh.verts[f[1]] - mesh.verts[f[0]], mesh.verts[f[2]] - mesh.verts[f[0]])))
        merged = False
        for i, (pn, pd, pa) in enumerate(groups):
            if float(np.dot(pn, n)) > 1.0 - 1e-6 and abs(pd - d) <= tol:
                groups[i] = (pn, pd, pa + area)
                merged = True
                break
        if not merged:
            groups.append((n, d, area))
    return groups


def _fit_cylinder(normals: np.ndarray, offsets: np.ndarray) -> tuple[float, float, float] | None:
    """Solve n_i . c - r = d_i for (cx, cy, r) by least squares."""
    if len(normals) < 3:
        return None
    a = np.column_stack([normals[:, 0], normals[:, 1], -np.ones(len(normals))])
    try:
        sol, *_ = np.linalg.lstsq(a, offsets, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return float(sol[0]), float(sol[1]), float(sol[2])


def _bores(mesh: Mesh) -> list[dict]:
    """RANSAC cylinder fits over radial faces: finds bores and bosses per axis."""
    normals = mesh.face_normals()
    centers = mesh.face_centers()
    found: list[dict] = []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        picks = [fi for fi in range(len(mesh.faces)) if abs(float(normals[fi][axis])) < 0.1]
        if len(picks) < 6:
            continue
        n2 = np.array([[normals[fi][others[0]], normals[fi][others[1]]] for fi in picks])
        c2 = np.array([[centers[fi][others[0]], centers[fi][others[1]]] for fi in picks])
        offsets = np.einsum("ij,ij->i", n2, c2)
        remaining = list(range(len(picks)))
        for _round in range(6):
            if len(remaining) < 6:
                break
            best = None
            step = max(1, len(remaining) // 12)
            for start in range(0, len(remaining), step):
                idx = [remaining[(start + k) % len(remaining)] for k in range(3)]
                fit = _fit_cylinder(n2[idx], offsets[idx])
                if fit is None:
                    continue
                cx, cy, r = fit
                if r <= 0:
                    continue
                dist = np.abs(np.hypot(c2[remaining, 0] - cx, c2[remaining, 1] - cy) - r)
                inliers = [remaining[k] for k in range(len(remaining)) if dist[k] <= max(r * 0.03, 1e-9)]
                if best is None or len(inliers) > len(best[1]):
                    best = ((cx, cy, r), inliers)
            if best is None or len(best[1]) < 6:
                break
            if best[0][2] < mesh.diag() * 2e-3:
                break
            (cx, cy, r), inliers = best
            fit = _fit_cylinder(n2[inliers], offsets[inliers])
            if fit is not None and fit[2] > 0:
                cx, cy, r = fit
            inward = 0
            for k in inliers:
                fi = picks[k]
                radial = np.array([centers[fi][others[0]] - cx, centers[fi][others[1]] - cy])
                outward = np.array([normals[fi][others[0]], normals[fi][others[1]]])
                if float(np.dot(radial, outward)) < 0:
                    inward += 1
            if r < mesh.diag() * 8e-3:
                remaining = [k for k in remaining if k not in set(inliers)]
                continue
            found.append({
                "axis": "xyz"[axis],
                "center": (cx, cy),
                "r": r,
                "kind": "bore" if inward > len(inliers) / 2 else "boss",
                "faces": len(inliers),
            })
            remaining = [k for k in remaining if k not in set(inliers)]
    return found


def _ray_hits(origin: np.ndarray, direction: np.ndarray, verts: np.ndarray, tris: np.ndarray) -> float:
    if len(tris) == 0:
        return float("inf")
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-12
    if not np.any(mask):
        return float("inf")
    f = np.zeros_like(a)
    f[mask] = 1.0 / a[mask]
    s = origin - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("j,ij->i", direction, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    valid = mask & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    if not np.any(valid):
        return float("inf")
    return float(np.min(t[valid]))


def wall_thickness(mesh: Mesh, samples: int = 240) -> dict:
    verts, tris, _ = mesh.tri_mesh()
    if len(tris) == 0:
        return {"min": 0.0, "p01": 0.0, "med": 0.0}
    normals = mesh.face_normals()
    count = min(samples, len(mesh.faces))
    if count == 0:
        return {"min": 0.0, "p01": 0.0, "med": 0.0}
    step = max(1, len(mesh.faces) // count)
    values: list[float] = []
    centers = mesh.face_centers()
    for fi in range(0, len(mesh.faces), step):
        n = normals[fi]
        origin = centers[fi] - n * (mesh.diag() * 1e-6)
        hit = _ray_hits(origin, -n, verts, tris)
        if math.isfinite(hit):
            values.append(hit)
    if not values:
        return {"min": 0.0, "p01": 0.0, "med": 0.0}
    values.sort()
    return {
        "min": values[0],
        "p01": values[max(0, int(len(values) * 0.01) - 1)],
        "med": values[len(values) // 2],
    }


def features_text(name: str, mesh: Mesh) -> str:
    inv = mesh.invariants()
    planes = _unique_planes(mesh)
    bores = _bores(mesh)
    thickness = wall_thickness(mesh)
    lo, hi = mesh.bbox()
    center = (lo + hi) / 2.0
    sym = []
    for axis in range(3):
        mirrored = mesh.verts.copy()
        mirrored[:, axis] = 2 * center[axis] - mirrored[:, axis]
        # cheap symmetry probe: every mirrored vertex has a near neighbour
        d = np.linalg.norm(mirrored[:, None, :] - mesh.verts[None, :, :], axis=2)
        if float(np.max(d.min(axis=1))) <= max(mesh.diag(), 1e-9) * 1e-4:
            sym.append("xyz"[axis])
    parts = [
        f"features({name})",
        f"  V={inv['verts']} F={inv['faces']} g={inv['genus']}",
        f"  planes={len(planes)} bores={sum(1 for b in bores if b['kind'] == 'bore')} "
        f"bosses={sum(1 for b in bores if b['kind'] == 'boss')}",
        f"  wall min={fmt_num(thickness['min'])} p01={fmt_num(thickness['p01'])} "
        f"med={fmt_num(thickness['med'])}",
        f"  symmetry={','.join(sym) if sym else 'none'}",
    ]
    for bore in bores[:6]:
        parts.append(
            f"  {bore['kind']} axis={bore['axis']} r={fmt_num(bore['r'])} "
            f"center=({fmt_num(bore['center'][0])}, {fmt_num(bore['center'][1])}) "
            f"faces={bore['faces']}"
        )
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# lint
# --------------------------------------------------------------------------- #


def _mesh_gap(a: Mesh, b: Mesh) -> float:
    if a.is_empty() or b.is_empty():
        return float("inf")
    alo, ahi = a.bbox()
    blo, bhi = b.bbox()
    gap = 0.0
    for i in range(3):
        gap = max(gap, float(blo[i] - ahi[i]), float(alo[i] - bhi[i]))
    if gap > 0:
        return gap
    va, ta, _ = a.tri_mesh()
    vb, tb, _ = b.tri_mesh()
    if len(ta) == 0 or len(tb) == 0:
        return 0.0
    best = float("inf")
    step = 128
    for start in range(0, len(ta), step):
        tris = ta[start:start + step]
        centers = va[tris].mean(axis=1)
        d = np.linalg.norm(centers[:, None, :] - vb[None, :, :], axis=2)
        best = min(best, float(d.min()))
    return best


def contact_graph(parts: dict) -> list[tuple[str, str, str, float]]:
    names = list(parts)
    out: list[tuple[str, str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = parts[names[i]], parts[names[j]]
            gap = _mesh_gap(a, b)
            scale = max(a.diag(), b.diag(), 1e-9)
            if gap <= scale * 1e-4:
                kind = "CONTACT"
            elif gap <= scale * 0.05:
                kind = "NEAR_GAP"
            elif gap == float("inf"):
                kind = "DISJOINT"
            else:
                kind = "DISJOINT"
            out.append((names[i], names[j], kind, gap))
    return out


def lint_scene(scene) -> str:
    lines: list[str] = []
    issues = 0
    for name, mesh in scene.parts.items():
        inv = mesh.invariants()
        diag = max(mesh.diag(), 1e-9)
        problems: list[str] = []
        if not inv["watertight"]:
            problems.append(f"not watertight ({inv['boundary_edges']} boundary edges)")
        if inv["non_manifold_edges"]:
            problems.append(f"{inv['non_manifold_edges']} non-manifold edges")
        if inv["non_manifold_verts"]:
            problems.append(f"{inv['non_manifold_verts']} non-manifold vertices")
        if inv["volume"] <= 0:
            problems.append("zero volume")
        if inv["degenerate_faces"]:
            problems.append(f"{inv['degenerate_faces']} degenerate faces")
        thickness = wall_thickness(mesh, samples=64)
        if 0 < thickness["min"] < diag * 0.002:
            problems.append(f"thin wall {fmt_num(thickness['min'])}")
        if inv["components"] > 1:
            problems.append(f"{inv['components']} disconnected shells")
        if problems:
            issues += len(problems)
            lines.append(f"{name}: " + "; ".join(problems))
    graph = contact_graph(scene.parts)
    for a, b, kind, gap in graph:
        if kind in ("CONTACT", "NEAR_GAP"):
            lines.append(f"{a} <-> {b}: {kind} gap={fmt_num(gap)}")
    if not lines:
        return "lint: clean"
    header = f"lint: {issues} issue(s)"
    return "\n".join([header] + ["  " + line for line in lines])
