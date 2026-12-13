"""Zero-GPU software rendering: PNG studio previews and SVG blueprints."""

from __future__ import annotations

import io
import math

import numpy as np

from .mesh import Mesh
from .util import fmt_num

VIEWS = ("quad", "front", "back", "right", "left", "top", "iso")

_VIEW_VECTORS = {
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "top": (0.0, 0.0, 1.0),
    "iso": (0.75, -1.0, 0.62),
}


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    m = np.eye(4)
    m[0, :3] = right
    m[1, :3] = true_up
    m[2, :3] = forward
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _srgb(color) -> np.ndarray:
    values = list(color)[:3]
    while len(values) < 3:
        values.append(0.8)
    return np.array([float(c) for c in values])


def _gather(parts: dict[str, Mesh]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts_all: list[np.ndarray] = []
    tris_all: list[np.ndarray] = []
    colors_all: list[np.ndarray] = []
    base = 0
    for mesh in parts.values():
        if mesh.is_empty():
            continue
        verts, tris, tri_mat = mesh.tri_mesh()
        if len(tris) == 0:
            continue
        verts_all.append(verts)
        tris_all.append(tris + base)
        base += len(verts)
        palette = np.array([_srgb(m.get("color", (0.8, 0.8, 0.8, 1.0))) for m in mesh.materials])
        colors_all.append(palette[tri_mat])
    if not verts_all:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 3))
    return np.vstack(verts_all), np.vstack(tris_all), np.vstack(colors_all)


BG_COLOR = np.array([0.075, 0.086, 0.106], dtype=np.float32)


def _render_view(verts, tris, colors, direction, size: int, supersample: int = 2) -> np.ndarray:
    width = height = size * supersample
    bg = np.empty((height, width, 3), dtype=np.float32)
    bg[:] = BG_COLOR

    if len(tris) == 0:
        return bg

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    center = (lo + hi) / 2.0
    radius = max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-6)
    d = np.array(direction, dtype=float)
    d = d / np.linalg.norm(d)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(d, up))) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    eye = center + d * (radius * 3.1)
    view = _look_at(eye, center, up)

    hom = np.hstack([verts, np.ones((len(verts), 1))])
    cam = hom @ view.T
    cam = cam[:, :3]
    f = 1.0 / math.tan(math.radians(18.0))
    aspect = 1.0
    z = np.maximum(cam[:, 2], 1e-6)
    sx = (cam[:, 0] * f / aspect) / z
    sy = (cam[:, 1] * f) / z
    px = (sx * 0.5 + 0.5) * width
    py = (0.5 - sy * 0.5) * height
    pz = 1.0 / z

    zbuf = np.full((height, width), -np.inf, dtype=np.float32)
    image = bg.copy()

    tri_normals = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    lengths = np.linalg.norm(tri_normals, axis=1)
    lengths[lengths == 0] = 1.0
    tri_normals = tri_normals / lengths[:, None]

    key = np.array([0.45, -0.75, 0.62])
    key = key / np.linalg.norm(key)
    fill = np.array([-0.65, -0.35, 0.2])
    fill = fill / np.linalg.norm(fill)
    lam = np.clip(tri_normals @ key, 0, 1)
    lam2 = np.clip(tri_normals @ fill, 0, 1)
    shade = 0.30 + 0.62 * lam + 0.22 * lam2
    shade = np.clip(shade, 0.0, 1.35)
    face_colors = np.clip(colors * shade[:, None], 0.0, 1.0)

    order = np.argsort(pz[tris].mean(axis=1))
    for ti in order:
        tri = tris[ti]
        x0, y0 = px[tri], py[tri]
        minx = int(max(0, math.floor(x0.min())))
        maxx = int(min(width - 1, math.ceil(x0.max())))
        miny = int(max(0, math.floor(y0.min())))
        maxy = int(min(height - 1, math.ceil(y0.max())))
        if minx > maxx or miny > maxy:
            continue
        xs = np.arange(minx, maxx + 1)
        ys = np.arange(miny, maxy + 1)
        gx, gy = np.meshgrid(xs + 0.5, ys + 0.5)
        d0x, d0y = x0[1] - x0[0], y0[1] - y0[0]
        d1x, d1y = x0[2] - x0[0], y0[2] - y0[0]
        denom = d0x * d1y - d1x * d0y
        if abs(denom) < 1e-12:
            continue
        w0 = ((gx - x0[0]) * d1y - (gy - y0[0]) * d1x) / denom
        w1 = ((gy - y0[0]) * d0x - (gx - x0[0]) * d0y) / denom
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(mask):
            continue
        depth = pz[tri[0]] * w2 + pz[tri[1]] * w0 + pz[tri[2]] * w1
        region = zbuf[miny:maxy + 1, minx:maxx + 1]
        better = mask & (depth > region)
        if not np.any(better):
            continue
        region[better] = depth[better]
        sub = image[miny:maxy + 1, minx:maxx + 1]
        sub[better] = face_colors[ti]

    if supersample > 1:
        from PIL import Image
        img = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8), "RGB")
        img = img.resize((size, size), Image.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255.0
    return image


def render_png(parts: dict[str, Mesh], size: int = 512, view: str = "quad",
               unit: str = "m") -> bytes:
    from PIL import Image

    view = (view or "quad").lower()
    if view not in VIEWS:
        raise ValueError(f"render: unknown view '{view}' (use {'|'.join(VIEWS)})")
    size = int(size)
    if not 16 <= size <= 2048:
        raise ValueError("render: size must be within 16..2048")
    verts, tris, colors = _gather(parts)
    if view == "quad":
        half = max(16, size // 2)
        panels = []
        for name in ("iso", "top", "front", "right"):
            panels.append(_render_view(verts, tris, colors, _VIEW_VECTORS[name], half))
        top = np.hstack([panels[0], panels[1]])
        bottom = np.hstack([panels[2], panels[3]])
        grid = np.vstack([top, bottom])
        grid[:, size // 2 - 1:size // 2 + 1] = BG_COLOR * 0.5
        grid[size // 2 - 1:size // 2 + 1, :] = BG_COLOR * 0.5
        if grid.shape[0] != size or grid.shape[1] != size:
            img = Image.fromarray((np.clip(grid, 0, 1) * 255).astype(np.uint8), "RGB")
            img = img.resize((size, size), Image.LANCZOS)
            grid = np.asarray(img, dtype=np.float32) / 255.0
    else:
        grid = _render_view(verts, tris, colors, _VIEW_VECTORS[view], size)
    img = Image.fromarray((np.clip(grid, 0, 1) * 255).astype(np.uint8), "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# SVG blueprint
# --------------------------------------------------------------------------- #


def _project(verts: np.ndarray, axes: tuple[int, int], flip_y: bool = True) -> np.ndarray:
    out = verts[:, list(axes)].copy()
    if flip_y:
        out[:, 1] = -out[:, 1]
    return out


def _visible_edges(mesh: Mesh, view_dir: np.ndarray) -> list[tuple[int, int, bool]]:
    owners: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(mesh.faces):
        n = len(f)
        for i in range(n):
            a, b = f[i], f[(i + 1) % n]
            key = (a, b) if a < b else (b, a)
            owners.setdefault(key, []).append(fi)
    normals = mesh.face_normals()
    out = []
    for (a, b), faces in owners.items():
        if len(faces) == 1:
            out.append((a, b, True))
            continue
        f1, f2 = faces[0], faces[1]
        front1 = float(np.dot(normals[f1], view_dir)) < -1e-6
        front2 = float(np.dot(normals[f2], view_dir)) < -1e-6
        out.append((a, b, front1 or front2))
    return out


def draw_svg(parts: dict[str, Mesh], unit: str = "m") -> str:
    views = [
        ("FRONT", (0, 2), (0.0, -1.0, 0.0)),
        ("TOP", (0, 1), (0.0, 0.0, 1.0)),
        ("RIGHT", (1, 2), (1.0, 0.0, 0.0)),
    ]
    all_verts = [m.verts for m in parts.values() if not m.is_empty()]
    if not all_verts:
        raise ValueError("draw: nothing to draw")
    verts = np.vstack(all_verts)
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    size = hi - lo
    scale = 1000.0 / max(float(size.max()), 1e-9)
    margin = 90.0
    cell_w = float(size[0]) * scale + margin * 2
    cell_h = float(size[2]) * scale + margin * 2
    cell_w = max(cell_w, 260.0)
    cell_h = max(cell_h, 260.0)
    width = cell_w * 3 + 120
    height = cell_h + 220

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#0f172a}'
        '.dim{stroke:#2563eb;stroke-width:1;fill:none}'
        '.dimtxt{font-size:11px;fill:#2563eb}'
        '.lab{font-size:13px;font-weight:600;letter-spacing:1px}'
        '.edge{stroke:#0f172a;stroke-width:1.1;fill:none}'
        '.hidden{stroke:#cbd5e1;stroke-width:0.7;fill:none;stroke-dasharray:4 3}'
        '</style>',
    ]
    for idx, (label, axes, view_dir) in enumerate(views):
        ox = 40 + idx * cell_w + margin
        oy = 60 + margin
        proj_all = _project(verts, axes)
        base = proj_all.min(axis=0)
        svg.append(f'<g transform="translate({ox - base[0] * scale:.2f},{oy - base[1] * scale:.2f}) scale({scale:.4f})">')
        for mesh in parts.values():
            if mesh.is_empty():
                continue
            for a, b, visible in _visible_edges(mesh, np.array(view_dir, dtype=float)):
                p1 = _project(mesh.verts[[a]], axes)[0]
                p2 = _project(mesh.verts[[b]], axes)[0]
                cls = "edge" if visible else "hidden"
                svg.append(
                    f'<line class="{cls}" x1="{p1[0]:.5f}" y1="{p1[1]:.5f}" '
                    f'x2="{p2[0]:.5f}" y2="{p2[1]:.5f}"/>')
        svg.append("</g>")
        span_w = float(size[axes[0]]) * scale
        span_h = float(size[axes[1]]) * scale
        svg.append(f'<text class="lab" x="{40 + idx * cell_w + margin:.0f}" y="40">{label}</text>')
        svg.append(
            f'<line class="dim" x1="{ox:.0f}" y1="{oy + span_h + 28:.0f}" '
            f'x2="{ox + span_w:.0f}" y2="{oy + span_h + 28:.0f}"/>')
        svg.append(
            f'<text class="dimtxt" x="{ox + span_w / 2 - 18:.0f}" y="{oy + span_h + 22:.0f}">'
            f"{fmt_num(float(size[axes[0]]))}</text>")
        svg.append(
            f'<line class="dim" x1="{ox - 28:.0f}" y1="{oy:.0f}" '
            f'x2="{ox - 28:.0f}" y2="{oy + span_h:.0f}"/>')
        svg.append(
            f'<text class="dimtxt" transform="translate({ox - 36:.0f},{oy + span_h / 2 + 18:.0f}) rotate(-90)">'
            f"{fmt_num(float(size[axes[1]]))}</text>")

    title = ", ".join(parts) if parts else "part"
    svg.append(
        f'<text class="lab" x="40" y="{height - 70:.0f}">SCULTA-PY BLUEPRINT</text>')
    svg.append(
        f'<text class="dimtxt" x="40" y="{height - 50:.0f}">'
        f"{title} | unit {unit} | bbox {fmt_num(float(size[0]))} x "
        f"{fmt_num(float(size[1]))} x {fmt_num(float(size[2]))}</text>")
    svg.append("</svg>")
    return "\n".join(svg)
