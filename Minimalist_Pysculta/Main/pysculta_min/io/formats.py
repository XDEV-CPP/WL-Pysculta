"""Import and export: GLB, OBJ, STL, 3MF and STEP (AP214 faceted B-Rep)."""

from __future__ import annotations

import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np

from ..mesh import DEFAULT_MATERIAL, Mesh, make_material
from ..util import fmt_num, meters_per_unit, unit_3mf


class ExportError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c: float) -> float:
    return c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def _part_arrays(mesh: Mesh, smooth_angle: float, scale: float) -> list[dict]:
    """Per-material triangle soup with positions, normals and indices (Y-up)."""
    verts, tris, tri_mat = mesh.tri_mesh()
    if len(tris) == 0:
        return []
    verts = verts * scale
    # Z-up -> Y-up
    verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=1)
    groups: list[dict] = []
    normals = mesh.face_normals()
    smooth = smooth_angle > 0
    if smooth:
        vn = mesh.vertex_normals(smooth_angle)
        vn = np.stack([vn[:, 0], vn[:, 2], -vn[:, 1]], axis=1)
    for mat_index in sorted(set(int(m) for m in tri_mat)):
        sel = tri_mat == mat_index
        sub = tris[sel]
        if smooth:
            pos = verts.reshape(-1, 3)
            nrm = vn.reshape(-1, 3)
            groups.append({
                "positions": pos.astype(np.float32),
                "normals": nrm.astype(np.float32),
                "indices": sub.reshape(-1).astype(np.uint32),
                "material": mat_index,
            })
        else:
            used = np.unique(sub)
            remap = {int(old): i for i, old in enumerate(used)}
            pos = verts[used]
            fn = normals[sel]
            fn = np.stack([fn[:, 0], fn[:, 2], -fn[:, 1]], axis=1)
            nrm = np.repeat(fn, 3, axis=0)
            idx = np.array([remap[int(i)] for i in sub.reshape(-1)], dtype=np.uint32)
            groups.append({
                "positions": pos.astype(np.float32),
                "normals": nrm.astype(np.float32),
                "indices": idx,
                "material": mat_index,
            })
    return groups


def _material_json(material: dict) -> dict:
    color = material.get("color") or (0.78, 0.78, 0.80, 1.0)
    rgba = list(color) + [1.0] * (4 - len(color))
    base = [_srgb_to_linear(float(c)) for c in rgba[:3]]
    alpha = float(material.get("alpha", rgba[3]))
    out: dict = {
        "name": str(material.get("name", "material")),
        "pbrMetallicRoughness": {
            "baseColorFactor": [base[0], base[1], base[2], alpha],
            "metallicFactor": float(material.get("metallic", 0.0)),
            "roughnessFactor": float(material.get("roughness", 0.5)),
        },
        "doubleSided": bool(material.get("double_sided", False)),
    }
    emissive = material.get("emissive") or (0.0, 0.0, 0.0)
    strength = float(material.get("emissive_strength", 1.0))
    if any(float(c) > 0 for c in emissive):
        out["emissiveFactor"] = [min(1.0, _srgb_to_linear(float(c))) for c in emissive]
        if strength != 1.0:
            out.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                "emissiveStrength": strength}
    if alpha < 1.0:
        out["alphaMode"] = "BLEND"
    transmission = float(material.get("transmission", 0.0))
    if transmission > 0:
        ext = out.setdefault("extensions", {})
        ext["KHR_materials_transmission"] = {"transmissionFactor": transmission}
        ext["KHR_materials_ior"] = {"ior": float(material.get("ior", 1.5))}
    return out


# --------------------------------------------------------------------------- #
# GLB
# --------------------------------------------------------------------------- #


def export_glb(parts: dict[str, Mesh], unit: str = "m", smooth_angle: float = 35.0) -> bytes:
    scale = meters_per_unit(unit)
    buffer = bytearray()
    accessors: list[dict] = []
    views: list[dict] = []
    meshes_json: list[dict] = []
    nodes: list[dict] = []
    materials: list[dict] = []
    material_lookup: dict[str, int] = {}
    extensions_used: set[str] = set()

    def add_view(data: bytes, target: int) -> int:
        while len(buffer) % 4:
            buffer.append(0)
        offset = len(buffer)
        buffer.extend(data)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        return len(views) - 1

    for name, mesh in parts.items():
        if mesh.is_empty():
            continue
        angle = float(mesh.tags.get("smooth_angle", smooth_angle))
        groups = _part_arrays(mesh, angle, scale)
        if not groups:
            continue
        primitives = []
        for group in groups:
            pos = group["positions"]
            nrm = group["normals"]
            idx = group["indices"]
            pos_view = add_view(pos.tobytes(), 34962)
            nrm_view = add_view(nrm.tobytes(), 34962)
            idx_view = add_view(idx.tobytes(), 34963)
            accessors.append({
                "bufferView": pos_view, "componentType": 5126, "count": int(len(pos)),
                "type": "VEC3",
                "min": [float(x) for x in pos.min(axis=0)],
                "max": [float(x) for x in pos.max(axis=0)],
            })
            pos_acc = len(accessors) - 1
            accessors.append({
                "bufferView": nrm_view, "componentType": 5126, "count": int(len(nrm)),
                "type": "VEC3",
            })
            nrm_acc = len(accessors) - 1
            accessors.append({
                "bufferView": idx_view, "componentType": 5125, "count": int(len(idx)),
                "type": "SCALAR",
            })
            idx_acc = len(accessors) - 1
            material = mesh.materials[min(group["material"], len(mesh.materials) - 1)]
            key = json.dumps(_material_json(material), sort_keys=True)
            if key not in material_lookup:
                entry = _material_json(material)
                for ext in entry.get("extensions", {}):
                    extensions_used.add(ext)
                material_lookup[key] = len(materials)
                materials.append(entry)
            primitives.append({
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "indices": idx_acc,
                "material": material_lookup[key],
                "mode": 4,
            })
        meshes_json.append({"name": name, "primitives": primitives})
        pivot = mesh.tags.get("pivot")
        node = {"name": name, "mesh": len(meshes_json) - 1}
        if pivot:
            node["translation"] = [float(v) for v in pivot]
        nodes.append(node)

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "pysculta-py"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes_json,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(buffer)}],
    }
    if materials:
        gltf["materials"] = materials
    if extensions_used:
        gltf["extensionsUsed"] = sorted(extensions_used)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    while len(buffer) % 4:
        buffer.append(0)
    total = 12 + 8 + len(json_bytes) + 8 + len(buffer)
    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<II", 2, total))
    out.extend(struct.pack("<I", len(json_bytes)))
    out.extend(b"JSON")
    out.extend(json_bytes)
    out.extend(struct.pack("<I", len(buffer)))
    out.extend(b"BIN\x00")
    out.extend(buffer)
    return bytes(out)


# --------------------------------------------------------------------------- #
# OBJ / STL / 3MF
# --------------------------------------------------------------------------- #


def export_obj(parts: dict[str, Mesh], unit: str = "m") -> str:
    lines: list[str] = ["# pysculta-py export", f"# unit {unit}"]
    offset = 1
    for name, mesh in parts.items():
        if mesh.is_empty():
            continue
        lines.append(f"o {name}")
        for v in mesh.verts:
            lines.append(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}")
        for f in mesh.faces:
            idx = " ".join(str(offset + i) for i in f)
            lines.append(f"f {idx}")
        offset += len(mesh.verts)
    return "\n".join(lines) + "\n"


def export_stl(parts: dict[str, Mesh], unit: str = "m") -> bytes:
    tris_all = []
    for mesh in parts.values():
        if mesh.is_empty():
            continue
        verts, tris, _ = mesh.tri_mesh()
        if len(tris) == 0:
            continue
        tris_all.append((verts, tris))
    header = b"pysculta-py binary STL".ljust(80, b"\x00")
    count = sum(len(t) for _v, t in tris_all)
    out = bytearray(header)
    out.extend(struct.pack("<I", count))
    for verts, tris in tris_all:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        length = np.linalg.norm(n, axis=1)
        length[length == 0] = 1.0
        n = n / length[:, None]
        for i in range(len(tris)):
            out.extend(struct.pack("<3f", *n[i]))
            out.extend(struct.pack("<3f", *v0[i]))
            out.extend(struct.pack("<3f", *v1[i]))
            out.extend(struct.pack("<3f", *v2[i]))
            out.extend(struct.pack("<H", 0))
    return bytes(out)


def export_3mf(parts: dict[str, Mesh], unit: str = "m") -> bytes:
    import io as _io

    objects = []
    items = []
    object_id = 1
    for name, mesh in parts.items():
        if mesh.is_empty():
            continue
        verts, tris, _ = mesh.tri_mesh()
        if len(tris) == 0:
            continue
        v_lines = "".join(
            f'<vertex x="{v[0]:.9g}" y="{v[1]:.9g}" z="{v[2]:.9g}"/>' for v in verts
        )
        t_lines = "".join(
            f'<triangle v1="{t[0]}" v2="{t[1]}" v3="{t[2]}"/>' for t in tris
        )
        objects.append(
            f'<object id="{object_id}" type="model" name="{_xml_escape(name)}">'
            f"<mesh><vertices>{v_lines}</vertices><triangles>{t_lines}</triangles></mesh></object>"
        )
        items.append(f'<item objectid="{object_id}"/>')
        object_id += 1
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<model unit="{unit_3mf(unit)}" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f"<resources>{''.join(objects)}</resources>"
        f"<build>{''.join(items)}</build></model>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    buffer = _io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model)
    return buffer.getvalue()


def _xml_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


# --------------------------------------------------------------------------- #
# STEP (AP214, faceted planar B-Rep)
# --------------------------------------------------------------------------- #


def export_step(parts: dict[str, Mesh], unit: str = "m", name: str = "pysculta") -> str:
    scale = meters_per_unit(unit)
    ids = {"n": 0}
    lines: list[str] = []

    def new_id() -> int:
        ids["n"] += 1
        return ids["n"]

    def emit(entity: str) -> int:
        eid = new_id()
        lines.append(f"#{eid}={entity};")
        return eid

    unit_entity = {
        "m": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.))",
        "mm": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))",
        "cm": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.CENTI.,.METRE.))",
        "um": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MICRO.,.METRE.))",
        "in": "(CONVERSION_BASED_UNIT('INCH',#__INCH__) LENGTH_UNIT() NAMED_UNIT(#__INCH_MEASURE__))",
        "ft": "(CONVERSION_BASED_UNIT('FOOT',#__FOOT__) LENGTH_UNIT() NAMED_UNIT(#__FOOT_MEASURE__))",
    }[unit]

    header = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('Pysculta-Py faceted B-Rep export'),'2;1');",
        f"FILE_NAME('{name}.step','{_today()}',(''),(''),'pysculta-py','pysculta-py','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
    ]

    app_context = emit("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
    emit(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_context})")
    product_context = emit(f"PRODUCT_CONTEXT('',#{app_context},'mechanical')")
    product = emit(f"PRODUCT('{name}','{name}','',(#{product_context}))")
    formation = emit(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
    definition_context = emit(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_context},'design')")
    definition = emit(f"PRODUCT_DEFINITION('design','',#{formation},#{definition_context})")
    definition_shape = emit(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")

    if unit in ("in", "ft"):
        length_unit = emit("(CONVERSION_BASED_UNIT('INCH',#0) LENGTH_UNIT() NAMED_UNIT(#0))")
    else:
        length_unit = emit(unit_entity)
    angle_unit = emit("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    solid_unit = emit("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
    uncertainty = emit(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{length_unit},"
        "'distance_accuracy_value','confusion accuracy')")
    context = emit(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3) "
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncertainty})) "
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length_unit},#{angle_unit},#{solid_unit})) "
        "REPRESENTATION_CONTEXT('',''))")

    solids: list[int] = []
    for part_name, mesh in parts.items():
        if mesh.is_empty():
            continue
        verts, tris, _ = mesh.tri_mesh()
        if len(tris) == 0:
            continue
        point_ids: list[int] = []
        for v in verts:
            point_ids.append(emit(
                f"CARTESIAN_POINT('',({_fmt(v[0] * scale)},{_fmt(v[1] * scale)},{_fmt(v[2] * scale)}))"))
        edge_ids: dict[tuple[int, int], int] = {}
        faces: list[int] = []
        for tri in tris:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            loop_edges = []
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                if key not in edge_ids:
                    edge_ids[key] = _step_edge(emit, point_ids, verts, u, v, scale)
                loop_edges.append((edge_ids[key], u == key[0]))
            oriented = []
            for eid, forward in loop_edges:
                oriented.append(emit(f"ORIENTED_EDGE('',*,*,#{eid},{'.T.' if forward else '.F.'})"))
            loop = emit(f"EDGE_LOOP('',({','.join('#' + str(i) for i in oriented)}))")
            bound = emit(f"FACE_OUTER_BOUND('',#{loop},.T.)")
            normal = np.cross(verts[b] - verts[a], verts[c] - verts[a])
            length = float(np.linalg.norm(normal))
            if length < 1e-12:
                continue
            normal = normal / length
            ref = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(normal, ref))) > 0.9:
                ref = np.array([1.0, 0.0, 0.0])
            xdir = np.cross(ref, normal)
            xdir = xdir / float(np.linalg.norm(xdir))
            origin = verts[a]
            axis = emit(f"DIRECTION('',({_fmt(normal[0])},{_fmt(normal[1])},{_fmt(normal[2])}))")
            xdir_id = emit(f"DIRECTION('',({_fmt(xdir[0])},{_fmt(xdir[1])},{_fmt(xdir[2])}))")
            origin_id = emit(
                f"CARTESIAN_POINT('',({_fmt(origin[0] * scale)},{_fmt(origin[1] * scale)},{_fmt(origin[2] * scale)}))")
            placement = emit(f"AXIS2_PLACEMENT_3D('',#{origin_id},#{axis},#{xdir_id})")
            plane = emit(f"PLANE('',#{placement})")
            faces.append(emit(f"ADVANCED_FACE('',(#{bound}),#{plane},.T.)"))
        shell = emit(f"CLOSED_SHELL('',({','.join('#' + str(f) for f in faces)}))")
        solid = emit(f"MANIFOLD_SOLID_BREP('{_step_escape(part_name)}',#{shell})")
        solids.append(solid)

    representation = emit(
        f"SHAPE_REPRESENTATION('{_step_escape(name)}',"
        f"({','.join('#' + str(s) for s in solids)}),#{context})")
    emit(f"SHAPE_DEFINITION_REPRESENTATION(#{definition_shape},#{representation})")

    footer = ["ENDSEC;", "END-ISO-10303-21;"]
    return "\n".join(header + lines + footer) + "\n"


def _step_edge(emit, point_ids, verts, u: int, v: int, scale: float) -> int:
    p1 = verts[u]
    p2 = verts[v]
    direction = p2 - p1
    length = float(np.linalg.norm(direction))
    if length < 1e-12:
        direction = np.array([1.0, 0.0, 0.0])
        length = 1.0
    direction = direction / length
    d = emit(f"DIRECTION('',({_fmt(direction[0])},{_fmt(direction[1])},{_fmt(direction[2])}))")
    vec = emit(f"VECTOR('',#{d},{_fmt(length * scale)})")
    line = emit(f"LINE('',#{point_ids[u]},#{vec})")
    v1 = emit(f"VERTEX_POINT('',#{point_ids[u]})")
    v2 = emit(f"VERTEX_POINT('',#{point_ids[v]})")
    return emit(f"EDGE_CURVE('',#{v1},#{v2},#{line},.T.)")


def _fmt(value: float) -> str:
    text = f"{float(value):.9g}"
    if "e" in text or "E" in text:
        mantissa, _, exp = text.partition("e")
        text = f"{mantissa}E{exp}"
    if "." not in text and "E" not in text:
        text += "."
    return text


def _step_escape(text: str) -> str:
    return text.replace("'", "''")


def _today() -> str:
    import datetime
    return datetime.date.today().isoformat()


# --------------------------------------------------------------------------- #
# importers
# --------------------------------------------------------------------------- #


def load_mesh(path: str) -> Mesh:
    p = Path(path)
    if not p.exists():
        raise ExportError(f"load: file not found: {path}")
    suffix = p.suffix.lower()
    if suffix == ".obj":
        return _load_obj(p.read_text(encoding="utf-8", errors="ignore"))
    if suffix == ".stl":
        return _load_stl(p.read_bytes())
    if suffix == ".glb":
        return _load_glb(p.read_bytes())
    raise ExportError(f"load: unsupported format '{suffix}' (use .glb, .obj or .stl)")


def _load_obj(text: str) -> Mesh:
    verts: list[list[float]] = []
    faces: list[tuple[int, ...]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("f "):
            parts = line.split()[1:]
            idx = []
            for token in parts:
                value = token.split("/")[0]
                if not value:
                    continue
                i = int(value)
                idx.append(i - 1 if i > 0 else len(verts) + i)
            if len(idx) >= 3:
                faces.append(tuple(idx))
    if not faces:
        raise ExportError("load: OBJ contains no faces")
    return Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)]).cleaned()


def _load_stl(data: bytes) -> Mesh:
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + count * 50 == len(data):
            verts: list[tuple[float, float, float]] = []
            faces: list[tuple[int, ...]] = []
            index: dict[tuple[float, float, float], int] = {}
            offset = 84
            for _ in range(count):
                values = struct.unpack_from("<12f", data, offset)
                offset += 50
                tri = []
                for k in range(3):
                    key = (values[3 + k * 3], values[4 + k * 3], values[5 + k * 3])
                    vi = index.get(key)
                    if vi is None:
                        vi = len(verts)
                        index[key] = vi
                        verts.append(key)
                    tri.append(vi)
                if len(set(tri)) == 3:
                    faces.append(tuple(tri))
            if faces:
                return Mesh(np.array(verts), faces, [0] * len(faces),
                            [dict(DEFAULT_MATERIAL)]).cleaned()
    text = data.decode("utf-8", errors="ignore")
    verts = []
    faces = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(verts) % 3 == 0:
                faces.append((len(verts) - 3, len(verts) - 2, len(verts) - 1))
    if not faces:
        raise ExportError("load: STL contains no triangles")
    return Mesh(np.array(verts), faces, [0] * len(faces), [dict(DEFAULT_MATERIAL)]).cleaned()


def _load_glb(data: bytes) -> Mesh:
    if data[:4] != b"glTF":
        raise ExportError("load: not a GLB file")
    offset = 12
    gltf = None
    binary = b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + length
    if gltf is None:
        raise ExportError("load: GLB has no JSON chunk")
    verts_all: list[np.ndarray] = []
    faces_all: list[tuple[int, ...]] = []
    base = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(gltf, binary, attrs["POSITION"])
            pos = np.array(pos, dtype=float).reshape(-1, 3)
            # Y-up -> Z-up
            pos = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], axis=1)
            if "indices" in prim:
                idx = _read_accessor(gltf, binary, prim["indices"])
                idx = [int(i) for i in idx]
            else:
                idx = list(range(len(pos)))
            for k in range(0, len(idx) - 2, 3):
                faces_all.append((base + idx[k], base + idx[k + 1], base + idx[k + 2]))
            verts_all.append(pos)
            base += len(pos)
    if not verts_all:
        raise ExportError("load: GLB contains no triangle geometry")
    verts = np.vstack(verts_all)
    return Mesh(verts, faces_all, [0] * len(faces_all), [dict(DEFAULT_MATERIAL)]).cleaned()


def _read_accessor(gltf: dict, binary: bytes, index: int):
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"]
    ctype = accessor["componentType"]
    type_name = accessor["type"]
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[type_name]
    fmt = {5126: ("f", 4), 5125: ("I", 4), 5123: ("H", 2), 5121: ("B", 1)}[ctype]
    stride = view.get("byteStride") or (fmt[1] * components)
    out = []
    for i in range(count):
        offset = start + i * stride
        values = struct.unpack_from("<" + fmt[0] * components, binary, offset)
        out.append(values[0] if components == 1 else values)
    return out


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #


def export_bytes(path: str, parts: dict[str, Mesh], unit: str = "m",
                 smooth_angle: float = 35.0) -> bytes:
    suffix = Path(path).suffix.lower()
    if suffix in (".glb", ".gltf"):
        return export_glb(parts, unit, smooth_angle)
    if suffix == ".obj":
        return export_obj(parts, unit).encode("utf-8")
    if suffix == ".stl":
        return export_stl(parts, unit)
    if suffix == ".3mf":
        return export_3mf(parts, unit)
    if suffix in (".step", ".stp"):
        return export_step(parts, unit).encode("utf-8")
    raise ExportError(f"unsupported export format '{suffix}'")


def write_file(path: str, data: bytes) -> str:
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)
