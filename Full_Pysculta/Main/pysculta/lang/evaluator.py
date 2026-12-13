"""Evaluator for Pysculta-Pipe: maps AST nodes onto the kernel."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .. import anim, edit, ops, primitives, rig, uv
from ..selectors import select_edges, select_faces
from ..csg import difference, intersection, union
from ..lint import features_text, lint_scene
from ..mesh import DEFAULT_MATERIAL, Mesh, make_material
from ..scene import InvariantError, PyscultaError, Scene
from ..util import (
    as_vec3,
    clamp,
    fmt_num,
    normalize_unit,
    rand,
    round_half_away,
)
from .parser import (
    Assign,
    BinOp,
    Call,
    Def,
    ExprStmt,
    ListComp,
    ListLit,
    Name,
    Num,
    ParseError,
    Pipe,
    Str,
    TupleLit,
    Unary,
    parse,
)

KEYWORDS = {
    "vertical", "horizontal", "top_rim", "bottom_rim", "outer_rim", "sharp", "boundary",
    "top", "bottom", "front", "back", "left", "right", "sides", "all",
    "x", "y", "z", "min", "center", "centre", "max", "origin", "base",
}


class Macro:
    __slots__ = ("name", "params", "body")

    def __init__(self, name: str, params: list, body):
        self.name = name
        self.params = params
        self.body = body


def _is_point_list(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3 for v in value)
    )


class Evaluator:
    def __init__(self, scene: Scene):
        self.scene = scene
        self.macros: dict[str, Macro] = {}
        self.locals: dict[str, Any] = {}
        self.changed: list[str] = []
        self.warnings: list[str] = []
        self.query_lines: list[str] = []

    # -- scope ------------------------------------------------------------- #
    def lookup(self, name: str):
        if name in self.locals:
            return self.locals[name], True
        if name in self.scene.scalars:
            return self.scene.scalars[name], True
        if name in self.scene.parts:
            return self.scene.parts[name], True
        if name in self.macros:
            return self.macros[name], True
        return None, False

    # -- program ----------------------------------------------------------- #
    def run(self, source: str) -> None:
        stmts = parse(source)
        for stmt in stmts:
            self.exec_statement(stmt)

    def exec_statement(self, stmt) -> None:
        if isinstance(stmt, Def):
            self.macros[stmt.name] = Macro(stmt.name, stmt.params, stmt.body)
            return
        if isinstance(stmt, Assign):
            value = self.eval(stmt.expr)
            self.bind(stmt.name, value)
            return
        if isinstance(stmt, ExprStmt):
            value = self.eval(stmt.expr)
            if isinstance(value, str) and value.startswith("\x00"):
                self.query_lines.append(value[1:])
            elif isinstance(value, Mesh):
                # a bare mesh becomes `result` when no named parts exist
                if not self.scene.parts:
                    self.bind("result", value)
            return
        raise PyscultaError(f"unsupported statement {type(stmt).__name__}")

    def bind(self, name: str, value) -> None:
        if isinstance(value, Mesh):
            if name.startswith("_"):
                self.locals[name] = value
            else:
                self.scene.set_part(name, value)
                self.scene.scalars.pop(name, None)
                self.locals.pop(name, None)
                if name not in self.changed:
                    self.changed.append(name)
            return
        if isinstance(value, (list, tuple)) and any(isinstance(v, Mesh) for v in value):
            merged = self.as_mesh(value)
            if name.startswith("_"):
                self.locals[name] = merged
            else:
                self.scene.set_part(name, merged)
                if name not in self.changed:
                    self.changed.append(name)
            return
        if name.startswith("_"):
            self.locals[name] = value
        else:
            self.scene.scalars[name] = value
            self.scene.parts.pop(name, None)

    # -- expressions ------------------------------------------------------- #
    def eval(self, node):
        if isinstance(node, Num):
            return node.value
        if isinstance(node, Str):
            return node.value
        if isinstance(node, Name):
            value, found = self.lookup(node.id)
            if found:
                return value
            if node.id == "pi":
                return math.pi
            if node.id in ("true", "True"):
                return True
            if node.id in ("false", "False"):
                return False
            return node.id  # bare keyword (axis=x, bevel(vertical, ...))
        if isinstance(node, Unary):
            value = self.eval(node.operand)
            if not isinstance(value, (int, float)):
                raise PyscultaError(f"unary {node.op} needs a number, got {type(value).__name__}")
            return -float(value) if node.op == "-" else float(value)
        if isinstance(node, BinOp):
            return self.eval_binop(node)
        if isinstance(node, TupleLit):
            return tuple(self.eval(item) for item in node.items)
        if isinstance(node, ListLit):
            return [self.eval(item) for item in node.items]
        if isinstance(node, ListComp):
            return self.eval_comprehension(node)
        if isinstance(node, Call):
            return self.eval_call(node.func, node.args, node.kwargs)
        if isinstance(node, Pipe):
            value = self.eval(node.base)
            for call in node.calls:
                value = self.eval_call(call.func, call.args, call.kwargs, piped=value)
            return value
        raise PyscultaError(f"unsupported expression {type(node).__name__}")

    def eval_binop(self, node: BinOp):
        left = self.eval(node.left)
        right = self.eval(node.right)
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            # numbers are always floats internally, so `[x] * 8` arrives as
            # `[x] * 8.0`; accept it when the value is a whole number
            if node.op == "*" and isinstance(left, (int, float)) and isinstance(right, (list, tuple)):
                times = int(left)
                if float(left) != times:
                    raise PyscultaError("list repetition needs a whole number")
                return list(right) * max(0, times)
            if node.op == "*" and isinstance(right, (int, float)) and isinstance(left, (list, tuple)):
                times = int(right)
                if float(right) != times:
                    raise PyscultaError("list repetition needs a whole number")
                return list(left) * max(0, times)
            raise PyscultaError(f"cannot apply '{node.op}' to lists")
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise PyscultaError(f"cannot apply '{node.op}' to {type(left).__name__} and {type(right).__name__}")
        a, b = float(left), float(right)
        if node.op == "+":
            return a + b
        if node.op == "-":
            return a - b
        if node.op == "*":
            return a * b
        if node.op == "/":
            if b == 0:
                raise PyscultaError("division by zero")
            return a / b
        if node.op == "%":
            if b == 0:
                raise PyscultaError("modulo by zero")
            return a - b * math.floor(a / b)
        raise PyscultaError(f"unknown operator '{node.op}'")

    def eval_comprehension(self, node: ListComp):
        args = [self.eval(a) for a in node.args]
        if not all(isinstance(a, (int, float)) for a in args):
            raise PyscultaError("range() arguments must be numbers")
        values = [int(round(a)) for a in args]
        if len(values) == 1:
            rng = range(values[0])
        elif len(values) == 2:
            rng = range(values[0], values[1])
        else:
            if values[2] == 0:
                raise PyscultaError("range() step cannot be zero")
            rng = range(values[0], values[1], values[2])
        out = []
        previous = self.locals.get(node.var, _MISSING)
        for i in rng:
            self.locals[node.var] = float(i)
            out.append(self.eval(node.expr))
        if previous is _MISSING:
            self.locals.pop(node.var, None)
        else:
            self.locals[node.var] = previous
        return out

    # -- calls ------------------------------------------------------------- #
    def eval_call(self, name: str, arg_nodes: list, kw_nodes: dict, piped=None):
        args = [self.eval(a) for a in arg_nodes]
        kwargs = {k: self.eval(v) for k, v in kw_nodes.items()}
        if piped is not None:
            args = [piped] + args
        macro = self.macros.get(name)
        if macro is not None:
            return self.call_macro(macro, args, kwargs)
        handler = _FUNCS.get(name)
        if handler is not None:
            return handler(self, *args, **kwargs)
        raise PyscultaError(f"unknown function '{name}'")

    def call_macro(self, macro: Macro, args: list, kwargs: dict):
        if len(args) > len(macro.params):
            raise PyscultaError(f"{macro.name}: too many arguments")
        saved: dict[str, Any] = {}
        assigned = set()
        for i, (pname, default) in enumerate(macro.params):
            if i < len(args):
                value = args[i]
            elif pname in kwargs:
                value = kwargs[pname]
            elif default is not None:
                value = self.eval(default)
            else:
                raise PyscultaError(f"{macro.name}: missing argument '{pname}'")
            saved[pname] = self.locals.get(pname, _MISSING)
            self.locals[pname] = value
            assigned.add(pname)
        try:
            return self.eval(macro.body)
        finally:
            for pname in assigned:
                previous = saved[pname]
                if previous is _MISSING:
                    self.locals.pop(pname, None)
                else:
                    self.locals[pname] = previous

    # -- value helpers ----------------------------------------------------- #
    def as_mesh(self, value, what: str = "value") -> Mesh:
        if isinstance(value, Mesh):
            return value
        if isinstance(value, str):
            if value in self.scene.parts:
                return self.scene.parts[value]
            raise PyscultaError(f"{what}: unknown part '{value}'")
        if isinstance(value, (list, tuple)):
            meshes = [self.as_mesh(v, what) for v in value]
            if not meshes:
                raise PyscultaError(f"{what}: empty mesh list")
            result = meshes[0]
            for other in meshes[1:]:
                result = result.merged(other)
            return result
        raise PyscultaError(f"{what}: expected a mesh or part name, got {type(value).__name__}")

    def tool_at(self, value, at) -> Mesh:
        """Build a (possibly batched) cutter/union tool mesh."""
        mesh = self.as_mesh(value, "tool")
        if at is None:
            return mesh
        if _is_point_list(at):
            merged = None
            for point in at:
                copy = mesh.translated(as_vec3(point, "at"))
                merged = copy if merged is None else merged.merged(copy)
            return merged if merged is not None else mesh
        return mesh.translated(as_vec3(at, "at"))

    def set_material(self, mesh: Mesh, material: dict, faces=None) -> Mesh:
        out = mesh.copy()
        if faces is None:
            out.materials = [dict(material)]
            out.mats = [0] * len(out.faces)
            return out
        from ..selectors import select_faces
        indices = select_faces(out, faces)
        out.materials = [dict(m) for m in out.materials]
        out.materials.append(dict(material))
        index = len(out.materials) - 1
        for i in indices:
            out.mats[i] = index
        return out

    def query(self, text: str) -> str:
        return "\x00" + text


_MISSING = object()


# --------------------------------------------------------------------------- #
# Builtin function table
# --------------------------------------------------------------------------- #


def _num(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PyscultaError(f"{what}: expected a number, got {type(value).__name__}")
    return float(value)


def _kwargs(kwargs: dict, allowed: set) -> dict:
    unknown = set(kwargs) - allowed
    if unknown:
        raise PyscultaError(f"unknown argument(s): {', '.join(sorted(unknown))}")
    return kwargs


# --- primitives ------------------------------------------------------------ #

def _f_box(ev, sx, sy, sz, **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.box(_num(sx, "box sx"), _num(sy, "box sy"), _num(sz, "box sz"), **kw)


def _f_cyl(ev, r, h, segs=32, axis="z", **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.cyl(_num(r, "cyl r"), _num(h, "cyl h"), int(round(_num(segs, "segs"))), axis, **kw)


def _f_cone(ev, r0, r1, h, segs=32, axis="z", **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.cone(_num(r0, "cone r0"), _num(r1, "cone r1"), _num(h, "cone h"),
                           int(round(_num(segs, "segs"))), axis, **kw)


def _f_sphere(ev, r, segs=32, rings=None, **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.sphere(_num(r, "sphere r"), int(round(_num(segs, "segs"))), rings, **kw)


def _f_torus(ev, R, r, segs=32, rings=None, **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.torus(_num(R, "torus R"), _num(r, "torus r"),
                            int(round(_num(segs, "segs"))), rings, **kw)


def _f_pipe(ev, ro, ri, h, segs=32, axis="z", **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.pipe(_num(ro, "pipe ro"), _num(ri, "pipe ri"), _num(h, "pipe h"),
                           int(round(_num(segs, "segs"))), axis, **kw)


def _f_gear(ev, teeth, module=1.0, h=1.0, **kw):
    _kwargs(kw, {"pressure_angle", "bore", "segs", "at", "z0", "rot"})
    return primitives.gear(int(round(_num(teeth, "gear teeth"))), _num(module, "module"),
                           _num(h, "gear h"), **kw)


def _f_extrude2d(ev, points, z0, z1, **kw):
    _kwargs(kw, {"holes", "at", "rot"})
    return primitives.extrude2d(points, _num(z0, "extrude2d z0"), _num(z1, "extrude2d z1"), **kw)


def _f_revolve(ev, profile, segs=32, **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.revolve(profile, int(round(_num(segs, "segs"))), **kw)


def _f_loft(ev, sections, segs=24, exact=False, **kw):
    _kwargs(kw, {"at", "z0", "rot"})
    return primitives.loft(sections, int(round(_num(segs, "segs"))), bool(exact), **kw)


def _f_thread(ev, r0, r1, pitch, turns, **kw):
    _kwargs(kw, {"segs", "steps_per_turn", "at", "z0", "rot"})
    return primitives.thread(_num(r0, "thread r0"), _num(r1, "thread r1"),
                             _num(pitch, "thread pitch"), _num(turns, "thread turns"), **kw)


def _f_arc_tube(ev, **kw):
    _kwargs(kw, {"center", "rx", "rz", "start", "end", "r", "segs", "steps", "at", "z0", "rot"})
    return primitives.arc_tube(**kw)


def _f_tube(ev, points, r=0.08, **kw):
    _kwargs(kw, {"segs", "at", "z0", "rot"})
    return primitives.tube(points, _num(r, "tube r"), **kw)


def _f_text3d(ev, text, height=0.5, depth=0.1, **kw):
    _kwargs(kw, {"size", "at", "z0", "rot"})
    return primitives.text3d(text, _num(height, "height"), _num(depth, "depth"), **kw)


def _f_load(ev, path, **kw):
    from ..io.formats import load_mesh
    _kwargs(kw, {"yup", "at", "z0", "rot"})
    mesh = load_mesh(str(path))
    return primitives.place(mesh, kw.get("at"), kw.get("z0"), kw.get("rot"))


# --- booleans -------------------------------------------------------------- #

def _f_add(ev, base, other, **kw):
    _kwargs(kw, {"at"})
    tool = ev.tool_at(other, kw.get("at"))
    target = ev.as_mesh(base, "add")
    if _is_point_list(kw.get("at")):
        result = target
        for point in kw["at"]:
            result = union(result, ev.as_mesh(other, "add").translated(as_vec3(point, "at")))
    else:
        result = union(target, tool)
    if result.tags.get("union_merged"):
        ev.warnings.append(
            "add: dense mesh, union used a fast merge (overlapping volume counted twice)")
    return result


def _f_cut(ev, base, other, **kw):
    _kwargs(kw, {"at"})
    target = ev.as_mesh(base, "cut")
    tool = ev.tool_at(other, kw.get("at"))
    if tool.materials and len(tool.materials) == 1 and tool.materials[0]["name"] == "default" and target.materials:
        # cut walls inherit the part's material instead of the default grey
        tool = tool.copy()
        tool.materials = [dict(target.materials[0])]
        tool.mats = [0] * len(tool.faces)
    return difference(target, tool)


def _f_intersect(ev, base, other, **kw):
    _kwargs(kw, {"at"})
    return intersection(ev.as_mesh(base, "intersect"), ev.tool_at(other, kw.get("at")))


def _f_union(ev, items, **kw):
    _kwargs(kw, {"at"})
    meshes = items if isinstance(items, (list, tuple)) else [items]
    result = None
    for item in meshes:
        mesh = ev.as_mesh(item, "union")
        result = mesh if result is None else union(result, mesh)
    if result is None:
        raise PyscultaError("union: no meshes given")
    return result


# --- operators ------------------------------------------------------------- #

def _f_bevel(ev, base, edges, w, segs=1, **kw):
    _kwargs(kw, set())
    return ops.bevel(ev.as_mesh(base, "bevel"), edges, _num(w, "bevel width"),
                     int(round(_num(segs, "bevel segs"))))


def _f_shell(ev, base, t, open_top=True, **kw):
    _kwargs(kw, set())
    return ops.shell(ev.as_mesh(base, "shell"), _num(t, "shell thickness"), bool(open_top))


def _f_solidify(ev, base, t, offset=-1.0, **kw):
    _kwargs(kw, {"open_top"})
    return ops.solidify(ev.as_mesh(base, "solidify"), _num(t, "solidify thickness"),
                        float(offset), bool(kw.get("open_top", False)))


def _f_extrude(ev, base, faces, d, **kw):
    _kwargs(kw, set())
    return ops.extrude(ev.as_mesh(base, "extrude"), faces, _num(d, "extrude distance"))


def _f_inset(ev, base, faces, amt, depth=0.0, **kw):
    _kwargs(kw, set())
    return ops.inset(ev.as_mesh(base, "inset"), faces, _num(amt, "inset amount"),
                     _num(depth, "inset depth"))


def _f_subsurf(ev, base, levels=1, **kw):
    _kwargs(kw, {"crease"})
    return ops.subsurf(ev.as_mesh(base, "subsurf"), int(round(_num(levels, "subsurf levels"))),
                       bool(kw.get("crease", False)))


def _f_move(ev, base, x, y, z, **kw):
    _kwargs(kw, set())
    return ops.move(ev.as_mesh(base, "move"), _num(x, "move x"), _num(y, "move y"), _num(z, "move z"))


def _f_rot(ev, base, rx, ry, rz, **kw):
    _kwargs(kw, set())
    return ops.rotate(ev.as_mesh(base, "rot"), _num(rx, "rot rx"), _num(ry, "rot ry"), _num(rz, "rot rz"))


def _f_scale(ev, base, sx, sy=None, sz=None, **kw):
    _kwargs(kw, set())
    return ops.scale(ev.as_mesh(base, "scale"),
                     _num(sx, "scale sx"),
                     None if sy is None else _num(sy, "scale sy"),
                     None if sz is None else _num(sz, "scale sz"))


def _f_align_z0(ev, base, z, **kw):
    _kwargs(kw, set())
    return ops.align_z0(ev.as_mesh(base, "align_z0"), _num(z, "align_z0 z"))


def _f_align(ev, base, axis, mode, value, **kw):
    _kwargs(kw, set())
    return ops.align(ev.as_mesh(base, "align"), axis, mode, _num(value, "align value"))


def _f_on(ev, base, other, **kw):
    _kwargs(kw, {"gap"})
    return ops.on(ev.as_mesh(base, "on"), ev.as_mesh(other, "on base"), _num(kw.get("gap", 0.0), "gap"))


def _f_mirror(ev, base, axis="x", **kw):
    _kwargs(kw, set())
    return ops.mirror(ev.as_mesh(base, "mirror"), axis)


def _f_pattern_linear(ev, base, n, step=(1.0, 0.0, 0.0), **kw):
    _kwargs(kw, set())
    return ops.pattern_linear(ev.as_mesh(base, "pattern"), int(round(_num(n, "pattern n"))), step)


def _f_pattern_radial(ev, base, n, r=0.0, **kw):
    _kwargs(kw, {"axis"})
    return ops.pattern_radial(ev.as_mesh(base, "pattern"), int(round(_num(n, "pattern n"))),
                              _num(r, "pattern r"), kw.get("axis", "z"))


def _f_decimate(ev, base, ratio=0.5, **kw):
    _kwargs(kw, {"faces"})
    return ops.decimate(ev.as_mesh(base, "decimate"), _num(ratio, "decimate ratio"), kw.get("faces"))


def _f_remesh(ev, base, voxel_size=0.0, **kw):
    _kwargs(kw, set())
    return ops.remesh(ev.as_mesh(base, "remesh"), _num(voxel_size, "voxel_size"))


def _f_bisect(ev, base, normal=(0, 0, 1), offset=0.0, clear_inner=False, **kw):
    _kwargs(kw, set())
    return ops.bisect(ev.as_mesh(base, "bisect"), normal, _num(offset, "bisect offset"),
                      bool(clear_inner))


def _f_deform(ev, base, kind, **kw):
    _kwargs(kw, {"axis", "angle", "factor", "subdivs", "corners", "path"})
    return ops.deform(ev.as_mesh(base, "deform"), str(kind), **kw)


# --------------------------------------------------------------------------- #
# edit-mode operators
# --------------------------------------------------------------------------- #


def _first_edge(mesh, spec):
    """Resolve an edge selector (or an index / index pair) to (a, b)."""
    if isinstance(spec, (list, tuple)):
        vals = [v for v in spec]
        if len(vals) == 2 and all(isinstance(v, (int, float)) for v in vals):
            return int(vals[0]), int(vals[1])
        raise PyscultaError("loop_cut: edge must be (a, b) or a selector")
    if isinstance(spec, (int, float)):
        edges = mesh.edges()
        idx = int(spec)
        if not 0 <= idx < len(edges):
            raise PyscultaError(f"loop_cut: edge index {idx} out of range (0..{len(edges) - 1})")
        return edges[idx]
    picked = select_edges(mesh, spec)
    if not picked:
        raise PyscultaError(f"loop_cut: no edge matched '{spec}'")
    return picked[0]["a"], picked[0]["b"]


def _f_loop_cut(ev, base, edge=None, **kw):
    _kwargs(kw, {"cuts", "factor"})
    mesh = ev.as_mesh(base, "loop_cut")
    target = None if edge is None else _first_edge(mesh, edge)
    return edit.loop_cut(mesh, target,
                         cuts=int(round(_num(kw.get("cuts", 1), "cuts"))),
                         factor=_num(kw.get("factor", 0.5), "factor"))


def _f_bridge(ev, base, other=None, **kw):
    """Stitch two parts (or two boundary loops) with a quad band."""
    _kwargs(kw, {"flip", "loop", "loop2"})
    mesh = ev.as_mesh(base, "bridge")
    flip = bool(kw.get("flip", False))
    if other is not None:
        mate = ev.as_mesh(other, "bridge")
        merged = edit.join([mesh, mate])
        loops_a = edit.boundary_loops(mesh)
        loops_b = [[int(v) + len(mesh.verts) for v in loop]
                   for loop in edit.boundary_loops(mate)]
        if not loops_a or not loops_b:
            raise PyscultaError("bridge: both parts need an open boundary loop")
        best = None
        for la in loops_a:
            for lb in loops_b:
                if len(la) != len(lb):
                    continue
                cost = min(float(np.linalg.norm(mesh.verts[la[0]] - mate.verts[lb[0]])),
                           float(np.linalg.norm(mesh.verts[la[0]] - mate.verts[lb[-1]])))
                if best is None or cost < best[0]:
                    best = (cost, la, lb)
        if best is None:
            raise PyscultaError("bridge: no two boundary loops share the same vertex count")
        return edit.bridge(merged, best[1], best[2], flip=flip)
    loops = edit.boundary_loops(mesh)
    if len(loops) < 2:
        raise PyscultaError("bridge: need at least two boundary loops on one part")
    i = int(round(_num(kw.get("loop", 0), "loop")))
    j = int(round(_num(kw.get("loop2", 1), "loop2")))
    if not (0 <= i < len(loops) and 0 <= j < len(loops)):
        raise PyscultaError(f"bridge: loop index out of range (0..{len(loops) - 1})")
    return edit.bridge(mesh, loops[i], loops[j], flip=flip)


def _f_close_holes(ev, base, **kw):
    """Cap every open boundary loop with a flat n-gon."""
    _kwargs(kw, {"max_sides"})
    mesh = ev.as_mesh(base, "close_holes")
    return edit.close_holes(mesh, int(round(_num(kw.get("max_sides", 512), "max_sides"))))


def _f_slide(ev, base, **kw):
    _kwargs(kw, {"verts", "factor", "axis", "faces"})
    mesh = ev.as_mesh(base, "slide")
    targets = None
    if kw.get("faces") is not None:
        idx = select_faces(mesh, kw.get("faces"))
        targets = sorted({int(v) for fi in idx for v in mesh.faces[fi]})
    elif kw.get("verts") is not None:
        targets = [int(v) for v in kw.get("verts")]
    return edit.slide(mesh, targets, _num(kw.get("factor", 0.5), "factor"),
                      kw.get("axis"))


def _f_proportional(ev, base, center, delta, radius, **kw):
    _kwargs(kw, {"falloff"})
    return edit.proportional(ev.as_mesh(base, "proportional"),
                             as_vec3(center, "proportional center"),
                             as_vec3(delta, "proportional delta"),
                             _num(radius, "proportional radius"),
                             str(kw.get("falloff", "smooth")))


def _f_delete_faces(ev, base, faces, **kw):
    _kwargs(kw, {"keep_verts"})
    return edit.delete_faces(ev.as_mesh(base, "delete_faces"), faces,
                             bool(kw.get("keep_verts", False)))


def _f_join(ev, base, other, **kw):
    _kwargs(kw, set())
    return edit.join([ev.as_mesh(base, "join"), ev.as_mesh(other, "join")])


def _f_explode(ev, base, name=None, **kw):
    """Split into connected components stored as separate scene parts."""
    _kwargs(kw, {"by", "prefix"})
    mesh = ev.as_mesh(base, "explode")
    parts = edit.split_parts(mesh, str(kw.get("by", "loose")))
    prefix = str(name or kw.get("prefix") or "part")
    names = []
    for i, piece in enumerate(parts, start=1):
        key = f"{prefix}_{i}"
        ev.scene.set_part(key, piece)
        if key not in ev.changed:
            ev.changed.append(key)
        names.append(key)
    return ev.query(f"explode -> {len(names)} part(s): {', '.join(names)}")


def _f_edge_split(ev, base, angle=30.0, **kw):
    _kwargs(kw, set())
    return edit.edge_split(ev.as_mesh(base, "edge_split"), _num(angle, "angle"))


def _f_triangulate(ev, base, method="fan", **kw):
    _kwargs(kw, set())
    return edit.triangulate(ev.as_mesh(base, "triangulate"), str(method))


def _f_screw(ev, base=None, **kw):
    """screw(profile, ...) or profile_list | screw(...)."""
    _kwargs(kw, {"profile", "axis", "turns", "height", "segs", "cap"})
    profile = kw.get("profile")
    if profile is None:
        profile = base
    if profile is None:
        raise PyscultaError("screw: needs a 2D profile")
    return edit.screw(profile, axis=str(kw.get("axis", "z")),
                      turns=_num(kw.get("turns", 1.0), "turns"),
                      height=_num(kw.get("height", 0.0), "height"),
                      segs=int(round(_num(kw.get("segs", 32), "segs"))),
                      cap=bool(kw.get("cap", True)))


def _f_smooth(ev, base, angle=35.0, **kw):
    _kwargs(kw, set())
    return ops.smooth(ev.as_mesh(base, "smooth"), _num(angle, "smooth angle"))


def _f_flat(ev, base, **kw):
    _kwargs(kw, set())
    return ops.flat(ev.as_mesh(base, "flat"))


def _f_pivot(ev, base, value, **kw):
    _kwargs(kw, set())
    return ops.pivot(ev.as_mesh(base, "pivot"), value)


def _f_group(ev, items, **kw):
    _kwargs(kw, {"name"})
    return ev.as_mesh(items, "group")


def _f_noop(ev, base, *args, **kw):
    return ev.as_mesh(base, "operation")


# --------------------------------------------------------------------------- #
# uv + vertex colors + skin weights
# --------------------------------------------------------------------------- #


def _f_unwrap(ev, base, method="lscm", **kw):
    _kwargs(kw, {"name", "angle", "scale", "faces", "pack"})
    mesh = ev.as_mesh(base, "unwrap")
    name = str(kw.get("name", "UVMap"))
    out = uv.unwrap(mesh, method=str(method), faces=kw.get("faces"), name=name,
                    angle=_num(kw.get("angle", 66.0), "unwrap angle"),
                    scale=_num(kw.get("scale", 1.0), "unwrap scale"))
    if bool(kw.get("pack", True)):
        out = uv.pack_islands(out, name=name)
    return out


def _f_uv_project(ev, base, axis="z", **kw):
    _kwargs(kw, {"name", "mode", "scale", "seam"})
    mesh = ev.as_mesh(base, "uv_project")
    return uv.unwrap(mesh, method=str(kw.get("mode", "planar")), name=str(kw.get("name", "UVMap")),
                     scale=_num(kw.get("scale", 1.0), "uv scale"))


def _f_pack_uv(ev, base, **kw):
    _kwargs(kw, {"name", "margin", "size"})
    mesh = ev.as_mesh(base, "pack_uv")
    return uv.pack_islands(mesh, name=str(kw.get("name", "UVMap")),
                           margin=_num(kw.get("margin", 0.01), "margin"),
                           size=_num(kw.get("size", 1.0), "size"))


def _f_vcolor(ev, base, color=(1.0, 1.0, 1.0, 1.0), **kw):
    _kwargs(kw, {"name", "faces"})
    mesh = ev.as_mesh(base, "vcolor")
    name = str(kw.get("name", "Col"))
    return ops.set_vcolor(mesh, color, name=name, faces=kw.get("faces"))


def _f_skin(ev, base, bone, weight=1.0, **kw):
    _kwargs(kw, {"name", "faces", "radius", "falloff"})
    mesh = ev.as_mesh(base, "skin")
    return ops.assign_weights(mesh, str(bone), _num(weight, "weight"),
                              name=str(kw.get("name", "skin")),
                              faces=kw.get("faces"),
                              radius=kw.get("radius"))


def _f_uv_info(ev, part, **kw):
    _kwargs(kw, {"name"})
    mesh = ev.as_mesh(part, "uv_info")
    return ev.query(uv.uv_report(_part_name(ev, part), mesh, str(kw.get("name", "UVMap"))))


# --------------------------------------------------------------------------- #
# rigs
# --------------------------------------------------------------------------- #


def _rig_of(ev, value):
    """Resolve a name to a Rig stored on the scene."""
    if isinstance(value, rig.Rig):
        return value
    if isinstance(value, str):
        got = ev.scene.rigs.get(value)
        if got is None:
            raise PyscultaError(f"unknown rig '{value}'")
        return got
    raise PyscultaError("expected a rig")


def _f_rig(ev, name="rig", **kw):
    """Define a rig from a bone list: rig("arm", bones=[(name, head, tail, parent)])."""
    _kwargs(kw, {"bones", "points", "prefix", "parent"})
    r = rig.Rig()
    bones = kw.get("bones")
    points = kw.get("points")
    if points is not None:
        r.chain([as_vec3(p, "rig point") for p in points],
                prefix=str(kw.get("prefix", "bone")))
    for spec in (bones or []):
        if not isinstance(spec, (list, tuple)) or len(spec) < 3:
            raise PyscultaError("rig: each bone is (name, head, tail[, parent])")
        bname = str(spec[0])
        head = as_vec3(spec[1], "bone head")
        tail = as_vec3(spec[2], "bone tail")
        parent = str(spec[3]) if len(spec) > 3 and spec[3] not in (None, "") else None
        r.add(bname, head, tail, parent=parent)
    stored = str(name)
    ev.scene.rigs[stored] = r
    return stored


def _f_pose(ev, base, bone, **kw):
    _kwargs(kw, {"rotate", "angle", "axis", "translate", "scale"})
    r = _rig_of(ev, base)
    r.pose(str(bone),
           rotate=kw.get("rotate"), angle=_num(kw.get("angle", 0.0), "angle"),
           axis=kw.get("axis", (1.0, 0.0, 0.0)),
           translate=kw.get("translate"), scale=kw.get("scale"))
    return r


def _f_skin_mesh(ev, base, rig_name, **kw):
    """Deform a mesh by a rig: part | bind("arm", method="lbs")."""
    _kwargs(kw, {"name", "method", "weights", "falloff"})
    mesh = ev.as_mesh(base, "bind")
    r = _rig_of(ev, rig_name)
    layer = str(kw.get("name", "skin"))
    if kw.get("weights") is None and layer not in mesh.weights:
        mesh = rig.auto_weights(mesh, r, layer, falloff=_num(kw.get("falloff", 2.0), "falloff"))
    return rig.skin(mesh, r, layer, str(kw.get("method", "lbs")))


def _f_auto_weights(ev, base, rig_name, **kw):
    _kwargs(kw, {"name", "falloff"})
    mesh = ev.as_mesh(base, "auto_weights")
    r = _rig_of(ev, rig_name)
    return rig.auto_weights(mesh, r, str(kw.get("name", "skin")),
                            falloff=_num(kw.get("falloff", 2.0), "falloff"))


def _f_rig_info(ev, base, **kw):
    _kwargs(kw, set())
    return ev.query(rig.rig_report(_rig_of(ev, base)))


# --------------------------------------------------------------------------- #
# animation & shape keys
# --------------------------------------------------------------------------- #


def _action_of(ev, rig_name: str):
    action = ev.scene.actions.get(rig_name)
    if action is None:
        action = anim.Action("bezier")
        ev.scene.actions[rig_name] = action
    return action


def _f_key(ev, base, bone=None, **kw):
    """key("arm", "bone2", frame=0, rotate="x", angle=0)"""
    _kwargs(kw, {"frame", "rotate", "angle", "axis", "translate", "interp"})
    rig_name = base if isinstance(base, str) else getattr(base, "name", None)
    if rig_name is None:
        raise PyscultaError("key: first argument must be a rig name")
    _rig_of(ev, rig_name)
    if bone is None:
        raise PyscultaError("key: needs a bone name")
    frame = _num(kw.get("frame", ev.scene.frame), "frame")
    axis = kw.get("axis", (1.0, 0.0, 0.0))
    rotate = kw.get("rotate")
    if isinstance(rotate, str):
        table = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        key = rotate.strip().lower()
        if key not in table:
            raise PyscultaError(f"key: unknown axis '{rotate}'")
        axis = table[key]
    elif rotate is not None:
        axis = as_vec3(rotate, "key rotate")
    action = _action_of(ev, str(rig_name))
    if kw.get("interp"):
        action.interp = str(kw.get("interp"))
    action.key(str(bone), frame, axis, _num(kw.get("angle", 0.0), "angle"),
               as_vec3(kw.get("translate", (0.0, 0.0, 0.0)), "translate"),
               interp=kw.get("interp"))
    return ev.query(anim.anim_report(action))


def _f_at(ev, frame, **kw):
    """Evaluate every keyed rig at `frame`."""
    _kwargs(kw, set())
    f = _num(frame, "frame")
    ev.scene.frame = f
    posed = []
    for rig_name, action in ev.scene.actions.items():
        target = ev.scene.rigs.get(rig_name)
        if target is None:
            continue
        anim.apply_action(target, action, f)
        posed.append(rig_name)
    return ev.query(f"frame {f:g} | posed: {', '.join(posed) or '-'}")


def _f_frame(ev, **kw):
    _kwargs(kw, set())
    return ev.query(f"frame = {ev.scene.frame:g}")


def _f_anim_info(ev, base, **kw):
    _kwargs(kw, set())
    rig_name = base if isinstance(base, str) else getattr(base, "name", None)
    action = ev.scene.actions.get(str(rig_name))
    if action is None:
        return ev.query(f"action({rig_name}) = none")
    return ev.query(anim.anim_report(action))


def _f_shape_key(ev, base, name, target=None, **kw):
    """shape_key("smile", other_part) or shape_key("smile", delta=[...])."""
    _kwargs(kw, {"delta", "value"})
    mesh = ev.as_mesh(base, "shape_key")
    if target is not None:
        other = ev.as_mesh(target, "shape_key")
        if len(other.verts) != len(mesh.verts):
            raise PyscultaError(
                f"shape_key: target has {len(other.verts)} verts, base has {len(mesh.verts)}")
        out = anim.add_shape_key(mesh, str(name), other.verts, _num(kw.get("value", 0.0), "value"))
    else:
        delta = kw.get("delta")
        if delta is None:
            raise PyscultaError("shape_key: needs a target part or delta=")
        out = anim.add_shape_delta(mesh, str(name), delta)
    return out


def _f_morph(ev, base, name=None, t=1.0, **kw):
    _kwargs(kw, set())
    return anim.morph(ev.as_mesh(base, "morph"), name, _num(t, "t"))


def _f_shape_value(ev, base, name, value, **kw):
    _kwargs(kw, set())
    return anim.set_shape_value(ev.as_mesh(base, "shape_value"), str(name), _num(value, "value"))


def _f_shapes(ev, base, **kw):
    _kwargs(kw, set())
    return ev.query(anim.shape_report(ev.as_mesh(base, "shapes")))


def _f_mat(ev, base, name, **kw):
    _kwargs(kw, {"color", "metallic", "roughness", "alpha", "opacity", "emissive",
                 "emissive_strength", "transmission", "ior", "double_sided", "faces"})
    mesh = ev.as_mesh(base, "mat")
    color = kw.get("color")
    alpha = kw.get("alpha", kw.get("opacity"))
    rgba = None
    if color is not None:
        if isinstance(color, (list, tuple)):
            values = [float(c) for c in color]
            if len(values) == 3:
                rgba = (values[0], values[1], values[2], float(alpha) if alpha is not None else 1.0)
            elif len(values) == 4:
                rgba = (values[0], values[1], values[2], values[3])
            else:
                raise PyscultaError("mat: color needs 3 or 4 numbers")
    elif alpha is not None:
        rgba = (0.78, 0.78, 0.80, float(alpha))
    material = make_material(
        name=str(name),
        color=rgba,
        metallic=kw.get("metallic"),
        roughness=kw.get("roughness"),
        alpha=(rgba[3] if rgba else (float(alpha) if alpha is not None else None)),
        emissive=kw.get("emissive"),
        emissive_strength=kw.get("emissive_strength"),
        transmission=kw.get("transmission"),
        ior=kw.get("ior"),
        double_sided=kw.get("double_sided"),
    )
    return ev.set_material(mesh, material, kw.get("faces"))


def _f_color(ev, base, r, g, b, **kw):
    _kwargs(kw, {"a", "alpha"})
    alpha = kw.get("a", kw.get("alpha", 1.0))
    material = make_material(name="color", color=(float(r), float(g), float(b), float(alpha)),
                             alpha=float(alpha))
    return ev.set_material(ev.as_mesh(base, "color"), material)


# --- queries and state ----------------------------------------------------- #

def _f_section(ev, part, z, **kw):
    _kwargs(kw, set())
    mesh = ev.as_mesh(part, "section")
    loops, area = mesh.section(_num(z, "section z"))
    return ev.query(f"section({_part_name(ev, part)}, {fmt_num(float(z))}) = {loops} loop(s), area {fmt_num(area)}")


def _part_name(ev, value) -> str:
    if isinstance(value, str):
        return value
    for name, mesh in ev.scene.parts.items():
        if mesh is value:
            return name
    return "part"


def _f_clearance(ev, a, b, **kw):
    _kwargs(kw, set())
    ma = ev.as_mesh(a, "clearance")
    mb = ev.as_mesh(b, "clearance")
    dist = _mesh_distance(ma, mb)
    return ev.query(f"clearance({_part_name(ev, a)}, {_part_name(ev, b)}) = {fmt_num(dist)}")


def _mesh_distance(a: Mesh, b: Mesh) -> float:
    if a.is_empty() or b.is_empty():
        return float("inf")
    va, ta, _ = a.tri_mesh()
    vb, tb, _ = b.tri_mesh()
    if len(ta) == 0 or len(tb) == 0:
        return float("inf")
    best = float("inf")
    step = 256
    for start in range(0, len(ta), step):
        tris = ta[start:start + step]
        centers = va[tris].mean(axis=1)
        d = np.linalg.norm(centers[:, None, :] - vb[None, :, :], axis=2)
        best = min(best, float(d.min()))
    for start in range(0, len(tb), step):
        tris = tb[start:start + step]
        centers = vb[tris].mean(axis=1)
        d = np.linalg.norm(centers[:, None, :] - va[None, :, :], axis=2)
        best = min(best, float(d.min()))
    return best


def _f_features(ev, part, **kw):
    _kwargs(kw, set())
    mesh = ev.as_mesh(part, "features")
    return ev.query(features_text(_part_name(ev, part), mesh))


def _f_units(ev, unit, **kw):
    _kwargs(kw, set())
    ev.scene.unit = normalize_unit(str(unit))
    return ev.query(f"units = {ev.scene.unit}")


def _f_checkpoint(ev, tag="default", **kw):
    _kwargs(kw, set())
    return ev.query(ev.scene.checkpoint(str(tag)))


def _f_rollback(ev, tag="default", **kw):
    _kwargs(kw, set())
    return ev.query(ev.scene.rollback(str(tag)))


def _f_undo(ev, **kw):
    _kwargs(kw, set())
    return ev.query(ev.scene.undo())


def _f_del(ev, name, **kw):
    _kwargs(kw, set())
    key = str(name)
    if ev.scene.delete_part(key):
        if key in ev.changed:
            ev.changed.remove(key)
        return ev.query(f"deleted '{key}'")
    raise PyscultaError(f"del: no part named '{key}'")


def _f_inst(ev, part, **kw):
    _kwargs(kw, {"at", "scale", "name"})
    mesh = ev.as_mesh(part, "inst")
    scale = kw.get("scale")
    if scale is not None:
        if _is_point_list(scale):
            mesh = ops.scale(mesh, *(float(x) for x in scale[0]))
        elif isinstance(scale, (list, tuple)):
            mesh = ops.scale(mesh, *(float(x) for x in scale))
        else:
            mesh = ops.scale(mesh, float(scale))
    at = kw.get("at")
    if at is None:
        return mesh
    if _is_point_list(at):
        merged = None
        for point in at:
            copy = mesh.translated(as_vec3(point, "inst at"))
            merged = copy if merged is None else merged.merged(copy)
        return merged if merged is not None else mesh
    return mesh.translated(as_vec3(at, "inst at"))


# --- maths ----------------------------------------------------------------- #

def _f_sqrt(ev, x, **kw):
    v = _num(x, "sqrt")
    if v < 0:
        raise PyscultaError("sqrt: negative argument")
    return math.sqrt(v)


def _f_pow(ev, base, exp, **kw):
    try:
        value = math.pow(_num(base, "pow"), _num(exp, "pow"))
    except (ValueError, OverflowError) as exc:
        raise PyscultaError(f"pow: {exc}") from exc
    if not math.isfinite(value):
        raise PyscultaError("pow: result is not finite")
    return value


def _f_rand(ev, i, seed=0, **kw):
    _kwargs(kw, set())
    return rand(_num(i, "rand i"), _num(seed, "rand seed"))


def _f_min(ev, *args, **kw):
    if len(args) < 2:
        raise PyscultaError("min: needs at least two numbers")
    return min(_num(a, "min") for a in args)


def _f_max(ev, *args, **kw):
    if len(args) < 2:
        raise PyscultaError("max: needs at least two numbers")
    return max(_num(a, "max") for a in args)


def _f_clamp(ev, x, lo, hi, **kw):
    return clamp(_num(x, "clamp"), _num(lo, "clamp lo"), _num(hi, "clamp hi"))


def _unary(fn, name):
    def wrapper(ev, x, **kw):
        return fn(_num(x, name))
    return wrapper


def _f_round(ev, x, **kw):
    return round_half_away(_num(x, "round"))


def _f_atan2(ev, y, x, **kw):
    return math.atan2(_num(y, "atan2"), _num(x, "atan2"))


def _f_deg(ev, x, **kw):
    return math.degrees(_num(x, "deg"))


def _f_rad(ev, x, **kw):
    return math.radians(_num(x, "rad"))


def _f_bezier(ev, points, segs=24, **kw):
    _kwargs(kw, set())
    return ops.bezier(points, int(round(_num(segs, "segs"))))


def _f_nurbs(ev, points, degree=3, **kw):
    _kwargs(kw, {"segs", "weights"})
    return ops.nurbs(points, int(round(_num(degree, "degree"))),
                     int(round(_num(kw.get("segs", 32), "segs"))), kw.get("weights"))


def _f_sweep(ev, profile, path, scale_end=1.0, twist=0.0, closed=False, **kw):
    _kwargs(kw, set())
    return ops.sweep(profile, path, _num(scale_end, "scale_end"), _num(twist, "twist"),
                     bool(closed))


def _f_lint(ev, **kw):
    _kwargs(kw, set())
    return ev.query(lint_scene(ev.scene))


_FUNCS = {
    # primitives
    "box": _f_box, "cyl": _f_cyl, "cone": _f_cone, "sphere": _f_sphere, "torus": _f_torus,
    "pipe": _f_pipe, "gear": _f_gear, "extrude2d": _f_extrude2d, "revolve": _f_revolve,
    "loft": _f_loft, "thread": _f_thread, "arc_tube": _f_arc_tube, "tube": _f_tube,
    "text3d": _f_text3d, "load": _f_load, "import": _f_load,
    # booleans
    "add": _f_add, "union": _f_union, "cut": _f_cut, "sub": _f_cut, "diff": _f_cut,
    "intersect": _f_intersect,
    # operators
    "bevel": _f_bevel, "shell": _f_shell, "solidify": _f_solidify, "extrude": _f_extrude,
    "inset": _f_inset, "subsurf": _f_subsurf, "subdiv": _f_subsurf,
    "move": _f_move, "translate": _f_move, "rot": _f_rot, "rotate": _f_rot, "scale": _f_scale,
    "align_z0": _f_align_z0, "align": _f_align, "on": _f_on, "place_on": _f_on,
    "mirror": _f_mirror, "pattern_linear": _f_pattern_linear, "array": _f_pattern_linear,
    "pattern_radial": _f_pattern_radial, "radial": _f_pattern_radial,
    "decimate": _f_decimate, "lod": _f_decimate, "remesh": _f_remesh, "bisect": _f_bisect,
    "loop_cut": _f_loop_cut, "bridge": _f_bridge, "close_holes": _f_close_holes,
    "slide": _f_slide, "proportional": _f_proportional,
    "delete_faces": _f_delete_faces, "erase": _f_delete_faces,
    "join": _f_join, "explode": _f_explode, "split": _f_explode,
    "edge_split": _f_edge_split, "triangulate": _f_triangulate, "screw": _f_screw,
    "deform": _f_deform, "smooth": _f_smooth, "flat": _f_flat, "pivot": _f_pivot,
    "group": _f_group, "inst": _f_inst,
    "mat": _f_mat, "material": _f_mat, "color": _f_color,
    "unwrap": _f_unwrap, "uv": _f_unwrap, "uv_project": _f_uv_project,
    "pack_uv": _f_pack_uv, "uv_info": _f_uv_info,
    "vcolor": _f_vcolor, "skin": _f_skin,
    "rig": _f_rig, "pose": _f_pose, "bind": _f_skin_mesh,
    "auto_weights": _f_auto_weights, "rig_info": _f_rig_info,
    "key": _f_key, "at": _f_at, "frame": _f_frame, "anim_info": _f_anim_info,
    "shape_key": _f_shape_key, "morph": _f_morph, "shape_value": _f_shape_value,
    "shapes": _f_shapes,
    "tangents": _f_noop, "decal_anchor": _f_noop, "anchor": _f_noop,
    "bake_color": _f_noop,
    # queries / state
    "section": _f_section, "clearance": _f_clearance, "features": _f_features,
    "units": _f_units, "checkpoint": _f_checkpoint, "rollback": _f_rollback,
    "undo": _f_undo, "del": _f_del, "lint": _f_lint,
    # maths
    "sqrt": _f_sqrt, "sin": _unary(math.sin, "sin"), "cos": _unary(math.cos, "cos"),
    "tan": _unary(math.tan, "tan"), "asin": _unary(math.asin, "asin"),
    "acos": _unary(math.acos, "acos"), "atan": _unary(math.atan, "atan"),
    "atan2": _f_atan2, "abs": _unary(abs, "abs"), "floor": _unary(math.floor, "floor"),
    "ceil": _unary(math.ceil, "ceil"), "round": _f_round, "min": _f_min, "max": _f_max,
    "clamp": _f_clamp, "pow": _f_pow, "rand": _f_rand, "deg": _f_deg, "rad": _f_rad,
    "bezier": _f_bezier, "nurbs": _f_nurbs, "sweep": _f_sweep,
}
