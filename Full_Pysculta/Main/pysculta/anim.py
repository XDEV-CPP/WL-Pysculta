"""Keyframe animation and shape keys.

Two independent pieces, both deliberately small:

* **Actions** animate rig bones.  A track stores keys as
  ``(frame, axis, angle, translate)`` and interpolates the *angle* rather than a
  quaternion -- for bone animation that is what an artist actually authors, and
  it avoids slerp sign flipping on the way.
* **Shape keys** store an absolute target vertex array per key.  `morph` blends
  base -> target by a factor, which is Blender's "absolute shape key" with a
  single slider.

Topology-changing operators invalidate shape keys (the vertex count no longer
matches), so they are dropped with a note instead of silently misindexing.
"""

from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh
from .rig import Rig, quat_from_axis_angle


# --------------------------------------------------------------------------- #
# interpolation
# --------------------------------------------------------------------------- #

INTERP_MODES = ("linear", "bezier", "constant", "smooth")


def _ease(t: float, mode: str) -> float:
    """Remap a 0..1 parameter according to the interpolation mode."""
    t = max(0.0, min(1.0, t))
    key = str(mode).strip().lower()
    if key == "linear":
        return t
    if key in ("bezier", "smooth", "smoothstep"):
        return t * t * (3.0 - 2.0 * t)
    if key in ("constant", "step", "hold"):
        return 0.0 if t < 1.0 else 1.0
    if key in ("ease_in", "in"):
        return t * t
    if key in ("ease_out", "out"):
        return 1.0 - (1.0 - t) ** 2
    raise ValueError(f"anim: unknown interpolation '{mode}' "
                     "(linear|bezier|constant|ease_in|ease_out)")


class Track:
    """Keyframes for one bone: axis/angle rotation plus a translation offset."""

    __slots__ = ("keys", "interp")

    def __init__(self, interp: str = "bezier"):
        self.keys: list[dict] = []
        self.interp = str(interp)

    def add(self, frame: float, axis, angle: float, translate) -> None:
        axis = np.asarray(axis, dtype=float).reshape(3)
        length = float(np.linalg.norm(axis))
        axis = axis / length if length > 1e-12 else np.array([1.0, 0.0, 0.0])
        self.keys.append({
            "frame": float(frame),
            "axis": axis,
            "angle": float(angle),
            "translate": np.asarray(translate, dtype=float).reshape(3),
        })
        self.keys.sort(key=lambda k: k["frame"])

    def sample(self, frame: float):
        """(axis, angle, translate) at `frame`, clamped outside the key range."""
        if not self.keys:
            return np.array([1.0, 0.0, 0.0]), 0.0, np.zeros(3)
        if len(self.keys) == 1:
            k = self.keys[0]
            return k["axis"], k["angle"], k["translate"]
        f = float(frame)
        if f <= self.keys[0]["frame"]:
            k = self.keys[0]
            return k["axis"], k["angle"], k["translate"]
        if f >= self.keys[-1]["frame"]:
            k = self.keys[-1]
            return k["axis"], k["angle"], k["translate"]
        for i in range(len(self.keys) - 1):
            a, b = self.keys[i], self.keys[i + 1]
            if not (a["frame"] <= f <= b["frame"]):
                continue
            span = b["frame"] - a["frame"]
            t = 0.0 if span <= 1e-12 else (f - a["frame"]) / span
            w = _ease(t, self.interp)
            # interpolate the axis too: a bone that rotates about X then about Y
            # should sweep between them instead of snapping at the key
            axis = a["axis"] * (1.0 - w) + b["axis"] * w
            length = float(np.linalg.norm(axis))
            axis = axis / length if length > 1e-12 else a["axis"]
            angle = a["angle"] + (b["angle"] - a["angle"]) * w
            translate = a["translate"] * (1.0 - w) + b["translate"] * w
            return axis, angle, translate
        k = self.keys[-1]
        return k["axis"], k["angle"], k["translate"]

    def __len__(self) -> int:
        return len(self.keys)


class Action:
    """A set of tracks keyed by bone name."""

    def __init__(self, interp: str = "bezier"):
        self.tracks: dict[str, Track] = {}
        self.interp = str(interp)

    def key(self, bone: str, frame: float, axis, angle: float,
            translate=(0.0, 0.0, 0.0), interp: str | None = None) -> "Action":
        track = self.tracks.get(bone)
        if track is None:
            track = Track(interp or self.interp)
            self.tracks[bone] = track
        elif interp:
            track.interp = str(interp)
        track.add(frame, axis, angle, translate)
        return self

    def sample(self, frame: float) -> dict[str, tuple]:
        return {bone: track.sample(frame) for bone, track in self.tracks.items()}

    def frame_range(self) -> tuple[float, float]:
        frames = [k["frame"] for t in self.tracks.values() for k in t.keys]
        if not frames:
            return 0.0, 0.0
        return min(frames), max(frames)

    def __len__(self) -> int:
        return sum(len(t) for t in self.tracks.values())


def apply_action(rig: Rig, action: Action, frame: float) -> Rig:
    """Pose every keyed bone of `rig` at `frame` (bones without keys reset)."""
    rig.clear_pose()
    for bone_name, (axis, angle, translate) in action.sample(frame).items():
        bone = rig.bones.get(bone_name)
        if bone is None:
            continue
        bone.pose_rot = quat_from_axis_angle(axis, angle)
        bone.pose_loc = np.asarray(translate, dtype=float).reshape(3)
    return rig


# --------------------------------------------------------------------------- #
# shape keys
# --------------------------------------------------------------------------- #

SHAPE_TAG = "shape_keys"


def _shape_table(mesh: Mesh) -> dict:
    table = mesh.tags.get(SHAPE_TAG)
    if table is None:
        table = {}
        mesh.tags[SHAPE_TAG] = table
    return table


def add_shape_key(mesh: Mesh, name: str, target, value: float = 1.0) -> Mesh:
    """Store an absolute target shape (same vertex count as `mesh`)."""
    out = mesh.copy()
    pts = np.asarray(target, dtype=float)
    if pts.shape != out.verts.shape:
        if pts.ndim == 1 and pts.size == out.verts.size:
            pts = pts.reshape(out.verts.shape)
        else:
            raise ValueError(
                f"shape_key: target has {pts.size} coordinates, mesh has {out.verts.size}")
    table = dict(out.tags.get(SHAPE_TAG) or {})
    table[str(name)] = {"target": pts.copy(), "value": float(value)}
    out.tags[SHAPE_TAG] = table
    return out


def add_shape_delta(mesh: Mesh, name: str, delta) -> Mesh:
    """Store a relative shape key (offset added to the base)."""
    d = np.asarray(delta, dtype=float)
    if d.shape != mesh.verts.shape:
        if d.ndim == 1 and d.size == mesh.verts.size:
            d = d.reshape(mesh.verts.shape)
        else:
            raise ValueError(
                f"shape_key: delta has {d.size} values, mesh has {mesh.verts.size}")
    return add_shape_key(mesh, name, mesh.verts + d)


def morph(mesh: Mesh, name: str | None = None, t: float = 1.0) -> Mesh:
    """Blend towards a shape key by `t` (0 = base, 1 = target).

    With no name, every key is applied with its own stored weight -- which is
    what you want when a model carries several absolute keys at 0.
    """
    table = mesh.tags.get(SHAPE_TAG)
    if not table:
        raise ValueError("morph: mesh has no shape keys")
    out = mesh.copy()
    base = mesh.verts
    if name is None:
        acc = base.copy()
        for key in table.values():
            w = float(key.get("value", 0.0))
            if abs(w) < 1e-12:
                continue
            acc = acc + (key["target"] - base) * w
        out.verts = acc
        return out
    key = table.get(str(name))
    if key is None:
        raise ValueError(f"morph: unknown shape key '{name}' "
                         f"(have: {', '.join(table)})")
    w = float(t)
    out.verts = base + (key["target"] - base) * w
    return out


def set_shape_value(mesh: Mesh, name: str, value: float) -> Mesh:
    """Change a key's stored weight without morphing now."""
    table = dict(mesh.tags.get(SHAPE_TAG) or {})
    if str(name) not in table:
        raise ValueError(f"shape_key: unknown key '{name}'")
    entry = dict(table[str(name)])
    entry["value"] = float(value)
    table[str(name)] = entry
    out = mesh.copy()
    out.tags[SHAPE_TAG] = table
    return out


def shape_report(mesh: Mesh) -> str:
    table = mesh.tags.get(SHAPE_TAG) or {}
    if not table:
        return "shapes = none"
    names = ", ".join(f"{k}@{v.get('value', 0.0):g}" for k, v in table.items())
    return f"shapes = {len(table)} key(s): {names}"


def anim_report(action: Action) -> str:
    if not action.tracks:
        return "action = empty"
    lo, hi = action.frame_range()
    bones = ", ".join(f"{b}({len(t)})" for b, t in action.tracks.items())
    return (f"action = {len(action)} key(s) over {len(action.tracks)} bone(s), "
            f"frames {lo:g}..{hi:g}, interp {action.interp} | {bones}")
