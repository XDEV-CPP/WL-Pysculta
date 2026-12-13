"""Skeleton, skinning and pose evaluation.

A rig is a flat list of bones with a parent index, a rest transform and a pose
transform.  Skinning supports the two standard methods:

* LBS (linear blend skinning) -- weighted matrix average.  Cheap, but collapses
  volume at joints.
* DQS (dual quaternion skinning) -- weighted dual-quaternion blend followed by
  normalisation.  Avoids the candy-wrapper collapse, which is why Blender's
  "Preserve Volume" option exists.

Rest and pose are stored as ``(translation, quaternion, scale)`` triples so a
pose can be authored as bone-local rotation without rebuilding matrices.
"""

from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh


# --------------------------------------------------------------------------- #
# quaternions
# --------------------------------------------------------------------------- #


def quat_from_axis_angle(axis, angle_deg: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) for a rotation of `angle_deg` about `axis`."""
    ax = np.asarray(axis, dtype=float).reshape(3)
    length = float(np.linalg.norm(ax))
    if length < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = ax / length
    half = math.radians(float(angle_deg)) * 0.5
    s = math.sin(half)
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(np.asarray(q, dtype=float))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _trs_matrix(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    rot = quat_to_matrix(q)
    m[:3, :3] = rot @ np.diag(s)
    m[:3, 3] = t
    return m


# --------------------------------------------------------------------------- #
# bones
# --------------------------------------------------------------------------- #


class Bone:
    """One bone: rest head/tail plus a local pose rotation."""

    __slots__ = ("name", "parent", "head", "tail", "roll", "pose_rot", "pose_loc", "pose_scale")

    def __init__(self, name: str, head, tail, parent: str | None = None, roll: float = 0.0):
        self.name = str(name)
        self.parent = parent
        self.head = np.asarray(head, dtype=float).reshape(3)
        self.tail = np.asarray(tail, dtype=float).reshape(3)
        self.roll = float(roll)
        self.pose_rot = np.array([1.0, 0.0, 0.0, 0.0])   # quaternion, bone-local
        self.pose_loc = np.zeros(3)
        self.pose_scale = np.ones(3)

    def length(self) -> float:
        return float(np.linalg.norm(self.tail - self.head))

    def rest_matrix(self) -> np.ndarray:
        """Bone-local -> armature space at rest: Y along the bone."""
        y = self.tail - self.head
        length = float(np.linalg.norm(y))
        if length < 1e-12:
            y = np.array([0.0, 1.0, 0.0])
            length = 1.0
        y = y / length
        # pick a stable reference axis that is not parallel to the bone
        ref = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        x = np.cross(y, ref)
        nx = float(np.linalg.norm(x))
        x = x / nx if nx > 1e-12 else np.array([1.0, 0.0, 0.0])
        z = np.cross(x, y)
        roll = quat_to_matrix(quat_from_axis_angle(y, self.roll))
        rot = np.stack([x, y, z], axis=1) @ roll
        m = np.eye(4)
        m[:3, :3] = rot
        m[:3, 3] = self.head
        return m

    def pose_matrix(self) -> np.ndarray:
        local = _trs_matrix(self.pose_loc, self.pose_rot, self.pose_scale)
        return self.rest_matrix() @ local

    def __repr__(self) -> str:
        return f"Bone({self.name!r}, parent={self.parent!r})"


class Rig:
    """A bone hierarchy that can skin meshes and evaluate a pose."""

    def __init__(self):
        self.bones: dict[str, Bone] = {}
        self.order: list[str] = []

    def add(self, name: str, head, tail, parent: str | None = None, roll: float = 0.0) -> Bone:
        if name in self.bones:
            raise ValueError(f"rig: bone '{name}' already exists")
        if parent is not None and parent not in self.bones:
            raise ValueError(f"rig: parent bone '{parent}' does not exist")
        bone = Bone(name, head, tail, parent, roll)
        self.bones[name] = bone
        self.order.append(name)
        return bone

    def chain(self, points, prefix: str = "bone") -> list[str]:
        """Build a parented chain from a polyline of joint positions."""
        pts = [np.asarray(p, dtype=float).reshape(3) for p in points]
        if len(pts) < 2:
            raise ValueError("rig: a chain needs at least 2 points")
        names = []
        parent = None
        for i in range(len(pts) - 1):
            name = f"{prefix}{i + 1}"
            self.add(name, pts[i], pts[i + 1], parent=parent)
            names.append(name)
            parent = name
        return names

    def rest_world(self) -> dict[str, np.ndarray]:
        """Bone-local -> mesh space matrices at rest (parents composed in)."""
        out: dict[str, np.ndarray] = {}
        for name in self.order:
            bone = self.bones[name]
            m = bone.rest_matrix()
            if bone.parent is not None:
                parent = self.bones[bone.parent]
                # parent rest matrix maps parent-local to world; the bone head is
                # already in world space, so compose through the parent's inverse
                out[name] = out[bone.parent] @ (np.linalg.inv(parent.rest_matrix()) @ m)
            else:
                out[name] = m
        return out

    def pose_world(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in self.order:
            bone = self.bones[name]
            m = bone.pose_matrix()
            if bone.parent is not None:
                parent = self.bones[bone.parent]
                out[name] = out[bone.parent] @ (np.linalg.inv(parent.rest_matrix()) @ m)
            else:
                out[name] = m
        return out

    def pose(self, name: str, rotate=None, angle: float = 0.0,
             axis=(1.0, 0.0, 0.0), translate=None, scale=None) -> "Rig":
        """Set a bone's local pose.  `rotate` is a quaternion or an axis name."""
        bone = self.bones.get(name)
        if bone is None:
            raise ValueError(f"pose: unknown bone '{name}'")
        if rotate is not None:
            if isinstance(rotate, str):
                key = rotate.strip().lower()
                table = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
                if key not in table:
                    raise ValueError(f"pose: unknown axis '{rotate}'")
                bone.pose_rot = quat_from_axis_angle(table[key], angle)
            else:
                q = np.asarray(rotate, dtype=float).reshape(-1)
                if len(q) == 4:
                    bone.pose_rot = quat_normalize(q)
                elif len(q) == 3:
                    bone.pose_rot = quat_from_axis_angle(q, angle)
                else:
                    raise ValueError("pose: rotate needs 3 (axis) or 4 (quaternion) numbers")
        elif angle:
            bone.pose_rot = quat_from_axis_angle(axis, angle)
        if translate is not None:
            bone.pose_loc = np.asarray(translate, dtype=float).reshape(3)
        if scale is not None:
            s = np.asarray(scale, dtype=float).reshape(-1)
            bone.pose_scale = np.repeat(s, 3)[:3] if len(s) == 1 else s[:3]
        return self

    def clear_pose(self) -> "Rig":
        for bone in self.bones.values():
            bone.pose_rot = np.array([1.0, 0.0, 0.0, 0.0])
            bone.pose_loc = np.zeros(3)
            bone.pose_scale = np.ones(3)
        return self


# --------------------------------------------------------------------------- #
# skinning
# --------------------------------------------------------------------------- #


def _weight_table(mesh: Mesh, layer: str) -> dict[int, dict[str, float]]:
    table = mesh.weights.get(layer)
    if table is None:
        raise ValueError(f"skin: mesh has no weight layer '{layer}'")
    return table


def skin_lbs(mesh: Mesh, rig: Rig, layer: str = "skin") -> Mesh:
    """Linear blend skinning."""
    table = _weight_table(mesh, layer)
    rest = rig.rest_world()
    posed = rig.pose_world()
    deltas = {}
    for name in rig.order:
        if name in rest and name in posed:
            deltas[name] = posed[name] @ np.linalg.inv(rest[name])
    out = mesh.copy()
    verts = mesh.verts.copy()
    for vi in range(len(verts)):
        weights = {b: w for b, w in table.get(vi, {}).items() if b in deltas and w > 0}
        if not weights:
            continue
        total = sum(weights.values())
        if total <= 0:
            continue
        p = np.array([*verts[vi], 1.0])
        acc = np.zeros(4)
        for bone, w in weights.items():
            acc += (deltas[bone] @ p) * (w / total)
        out.verts[vi] = acc[:3]
    return out


def _dual_quat(matrix: np.ndarray):
    """Matrix -> (real, dual) unit dual quaternion."""
    rot = matrix[:3, :3]
    t = matrix[:3, 3]
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s,
                      (rot[2, 1] - rot[1, 2]) / s,
                      (rot[0, 2] - rot[2, 0]) / s,
                      (rot[1, 0] - rot[0, 1]) / s])
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        q = np.array([(rot[2, 1] - rot[1, 2]) / s, 0.25 * s,
                      (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s])
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        q = np.array([(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s,
                      0.25 * s, (rot[1, 2] + rot[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        q = np.array([(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s,
                      (rot[1, 2] + rot[2, 1]) / s, 0.25 * s])
    q = quat_normalize(q)
    dual = 0.5 * quat_mul(np.array([0.0, *t]), q)
    return q, dual


def skin_dqs(mesh: Mesh, rig: Rig, layer: str = "skin") -> Mesh:
    """Dual quaternion skinning (volume preserving at joints)."""
    table = _weight_table(mesh, layer)
    rest = rig.rest_world()
    posed = rig.pose_world()
    dqs = {}
    for name in rig.order:
        if name in rest and name in posed:
            dqs[name] = _dual_quat(posed[name] @ np.linalg.inv(rest[name]))
    out = mesh.copy()
    verts = mesh.verts.copy()
    ref_real = None
    for vi in range(len(verts)):
        weights = {b: w for b, w in table.get(vi, {}).items() if b in dqs and w > 0}
        if not weights:
            continue
        total = sum(weights.values())
        if total <= 0:
            continue
        blended_real = np.zeros(4)
        blended_dual = np.zeros(4)
        for bone, w in weights.items():
            r, d = dqs[bone]
            wn = w / total
            if ref_real is not None and float(np.dot(ref_real, r)) < 0:
                r = -r
                d = -d
            blended_real += r * wn
            blended_dual += d * wn
        ref_real = blended_real
        length = float(np.linalg.norm(blended_real))
        if length < 1e-12:
            continue
        real = blended_real / length
        dual = blended_dual / length
        # rotation by real, translation = 2 * dual * conj(real)
        t = 2.0 * quat_mul(dual, np.array([real[0], -real[1], -real[2], -real[3]]))
        rot = quat_to_matrix(real)
        out.verts[vi] = rot @ verts[vi] + t[1:4]
    return out


def skin(mesh: Mesh, rig: Rig, layer: str = "skin", method: str = "lbs") -> Mesh:
    key = str(method).strip().lower()
    if key in ("lbs", "linear"):
        return skin_lbs(mesh, rig, layer)
    if key in ("dqs", "dual", "preserve_volume", "preserve"):
        return skin_dqs(mesh, rig, layer)
    raise ValueError(f"skin: unknown method '{method}' (lbs|dqs)")


def auto_weights(mesh: Mesh, rig: Rig, layer: str = "skin",
                 falloff: float = 2.0) -> Mesh:
    """Distance-based automatic weights: inverse-distance to each bone segment."""
    out = mesh.copy()
    table: dict[int, dict[str, float]] = {}
    if len(mesh.verts) == 0:
        out.weights[layer] = table
        return out
    segs = []
    for name in rig.order:
        bone = rig.bones[name]
        segs.append((name, bone.head, bone.tail))
    power = max(1e-3, float(falloff))
    for vi, v in enumerate(mesh.verts):
        dists = []
        for name, head, tail in segs:
            seg = tail - head
            seg_len2 = float(np.dot(seg, seg))
            if seg_len2 < 1e-18:
                dists.append((name, float(np.linalg.norm(v - head))))
                continue
            t = float(np.dot(v - head, seg)) / seg_len2
            t = max(0.0, min(1.0, t))
            foot = head + seg * t
            dists.append((name, float(np.linalg.norm(v - foot))))
        dists.sort(key=lambda it: it[1])
        # keep the two closest bones, which is enough for a clean two-bone blend
        keep = dists[:2] if len(dists) > 1 else dists
        eps = 1e-9
        raw = [(name, 1.0 / (d + eps) ** power) for name, d in keep]
        total = sum(w for _n, w in raw)
        if total <= 0:
            continue
        table[vi] = {name: w / total for name, w in raw}
    out.weights[layer] = table
    return out


def rig_report(rig: Rig) -> str:
    """One-line rig summary."""
    roots = [b for b in rig.order if rig.bones[b].parent is None]
    total_len = sum(rig.bones[b].length() for b in rig.order)
    posed = sum(1 for b in rig.order
                if abs(rig.bones[b].pose_rot[0] - 1.0) > 1e-9
                or float(np.linalg.norm(rig.bones[b].pose_loc)) > 1e-9)
    return (f"rig = {len(rig.order)} bone(s), roots {len(roots)}, "
            f"length {total_len:.4f}, posed {posed}")
