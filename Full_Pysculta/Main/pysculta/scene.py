"""Scene state, transactional snapshots and observations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .mesh import Mesh
from .util import fmt_num, fmt_vec, normalize_unit


class PyscultaError(RuntimeError):
    """Raised for script/evaluation errors (CLI exit code 1)."""


class InvariantError(PyscultaError):
    """Raised when strict mode rejects a part (CLI exit code 3)."""

    def __init__(self, message: str, parts: dict):
        super().__init__(message)
        self.parts = parts


def _deep(value):
    """Deep-copy so checkpoints never share mutable state with the live scene."""
    import copy
    return copy.deepcopy(value)


def _format_part(name: str, inv: dict) -> str:
    wt = "ok" if inv["watertight"] else "OPEN"
    bbox = f"bbox=({', '.join(fmt_num(v) for v in inv['bbox_min'])})..({', '.join(fmt_num(v) for v in inv['bbox_max'])})"
    size = fmt_vec(inv["size"])
    return (
        f"{name} WT={wt} NM={inv['non_manifold_edges']} V={inv['verts']} "
        f"F={inv['faces']} g={inv['genus']} vol={fmt_num(inv['volume'])} "
        f"{bbox} size={size}"
    )


@dataclass
class Observation:
    ok: bool = True
    elapsed_ms: float = 0.0
    parts: dict = field(default_factory=dict)
    diff: str = ""
    warnings: list = field(default_factory=list)
    text: str = ""
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "parts": self.parts,
            "diff": self.diff,
            "warnings": list(self.warnings),
            "text": self.text,
        }


class Scene:
    """Holds named parts, persistent scalars and the model unit."""

    def __init__(self, unit: str = "m"):
        self.parts: dict[str, Mesh] = {}
        self.rigs: dict[str, object] = {}
        self.actions: dict[str, object] = {}
        self.frame: float = 0.0
        self.scalars: dict[str, object] = {}
        self.unit = normalize_unit(unit)
        self.default_smooth = 35.0
        self.default_pivot = "origin"
        self.checkpoints: dict[str, dict] = {}
        self.undo_stack: list[dict] = []
        self.messages: list[str] = []
        self.query_lines: list[str] = []

    # -- parts ------------------------------------------------------------- #
    def set_part(self, name: str, mesh: Mesh) -> None:
        self.parts[name] = mesh

    def delete_part(self, name: str) -> bool:
        if name in self.parts:
            del self.parts[name]
            return True
        return False

    def last_part_name(self) -> str | None:
        return next(reversed(self.parts), None) if self.parts else None

    def resolve(self, value):
        """Resolve a part name to its mesh; pass meshes through."""
        if isinstance(value, Mesh):
            return value
        if isinstance(value, str):
            if value in self.parts:
                return self.parts[value]
            raise PyscultaError(f"unknown part '{value}'")
        raise PyscultaError(f"expected a part or mesh, got {type(value).__name__}")

    # -- transactions ------------------------------------------------------ #
    def snapshot(self) -> dict:
        return {
            "parts": {name: mesh.copy() for name, mesh in self.parts.items()},
            "rigs": {name: _deep(rig) for name, rig in self.rigs.items()},
            "actions": _deep(self.actions),
            "frame": self.frame,
            "scalars": dict(self.scalars),
            "unit": self.unit,
            "default_smooth": self.default_smooth,
            "default_pivot": self.default_pivot,
        }

    def restore(self, snap: dict) -> None:
        self.parts = {name: mesh.copy() for name, mesh in snap["parts"].items()}
        self.rigs = {name: _deep(rig) for name, rig in snap.get("rigs", {}).items()}
        self.actions = _deep(snap.get("actions", {}))
        self.frame = snap.get("frame", 0.0)
        self.scalars = dict(snap["scalars"])
        self.unit = snap["unit"]
        self.default_smooth = snap["default_smooth"]
        self.default_pivot = snap["default_pivot"]

    def checkpoint(self, tag: str = "default") -> str:
        self.checkpoints[tag] = self.snapshot()
        return f"checkpoint '{tag}' saved ({len(self.parts)} parts)"

    def rollback(self, tag: str = "default") -> str:
        if tag not in self.checkpoints:
            raise PyscultaError(f"no checkpoint named '{tag}'")
        self.undo_stack.append(self.snapshot())
        self.restore(self.checkpoints[tag])
        return f"rolled back to '{tag}' ({len(self.parts)} parts)"

    def undo(self) -> str:
        if not self.undo_stack:
            raise PyscultaError("nothing to undo")
        snap = self.undo_stack.pop()
        self.restore(snap)
        return f"undo ({len(self.parts)} parts)"

    def reset(self) -> str:
        self.undo_stack.append(self.snapshot())
        self.parts.clear()
        self.scalars.clear()
        self.unit = "m"
        self.checkpoints.clear()
        return "scene reset"

    # -- observation ------------------------------------------------------- #
    def observe(self, changed: list[str] | None = None, elapsed_ms: float = 0.0,
                warnings: list | None = None, strict: bool = True) -> Observation:
        parts_inv: dict[str, dict] = {}
        lines: list[str] = []
        for name, mesh in self.parts.items():
            inv = mesh.invariants()
            parts_inv[name] = inv
            lines.append(_format_part(name, inv))
        lines.extend(self.query_lines)
        diff_bits = []
        if changed:
            diff_bits.append("changed: " + ", ".join(changed))
        diff_bits.append(f"parts={len(self.parts)}")
        diff_bits.append(f"unit={self.unit}")
        text = "\n".join(lines + [" | ".join(diff_bits)]) if lines else " | ".join(diff_bits)
        return Observation(
            ok=True,
            elapsed_ms=elapsed_ms,
            parts=parts_inv,
            diff=" | ".join(diff_bits),
            warnings=list(warnings or []),
            text=text,
        )
