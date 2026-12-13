"""Public session API: eval, export, render, draw, inspect, transactions."""

from __future__ import annotations

import time
from pathlib import Path

from .io.formats import export_bytes, export_step, write_file
from .lang.evaluator import Evaluator
from .lang.parser import ParseError
from .lint import lint_scene
from .mesh import Mesh
from .render import draw_svg, render_png
from .scene import InvariantError, Observation, PyscultaError, Scene
from .util import normalize_unit


class Session:
    """Stateful modelling session (the Python equivalent of PyscultaSession)."""

    def __init__(self, unit: str = "m", strict: bool = True):
        self.scene = Scene(unit)
        self.evaluator = Evaluator(self.scene)
        self.strict = bool(strict)

    # -- evaluation -------------------------------------------------------- #
    def eval(self, code: str, strict: bool | None = None, unit: str | None = None) -> Observation:
        strict = self.strict if strict is None else bool(strict)
        if unit:
            self.scene.unit = normalize_unit(unit)
        snapshot = self.scene.snapshot()
        self.evaluator.changed = []
        self.evaluator.warnings = []
        self.evaluator.query_lines = []
        self.scene.query_lines = []
        start = time.perf_counter()
        try:
            self.evaluator.run(code)
        except (PyscultaError, ParseError, ValueError, ZeroDivisionError) as exc:
            self.scene.restore(snapshot)
            elapsed = (time.perf_counter() - start) * 1000.0
            return Observation(ok=False, elapsed_ms=elapsed, error=str(exc),
                               text=f"ERR: {exc}", diff="rolled back")
        self.scene.query_lines = list(self.evaluator.query_lines)
        changed = list(dict.fromkeys(self.evaluator.changed))
        if strict:
            bad: dict[str, str] = {}
            for name in changed:
                mesh = self.scene.parts.get(name)
                if mesh is None or mesh.is_empty():
                    continue
                inv = mesh.invariants()
                problems = []
                if not inv["watertight"]:
                    problems.append(f"WT=OPEN ({inv['boundary_edges']} boundary edges)")
                if inv["non_manifold_edges"]:
                    problems.append(f"NM={inv['non_manifold_edges']}")
                if inv["nan_verts"]:
                    problems.append("NaN vertices")
                if inv["volume"] <= 0:
                    problems.append("zero volume")
                if problems:
                    bad[name] = ", ".join(problems)
            if bad:
                self.scene.restore(snapshot)
                elapsed = (time.perf_counter() - start) * 1000.0
                detail = "; ".join(f"{k}: {v}" for k, v in bad.items())
                return Observation(
                    ok=False, elapsed_ms=elapsed,
                    error=f"SCULTA_INVARIANT: {detail}",
                    text=f"ERR SCULTA_INVARIANT {detail} (rolled back)", diff="rolled back")
        elapsed = (time.perf_counter() - start) * 1000.0
        obs = self.scene.observe(changed, elapsed, self.evaluator.warnings, strict)
        return obs

    def inspect(self) -> Observation:
        return self.scene.observe([], 0.0, [], self.strict)

    def tx(self, action: str, tag: str = "default") -> str:
        action = (action or "").lower()
        if action == "checkpoint":
            return self.scene.checkpoint(tag)
        if action == "rollback":
            return self.scene.rollback(tag)
        if action == "undo":
            return self.scene.undo()
        if action == "reset":
            return self.scene.reset()
        raise PyscultaError(f"tx: unknown action '{action}' (checkpoint|rollback|undo|reset)")

    def lint(self) -> str:
        return lint_scene(self.scene)

    # -- selection --------------------------------------------------------- #
    def _select(self, part: str | None, scene: bool) -> dict[str, Mesh]:
        if scene:
            return dict(self.scene.parts)
        if part:
            if part not in self.scene.parts:
                raise PyscultaError(f"unknown part '{part}'")
            return {part: self.scene.parts[part]}
        last = self.scene.last_part_name()
        if last is None:
            raise PyscultaError("nothing to export: the scene has no parts")
        return {last: self.scene.parts[last]}

    # -- export ------------------------------------------------------------ #
    def export_bytes(self, fmt: str, part: str | None = None, scene: bool = False,
                     size: int = 512, view: str = "quad") -> bytes:
        fmt = fmt.lower().lstrip(".")
        parts = self._select(part, scene)
        if fmt == "png":
            return render_png(parts, size=size, view=view, unit=self.scene.unit)
        if fmt == "svg":
            return draw_svg(parts, unit=self.scene.unit).encode("utf-8")
        if fmt in ("step", "stp"):
            return export_step(parts, unit=self.scene.unit).encode("utf-8")
        return export_bytes(f"out.{fmt}", parts, self.scene.unit,
                            self.scene.default_smooth)

    def export(self, path: str, part: str | None = None, scene: bool = False,
               size: int = 512, view: str = "quad") -> str:
        suffix = Path(path).suffix.lower().lstrip(".")
        if suffix == "blend":
            return self._export_blend(path, part, scene)
        data = self.export_bytes(suffix, part, scene, size, view)
        return write_file(path, data)

    def _export_blend(self, path: str, part: str | None, scene: bool) -> str:
        import os
        import shutil
        import subprocess
        import tempfile

        blender = os.environ.get("BLENDER_BIN") or shutil.which("blender")
        if not blender:
            raise PyscultaError(
                "export: .blend needs a local Blender (set BLENDER_BIN or put blender on PATH)")
        glb = self.export_bytes("glb", part, scene)
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "scene.glb"
            glb_path.write_bytes(glb)
            script = (
                "import bpy,sys\n"
                "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                f"bpy.ops.import_scene.gltf(filepath=r'{glb_path}')\n"
                f"bpy.ops.wm.save_as_mainfile(filepath=r'{Path(path).resolve()}')\n"
            )
            script_path = Path(tmp) / "bridge.py"
            script_path.write_text(script, encoding="utf-8")
            result = subprocess.run([blender, "-b", "--python", str(script_path)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise PyscultaError(f"export: Blender bridge failed: {result.stderr.strip()[:400]}")
        return str(path)


def eval_pipe(code: str, *, strict: bool = True, unit: str | None = None,
              out: str | None = None, render: str | None = None,
              draw: str | None = None, scene: bool = False,
              size: int = 512, view: str = "quad", session: Session | None = None):
    """One-shot helper: evaluate `code` and optionally write outputs."""
    sess = session or Session(unit or "m", strict)
    obs = sess.eval(code, strict=strict, unit=unit)
    if not obs.ok:
        return obs
    if out:
        sess.export(out, scene=scene)
    if render:
        sess.export(render, scene=scene, size=size, view=view)
    if draw:
        sess.export(draw, scene=scene)
    return obs
