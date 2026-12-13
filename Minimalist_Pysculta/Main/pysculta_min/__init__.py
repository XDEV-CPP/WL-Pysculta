"""pysculta-py — a pure-Python headless polyhedral modelling engine for AI agents.

Public surface mirrors Pysculta's JS API:

    import pysculta
    obs = pysculta.eval_pipe("flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))")
    glb = pysculta.export_mesh("plate = box(1, 1, 0.1)", "glb")
    png = pysculta.render_png("plate = box(1, 1, 0.1)", 512)
"""

from __future__ import annotations

__version__ = "0.4.6-py1"

from .api import Session, eval_pipe
from .mesh import Mesh
from .render import draw_svg, render_png
from .scene import Observation, PyscultaError
from .spec import SPEC_PIPE, get_spec, get_spec_topic


def export_mesh(code: str, fmt: str = "glb", *, strict: bool = True,
                unit: str | None = None, part: str | None = None,
                scene: bool = False, size: int = 512, view: str = "quad") -> bytes:
    """Evaluate `code` and return the exported bytes for `fmt`."""
    session = Session(unit or "m", strict)
    obs = session.eval(code, strict=strict, unit=unit)
    if not obs.ok:
        raise PyscultaError(obs.error or "evaluation failed")
    return session.export_bytes(fmt, part=part, scene=scene, size=size, view=view)


def render_png_bytes(code: str, size: int = 512, *, view: str = "quad",
                     strict: bool = True, unit: str | None = None) -> bytes:
    return export_mesh(code, "png", strict=strict, unit=unit, size=size, view=view)


def draw_svg_text(code: str, *, strict: bool = True, unit: str | None = None) -> str:
    return export_mesh(code, "svg", strict=strict, unit=unit).decode("utf-8")


__all__ = [
    "Session",
    "Mesh",
    "Observation",
    "PyscultaError",
    "SPEC_PIPE",
    "eval_pipe",
    "export_mesh",
    "render_png_bytes",
    "draw_svg_text",
    "get_spec",
    "get_spec_topic",
    "render_png",
    "draw_svg",
    "__version__",
]
