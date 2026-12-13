"""Stdio MCP server (JSON-RPC 2.0, newline delimited) exposing 4 tools."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import __version__
from .api import Session
from .lint import features_text, lint_scene
from .scene import PyscultaError
from .spec import SPEC_PIPE, get_spec_topic

PROTOCOL_VERSION = "2024-11-05"
MAX_LINE = 16 * 1024 * 1024

EXPORT_FORMATS = ["glb", "obj", "stl", "3mf", "step", "svg", "png"]
VIEWS = ["quad", "front", "back", "right", "left", "top", "iso"]
TOPICS = ["deform", "curves", "uv", "normals", "remesh", "scene"]

TOOLS = [
    {
        "name": "eval",
        "description": (
            "Run transactional Pysculta-Pipe code against the session scene. strict=true "
            "(default) rolls back any part that fails WT=ok / NM=0. Returns per-part "
            "invariants (WT, NM, V, F, g, vol, bbox, size). Pass out=[...] to build, "
            "render and export in one turn.\n\n" + SPEC_PIPE
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Pysculta-Pipe source"},
                "strict": {"type": "boolean", "description": "roll back non-manifold results (default true)"},
                "out": {"type": "array", "items": {"type": "string"},
                        "description": "paths to export after eval (.glb/.step/.3mf/.stl/.obj/.svg/.png)"},
                "part": {"type": "string", "description": "export only this part"},
                "scene": {"type": "boolean", "description": "include every named part"},
                "size": {"type": "integer", "description": "PNG size in pixels (default 512)"},
                "view": {"type": "string", "enum": VIEWS, "description": "PNG camera"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "inspect",
        "description": (
            "Read scene invariants without mutating state. part=... returns compiled "
            "features (planes, bores, wall thickness, symmetry). lint=true runs "
            "craftsmanship checks plus the pairwise contact graph. topic=... returns "
            "the domain spec."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "enum": TOPICS},
                "part": {"type": "string"},
                "lint": {"type": "boolean"},
            },
        },
    },
    {
        "name": "tx",
        "description": "Scene state control: checkpoint, rollback, undo, reset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["checkpoint", "rollback", "undo", "reset"]},
                "tag": {"type": "string", "description": "checkpoint name (default 'default')"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "export",
        "description": (
            "Export the last-modified part, a named part, or the whole scene to "
            ".glb/.step/.3mf/.stl/.obj/.svg/.png (size, view). Provide path and/or paths. "
            "Paths must stay inside --root."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "paths": {"type": "array", "items": {"type": "string"}},
                "part": {"type": "string"},
                "scene": {"type": "boolean"},
                "size": {"type": "integer"},
                "view": {"type": "string", "enum": VIEWS},
            },
        },
    },
    {
        "name": "export_glb",
        "description": (
            "Write the finished model into a directory the caller chooses, and return the "
            "absolute path plus byte size. This is the hand-off tool: call it after the "
            "geometry is final.\n"
            "\n"
            "dir (required): absolute path of the target folder. Created if missing. "
            "Not limited by --root, because the caller is choosing where its own artefact "
            "lands.\n"
            "name: file stem. Defaults to the last-modified part name.\n"
            "format: glb (default) | obj | stl | 3mf | step | svg | png.\n"
            "part / scene: which geometry. Default is the last-modified part.\n"
            "overwrite: true replaces an existing file, false appends _1, _2.\n"
            "move_from: path of an earlier export of the same model. That file is deleted "
            "after the new one is written, so the result is a move instead of a copy.\n"
            "\n"
            "Example: {\"dir\": \"<absolute folder>\", \"name\": \"flange\", \"format\": \"glb\"}"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dir": {"type": "string", "description": "absolute target directory"},
                "name": {"type": "string", "description": "file stem, no extension"},
                "format": {"type": "string", "enum": EXPORT_FORMATS},
                "part": {"type": "string"},
                "scene": {"type": "boolean"},
                "overwrite": {"type": "boolean"},
                "move_from": {"type": "string"},
                "size": {"type": "integer", "description": "PNG size in pixels"},
                "view": {"type": "string", "enum": VIEWS},
            },
            "required": ["dir"],
        },
    },
]

_TYPE_CHECKS = {
    "eval": {"code": str, "strict": bool, "out": list, "part": str, "scene": bool,
             "size": int, "view": str},
    "inspect": {"topic": str, "part": str, "lint": bool},
    "tx": {"action": str, "tag": str},
    "export": {"path": str, "paths": list, "part": str, "scene": bool, "size": int, "view": str},
    "export_glb": {"dir": str, "name": str, "format": str, "part": str, "scene": bool,
                   "overwrite": bool, "move_from": str, "size": int, "view": str},
}


class Server:
    def __init__(self, roots: list[str] | None = None, log_path: str | None = None):
        self.session = Session()
        self.roots = [Path(r).resolve() for r in (roots or [])]
        self.log_path = log_path
        if self.roots:
            for root in self.roots:
                if not root.is_dir():
                    raise SystemExit(f"pysculta-mcp: --root is not a folder: {root}")

    # -- helpers ----------------------------------------------------------- #
    def _log(self, payload: dict) -> None:
        if not self.log_path:
            return
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")

    def _check_path(self, path: str) -> str:
        resolved = Path(path).expanduser().resolve()
        if not self.roots:
            return str(resolved)
        for root in self.roots:
            try:
                resolved.relative_to(root)
                return str(resolved)
            except ValueError:
                continue
        raise PyscultaError(f"path outside the allowed roots: {path}")

    def _validate(self, name: str, args: dict) -> None:
        checks = _TYPE_CHECKS.get(name, {})
        for key, value in args.items():
            if key not in checks:
                raise PyscultaError(f"ERR: unknown argument '{key}'")
            expected = checks[key]
            if value is None:
                continue
            if expected is bool:
                if not isinstance(value, bool):
                    raise PyscultaError(f"ERR: '{key}' must be a boolean, got {json.dumps(value)}")
            elif expected is int:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise PyscultaError(f"ERR: '{key}' must be an integer, got {json.dumps(value)}")
            elif expected is str:
                if not isinstance(value, str):
                    raise PyscultaError(f"ERR: '{key}' must be a string, got {json.dumps(value)}")
            elif expected is list:
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise PyscultaError(f"ERR: '{key}' must be an array of strings")
        if name == "eval" and not isinstance(args.get("code"), str):
            raise PyscultaError("ERR: missing 'code'")
        if name == "tx" and args.get("action") not in ("checkpoint", "rollback", "undo", "reset"):
            raise PyscultaError("ERR: 'action' must be checkpoint|rollback|undo|reset")

    # -- tools ------------------------------------------------------------- #
    def call_tool(self, name: str, args: dict) -> tuple[str, bool]:
        self._validate(name, args)
        if name == "eval":
            return self._tool_eval(args), False
        if name == "inspect":
            return self._tool_inspect(args), False
        if name == "tx":
            return self.session.tx(args["action"], args.get("tag", "default")), False
        if name == "export":
            return self._tool_export(args), False
        if name == "export_glb":
            return self._tool_export_glb(args), False
        raise PyscultaError(f"ERR: unknown tool '{name}'")

    def _tool_eval(self, args: dict) -> str:
        obs = self.session.eval(args["code"], strict=args.get("strict"))
        lines = [obs.text]
        if not obs.ok:
            return "\n".join(lines)
        out = args.get("out") or []
        for target in out:
            try:
                path = self._check_path(target)
                self.session.export(path, part=args.get("part"), scene=bool(args.get("scene")),
                                    size=int(args.get("size") or 512),
                                    view=args.get("view") or "quad")
                lines.append(f"wrote {path}")
            except (PyscultaError, ValueError, OSError) as exc:
                lines.append(f"ERR: {exc}")
        return "\n".join(lines)

    def _tool_inspect(self, args: dict) -> str:
        topic = args.get("topic")
        if topic:
            return get_spec_topic(topic)
        if args.get("lint"):
            return lint_scene(self.session.scene)
        part = args.get("part")
        if part:
            if part not in self.session.scene.parts:
                return f"ERR: unknown part '{part}'"
            return features_text(part, self.session.scene.parts[part])
        return self.session.inspect().text

    def _tool_export(self, args: dict) -> str:
        paths: list[str] = []
        if args.get("path"):
            paths.append(args["path"])
        paths.extend(args.get("paths") or [])
        if not paths:
            return "ERR: missing 'path' or non-empty 'paths'"
        lines = []
        for target in paths:
            try:
                path = self._check_path(target)
                self.session.export(path, part=args.get("part"), scene=bool(args.get("scene")),
                                    size=int(args.get("size") or 512),
                                    view=args.get("view") or "quad")
                lines.append(f"wrote {path}")
            except (PyscultaError, ValueError, OSError) as exc:
                lines.append(f"ERR: {exc}")
        return "\n".join(lines)

    def _tool_export_glb(self, args: dict) -> str:
        directory = args.get("dir")
        if not directory:
            return "ERR: missing 'dir'"
        try:
            written = self.session.export_into(
                directory,
                name=args.get("name"),
                fmt=args.get("format") or "glb",
                part=args.get("part"),
                scene=bool(args.get("scene")),
                size=int(args.get("size") or 512),
                view=args.get("view") or "quad",
                overwrite=bool(args.get("overwrite", True)),
                move_from=args.get("move_from"),
            )
        except (PyscultaError, ValueError, OSError) as exc:
            return f"ERR: {exc}"
        path_only = written.split(" (moved from")[0]
        try:
            size = Path(path_only).stat().st_size
        except OSError:
            size = 0
        line = f"wrote {written} ({size} bytes)"
        if path_only.lower().endswith(".glb"):
            line += " | glTF 2.0 binary, Y-up, PBR"
        return line

    # -- jsonrpc ----------------------------------------------------------- #
    def handle(self, message: dict):
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}
        if method == "initialize":
            return {
                "jsonrpc": "2.0", "id": msg_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "pysculta-mcp", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                text, is_error = self.call_tool(name, args)
            except PyscultaError as exc:
                text, is_error = str(exc), True
            except Exception as exc:  # pragma: no cover - defensive
                text, is_error = f"ERR: {type(exc).__name__}: {exc}", True
            self._log({"tool": name, "arguments": args, "result": text[:2000]})
            return {
                "jsonrpc": "2.0", "id": msg_id,
                "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
            }
        if method in ("notifications/initialized", "initialized", "notifications/cancelled"):
            return None
        if msg_id is None:
            return None
        return {
            "jsonrpc": "2.0", "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def serve(roots: list[str] | None = None, log_path: str | None = None) -> int:
    env_roots = os.environ.get("SCULTA_MCP_ROOT")
    if env_roots:
        roots = list(roots or []) + [p for p in env_roots.split(os.pathsep) if p]
    server = Server(roots, log_path)
    out = sys.stdout
    for line in sys.stdin:
        if not line.strip():
            continue
        if len(line) > MAX_LINE:
            response = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32600, "message": "request too large"}}
            out.write(json.dumps(response) + "\n")
            out.flush()
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            out.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                  "error": {"code": -32700, "message": f"parse error: {exc}"}}) + "\n")
            out.flush()
            continue
        if isinstance(message, list):
            responses = [server.handle(item) for item in message]
            responses = [r for r in responses if r is not None]
            if responses:
                out.write(json.dumps(responses) + "\n")
                out.flush()
            continue
        response = server.handle(message)
        if response is not None:
            out.write(json.dumps(response) + "\n")
            out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="pysculta-mcp", description="Pysculta MCP server (stdio)")
    parser.add_argument("--root", action="append", default=[], help="confine file access to this folder")
    parser.add_argument("--log", help="append a JSONL session journal to this file")
    args = parser.parse_args(argv)
    return serve(roots=args.root, log_path=args.log)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
