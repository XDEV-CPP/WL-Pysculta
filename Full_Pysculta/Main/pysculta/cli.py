"""Command line interface: pysculta eval | lint | render | draw | spec | mcp | version."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .api import Session
from .scene import PyscultaError
from .spec import get_spec

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INVARIANT = 3


def _read_script(path: str | None) -> str:
    if path is None or path == "-":
        return sys.stdin.read()
    p = Path(path)
    if not p.exists():
        raise PyscultaError(f"script not found: {path}")
    return p.read_text(encoding="utf-8")


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dialect", "-d", default="pipe", help="pipe (default) or compact")
    parser.add_argument("--unit", "-u", default="m", help="m|cm|mm|um|in|ft")
    parser.add_argument("--strict", dest="strict", action="store_true", default=True)
    parser.add_argument("--no-strict", dest="strict", action="store_false")
    parser.add_argument("--scene", action="store_true", help="include every named part")
    parser.add_argument("--pivot", default="origin", help="origin|center|base")
    parser.add_argument("--smooth", type=float, default=35.0, help="auto-smooth angle")
    parser.add_argument("script", nargs="?", help="script path or - for stdin")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysculta", description="Headless polyhedral 3D modelling engine (Python port)")
    parser.add_argument("--version", "-V", action="version", version=f"pysculta {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_eval = sub.add_parser("eval", help="evaluate a script and optionally export")
    _add_common(p_eval)
    p_eval.add_argument("--critique", action="store_true")
    p_eval.add_argument("--json", action="store_true")
    p_eval.add_argument("--out", "-o")
    p_eval.add_argument("--out-dir", help="write the model into this directory")
    p_eval.add_argument("--format", default="glb",
                        help="format used with --out-dir (glb/obj/stl/3mf/step/svg/png)")
    p_eval.add_argument("--render")
    p_eval.add_argument("--draw")
    p_eval.add_argument("--view", default="quad")
    p_eval.add_argument("--size", type=int, default=512)

    p_lint = sub.add_parser("lint", help="evaluate and run craftsmanship lint")
    _add_common(p_lint)
    p_lint.add_argument("--json", action="store_true")

    p_render = sub.add_parser("render", help="evaluate and render a PNG preview")
    _add_common(p_render)
    p_render.add_argument("--out", "-o", required=True)
    p_render.add_argument("--view", default="quad")
    p_render.add_argument("--size", type=int, default=512)

    p_draw = sub.add_parser("draw", help="evaluate and draw an SVG blueprint")
    _add_common(p_draw)
    p_draw.add_argument("--out", "-o", required=True)

    p_spec = sub.add_parser("spec", help="print the language reference")
    p_spec.add_argument("--dialect", "-d", default="pipe")
    p_spec.add_argument("--topic")
    p_spec.add_argument("--gbnf", action="store_true")
    p_spec.add_argument("topic_pos", nargs="?", help="topic name")

    p_mcp = sub.add_parser("mcp", help="start the stdio MCP server")
    p_mcp.add_argument("--root", action="append", default=[])
    p_mcp.add_argument("--log")

    sub.add_parser("version", help="print the version")
    return parser


def _run_script(args) -> tuple[Session, object, int]:
    source = _read_script(args.script)
    session = Session(unit=args.unit, strict=args.strict)
    session.scene.default_pivot = args.pivot
    session.scene.default_smooth = args.smooth
    obs = session.eval(source, strict=args.strict)
    if not obs.ok:
        message = obs.error or "evaluation failed"
        print(f"ERR: {message}", file=sys.stderr)
        return session, obs, EXIT_INVARIANT if "SCULTA_INVARIANT" in message else EXIT_ERROR
    return session, obs, EXIT_OK


def _print_obs(obs, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obs.to_dict(), indent=2))
    else:
        print(obs.text)
        for warning in obs.warnings:
            print(f"WARN: {warning}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "eval"
    if command == "version":
        print(f"pysculta {__version__}")
        return EXIT_OK
    if command == "spec":
        topic = args.topic or args.topic_pos
        if topic:
            from .spec import get_spec_topic
            try:
                print(get_spec_topic(topic))
            except ValueError as exc:
                print(f"ERR: {exc}", file=sys.stderr)
                return EXIT_USAGE
        else:
            print(get_spec(args.dialect, args.gbnf))
        return EXIT_OK
    if command == "mcp":
        from .mcp_server import serve
        return serve(roots=args.root, log_path=args.log)

    if command == "eval":
        session, obs, code = _run_script(args)
        if code != EXIT_OK:
            return code
        _print_obs(obs, args.json)
        try:
            if args.out:
                # a bare word is a format, not a path -- `--out step` used to crash
                if Path(args.out).suffix:
                    path = session.export(args.out, scene=args.scene)
                    print(f"wrote {path}")
                else:
                    args.format = args.out
            if getattr(args, "out_dir", None):
                path = session.export_into(args.out_dir, fmt=args.format,
                                           scene=args.scene, size=args.size,
                                           view=args.view)
                print(f"wrote {path}")
            if args.render:
                path = session.export(args.render, scene=args.scene, size=args.size, view=args.view)
                print(f"wrote {path}")
            if args.draw:
                path = session.export(args.draw, scene=args.scene)
                print(f"wrote {path}")
        except PyscultaError as exc:
            print(f"ERR: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if args.critique:
            print(session.lint())
        return EXIT_OK

    if command == "lint":
        session, obs, code = _run_script(args)
        if code != EXIT_OK:
            return code
        text = session.lint()
        if args.json:
            print(json.dumps({"ok": obs.ok, "lint": text, "parts": obs.parts}, indent=2))
        else:
            print(text)
        return EXIT_OK

    if command == "render":
        session, obs, code = _run_script(args)
        if code != EXIT_OK:
            return code
        try:
            path = session.export(args.out, scene=args.scene, size=args.size, view=args.view)
        except (PyscultaError, ValueError) as exc:
            print(f"ERR: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(f"wrote {path}")
        return EXIT_OK

    if command == "draw":
        session, obs, code = _run_script(args)
        if code != EXIT_OK:
            return code
        try:
            path = session.export(args.out, scene=args.scene)
        except (PyscultaError, ValueError) as exc:
            print(f"ERR: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(f"wrote {path}")
        return EXIT_OK

    parser.print_help()
    return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
