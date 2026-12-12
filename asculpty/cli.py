"""Agent-first CLI: JSON stdout, stable error codes, no GUI and no interactive prompts."""
import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .errors import SculptError
from .export import export
from .painting import find_apainty, run_apainty
from .profiles import PROFILES
from .project_schema import recipe_schema
from .renderer import contact_sheet
from .rig import deform
from .scene import KINDS, Project, read_json, validate_compiled


def emit(value):
    print(json.dumps(value, indent=2, allow_nan=False))


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-p", "--project", default="asculpty.json", help="Persistent JSON project path")
    common.add_argument("--debug", action="store_true", help="Include Python tracebacks on unexpected failures")
    root = argparse.ArgumentParser(prog="asculpty", description="Deterministic 3D asset authoring for AI agents", parents=[common])
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", parents=[common], help="Create a versioned project")
    new.add_argument("path", nargs="?")
    new.add_argument("--preset", choices=["warden", "empty"], default="warden")
    new.add_argument("--mode", choices=["realtime", "cgi"], default="realtime")
    new.add_argument("--triangles", type=int)
    new.add_argument("--texture-size", type=int)
    new.add_argument("--force", action="store_true")
    add = sub.add_parser("add", parents=[common])
    add.add_argument("kind", choices=KINDS)
    add.add_argument("--name", required=True)
    add.add_argument("--options", default="{}", help="Inline generator JSON")
    add.add_argument("--file", help="Generator options JSON file")
    add.add_argument("--material", default="Clay")
    transform = sub.add_parser("transform", parents=[common])
    transform.add_argument("name")
    for name in ("translation", "rotation", "scale"):
        transform.add_argument("--" + name, nargs=3, type=float)
    remove = sub.add_parser("remove", parents=[common])
    remove.add_argument("name")
    rename = sub.add_parser("rename", parents=[common])
    rename.add_argument("name")
    rename.add_argument("to")
    material = sub.add_parser("material", parents=[common])
    material.add_argument("name")
    material.add_argument("--color")
    material.add_argument("--metallic", type=float)
    material.add_argument("--roughness", type=float)
    material.add_argument("--texture")
    for name in ("list", "doctor"):
        sub.add_parser(name, parents=[common])
    inspect = sub.add_parser("inspect", parents=[common])
    inspect.add_argument("--mesh", action="store_true")
    validate = sub.add_parser("validate", parents=[common])
    validate.add_argument("--out")
    validate.add_argument("--single-body", action="store_true")
    build = sub.add_parser("build", parents=[common])
    build.add_argument("--out")
    build.add_argument("--preview", action="store_true")
    build.add_argument("--force", action="store_true")
    output = sub.add_parser("export", parents=[common])
    output.add_argument("--out", required=True)
    output.add_argument("--force", action="store_true")
    render = sub.add_parser("render", parents=[common])
    render.add_argument("--out")
    render.add_argument("--size", type=int, default=384)
    render.add_argument("--views", type=int, choices=[1, 4, 6], default=6)
    render.add_argument("--wireframe", action="store_true")
    render.add_argument("--clay", action="store_true")
    render.add_argument("--pose", help="JSON {joint_name: [rx, ry, rz]} diagnostic pose")
    render.add_argument("--force", action="store_true")
    batch = sub.add_parser("run", parents=[common])
    batch.add_argument("script")
    schema = sub.add_parser("schema", parents=[common])
    schema.add_argument("--commands", action="store_true")
    session = sub.add_parser("session", help="Interactive sculpting session: `asculpty session help` (docs/SESSION.md)", add_help=False)
    session.add_argument("rest", nargs=argparse.REMAINDER)
    paint = sub.add_parser("paint", parents=[common])
    paint.add_argument("--script", required=True)
    paint.add_argument("--material", required=True)
    paint.add_argument("--size", type=int, default=512)
    paint.add_argument("--apainty")
    paint.add_argument("--force", action="store_true")
    return root


def _json_options(text):
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise SculptError("INVALID_JSON", str(exc)) from None
    if not isinstance(value, dict):
        raise SculptError("INVALID_OPTIONS", "Generator options must be a JSON object")
    return value


def _overwrite(path, force):
    if Path(path).exists() and not force:
        raise SculptError("OUTPUT_EXISTS", f"{path} already exists", "Pass --force to replace it")


def execute(args):
    command = args.command
    if command == "schema":
        emit({"ok": True, "schema": recipe_schema(), "profiles": {k: p.as_dict() for k, p in PROFILES.items()}})
        return 0
    if command == "new":
        project = Project.new(Path(args.path or args.project), args.mode, args.preset, args.triangles, args.texture_size)
        project.save(args.force)
        emit({"ok": True, "project": str(project.path), "mode": args.mode, "objects": len(project.data["objects"])})
        return 0
    if getattr(args, "path", None):
        args.project = args.path
    project = Project.load(Path(args.project))
    if command == "doctor":
        binary = find_apainty()
        emit({"ok": True, "version": __version__, "python": sys.version.split()[0],
              "project_exists": project.path.exists(), "apainty": str(binary) if binary else None,
              "renderer": "CPU diagnostic rasterizer; no GPU required",
              "limits": ["No automatic artistic-quality certification", "One character skeleton per project", "GLB/OBJ export; no native Blender project"]})
        return 0
    if command == "list":
        emit({"ok": True, "name": project.data["name"], "mode": project.data["mode"], "budget": project.data["budget"], "objects": project.data["objects"]})
        return 0
    if command in ("add", "transform", "remove", "rename", "material"):
        if command == "add":
            options = _json_options(Path(args.file).read_text() if args.file else args.options)
            project.apply({"op": "add", "kind": args.kind, "name": args.name, "options": options, "material": args.material})
        elif command == "transform":
            values = {k: getattr(args, k) for k in ("translation", "rotation", "scale") if getattr(args, k) is not None}
            project.apply({"op": "transform", "name": args.name, "values": values})
        elif command == "material":
            values = {k: getattr(args, k) for k in ("color", "metallic", "roughness", "texture") if getattr(args, k) is not None}
            project.apply({"op": "material", "name": args.name, "values": values})
        else:
            project.apply({"op": command, **({"name": args.name, "to": args.to} if command == "rename" else {"name": args.name})})
        project.save(force=True)
        emit({"ok": True, "project": str(project.path), "objects": len(project.data["objects"])})
        return 0
    if command == "run":
        count = project.run(Path(args.script))
        emit({"ok": True, "applied": count, "atomic": True, "project": str(project.path)})
        return 0
    if command == "paint":
        emit({"ok": True, **run_apainty(project, Path(args.script), args.material, args.size, args.apainty, args.force)})
        return 0
    if command == "inspect" and not args.mesh:
        emit({"ok": True, "project": project.data, "compiled": False})
        return 0
    asset = project.compile()
    report = validate_compiled(asset, project.budget, getattr(args, "single_body", False))
    if command in ("validate", "inspect"):
        if getattr(args, "out", None):
            from .export import atomic_bytes
            atomic_bytes(Path(args.out), (json.dumps(report, indent=2) + "\n").encode())
        emit(report)
        return 0 if report["ok"] else 2
    if not report["ok"]:
        codes = list(dict.fromkeys(error["code"] for error in report["errors"] + [e for m in report["meshes"] for e in m["errors"]]))
        raise SculptError("VALIDATION_FAILED", f"Asset failed structural gates: {', '.join(codes)}", "Run asculpty validate for the full report; invalid assets are not exported")
    if command == "build":
        directory = Path(args.out or project.path.parent / "build")
        files = [directory / "asset.glb", directory / "report.json"]
        if args.preview:
            files.append(directory / "preview.png")
        for path in files:
            _overwrite(path, args.force)
        written = export(asset.meshes, asset.materials, files[0], asset.skeleton, project.data["mode"], project.path.parent, project.budget.texture_size)
        from .export import atomic_bytes
        atomic_bytes(files[1], (json.dumps(report, indent=2) + "\n").encode())
        if args.preview:
            contact_sheet(asset.meshes, asset.materials, files[2])
        emit({"ok": True, "files": [str(p) for p in written + files[1:]], "metrics": report["metrics"], "review_required": report["review_required"]})
        return 0
    if command == "export":
        _overwrite(args.out, args.force)
        written = export(asset.meshes, asset.materials, Path(args.out), asset.skeleton, project.data["mode"], project.path.parent, project.budget.texture_size)
        emit({"ok": True, "files": [str(p) for p in written], "metrics": report["metrics"]})
        return 0
    if command == "render":
        output = Path(args.out or project.path.parent / "build" / "preview.png")
        _overwrite(output, args.force)
        meshes = asset.meshes
        if args.pose:
            rotations = read_json(Path(args.pose))
            if not isinstance(rotations, dict):
                raise SculptError("INVALID_POSE", "Pose file must map joint names to Euler angles")
            meshes = [deform(mesh, asset.skeleton, rotations) if asset.skeleton else mesh for mesh in meshes]
        contact_sheet(meshes, asset.materials, output, args.size, args.wireframe, args.clay, args.views)
        emit({"ok": True, "file": str(output), "views": args.views, "posed": bool(args.pose), "renderer": "CPU diagnostic; not a final quality render"})
        return 0
    raise SculptError("UNKNOWN_COMMAND", command)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "session":                      # interactive sculpting session (see docs/SESSION.md)
        from .session import main as session_main
        return session_main(raw[1:])
    args = parser().parse_args(raw)
    try:
        return execute(args)
    except SculptError as exc:
        print(json.dumps(exc.as_dict()), file=sys.stderr)
        if args.debug:
            import traceback
            traceback.print_exc(file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": {"code": "INVALID_INPUT", "message": str(exc)}}), file=sys.stderr)
        if args.debug or os.environ.get("ASCULPTY_DEBUG"):
            import traceback
            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())