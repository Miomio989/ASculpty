"""Interactive sculpting session (`asculpty session ...`): batch scripts, persistent undo/redo, per-command transactions.

Complements the declarative recipe CLI in `asculpty.cli`: here an agent sculpts step by step, looks at renders, and adjusts.
A failed command leaves no partial change."""
import json
import os
import sys
from pathlib import Path

from . import __version__
from .args import Args, fail, split_script
from .ctx import Ctx
from .errors import SculptError
from .project import Project, Scene, budget_for

REGISTRY = {}


def command(name, undo=True, special=False):
    def deco(fn):
        REGISTRY[name] = {"run": fn, "undo": undo, "special": special}
        return fn
    return deco


def _load_commands():
    from . import cmds_creature, cmds_garment, cmds_hair, cmds_pipe, cmds_scene  # noqa: F401  (registration side effects)


def error_text(e):
    if isinstance(e, SculptError):
        parts = [str(e)]
        hint = getattr(e, "hint", None) or (e.args[2] if len(e.args) > 2 else None)
        return parts[0] + (f"  hint: {hint}" if hint and hint not in parts[0] else "")
    return str(e)


def create_project(directory, a):
    s = Scene()
    s.name = a.str("name", Path(directory).resolve().parent.name or "untitled")
    mode = a.enum("mode", ("realtime", "cgi"), "realtime")
    tier = a.str("tier")
    s.mode, s.seed = mode, a.int("seed", 1)
    s.budget = budget_for(mode, tier, a.int("tris"), a.int("tex"))
    force = a.bool("force", False)
    a.check_unused()
    Project.create(directory, s, force)
    return Project.open(directory), (f"new project '{s.name}' mode={mode} budget={s.budget['triangles']} tris, textures<={s.budget['texture_size']}px "
                                      "(metres, Y up, -Z forward: characters face -Z, their left side is -X)")


def run_commands(project, cmds, keep_going=False, atomic=False):
    out, failed = [], False
    start = json.dumps(project.scene.to_meta())
    undo_len = len(project.state["undo"])
    for tokens in cmds:
        a = Args(tokens)
        entry = REGISTRY.get(a.name)
        if entry is None:
            import difflib
            near = difflib.get_close_matches(a.name, REGISTRY, 1)
            out.append(f"error: unknown command '{a.name}'" + (f" (did you mean '{near[0]}'?)" if near else "") + ". Try: help")
            failed = True
            if keep_going:
                continue
            break
        before = json.dumps(project.scene.to_meta())
        try:
            if entry["special"]:
                _special(project, a, out)
                a.check_unused()
                continue
            ctx = Ctx(project, out)
            entry["run"](ctx, a)
            a.check_unused()
            project.seal()
            after = json.dumps(project.scene.to_meta())
            if after != before:
                if entry["undo"]:
                    project.push_undo(" ".join(tokens)[:100], json.loads(before))
                project.state["cur"] = json.loads(after)
        except (SculptError, ValueError) as e:      # core validators raise ValueError for bad geometry input
            project.restore(json.loads(before))
            out.append(f"error: {error_text(e)}")
            failed = True
            if atomic:
                project.restore(json.loads(start))
                del project.state["undo"][undo_len:]
                out.append("(--atomic: whole batch rolled back)")
                break
            if not keep_going:
                break
    return out, failed


def _special(project, a, out):
    if a.name == "history":
        out.append("\n".join(f"{i + 1}. {e['label']}" for i, e in enumerate(project.state["undo"])) or "(no history)")
        out.append(f"redo available: {len(project.state['redo'])}")
        return
    n = int(a.pos[0]) if a.pos else a.int("n", 1)
    done = project.undo(n) if a.name == "undo" else project.redo(n)
    out.append(f"{a.name}: {done} step(s)" + ("" if done else f" (nothing to {a.name})"))


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    directory, keep_going, atomic, script = os.environ.get("ASCULPTY_SESSION", ".asculpty-session"), False, False, None
    while args and args[0].startswith("-") and len(args[0]) > 1:
        f = args.pop(0)
        if f == "-p":
            directory = args.pop(0)
        elif f == "-k":
            keep_going = True
        elif f == "--atomic":
            atomic = True
        elif f == "-c":
            script = args.pop(0) if args else ""
        elif f in ("-h", "--help"):
            args.insert(0, "help")
        elif f in ("-v", "--version"):
            print(__version__)
            return 0
        else:
            print(f"unknown flag {f}", file=sys.stderr)
            return 1
    _load_commands()
    try:
        if script is not None:
            cmds = split_script(script)
        elif args and args[0] == "run":
            if len(args) < 2:
                fail("run FILE|-")
            cmds = split_script(sys.stdin.read() if args[1] == "-" else Path(args[1]).read_text())
        else:
            cmds = [args] if args else [["help"]]
        out = []
        if cmds and cmds[0] and cmds[0][0].lower() == "new":
            project, msg = create_project(directory, Args(cmds.pop(0)))
            out.append(msg)
        elif cmds and cmds[0] and cmds[0][0].lower() == "help" and not Project.exists(directory):
            from .project import Project as P
            project = P(directory)
            project.scene, project.state = Scene(), {"undo": [], "redo": [], "cur": Scene().to_meta()}
        else:
            project = Project.open(directory)
        lines, failed = run_commands(project, cmds, keep_going, atomic)
        out.extend(lines)
        if Project.exists(directory) or project.state.get("v"):
            project.save()
        if out:
            print("\n".join(out))
        return 1 if failed else 0
    except SculptError as e:
        print(f"error: {error_text(e)}", file=sys.stderr)
        return 1
