"""APainty 0.4.x CLI adapter. No vendored copy, no shell interpolation, no invented API."""
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from .errors import SculptError


def find_apainty(explicit=None):
    value = explicit or os.environ.get("APAINTY_BIN") or shutil.which("apainty")
    if not value:
        return None
    path = Path(value).resolve()
    if not path.is_file():
        raise SculptError("APAINTY_NOT_FOUND", f"APainty executable not found: {path}")
    return path


def run_apainty(project, script: Path, material: str, size: int, executable=None, force=False):
    binary = find_apainty(executable)
    if binary is None:
        raise SculptError("APAINTY_NOT_FOUND", "Install APainty and pass --apainty /path/to/bin/apainty.js or set APAINTY_BIN", "https://github.com/Miomio989/APainty")
    if type(size) is not int or not 16 <= size <= project.budget.texture_size:
        raise SculptError("INVALID_TEXTURE_SIZE", f"Square texture size must be 16..{project.budget.texture_size}")
    if material not in {m.name for m in project.compile().materials}:
        raise SculptError("MATERIAL_NOT_FOUND", f"No material named {material}")
    script = Path(script)
    if not script.is_absolute():
        script = project.path.parent / script
    script = script.resolve()
    if not script.is_relative_to(project.path.parent):
        raise SculptError("UNSAFE_SCRIPT_PATH", "Keep paint scripts inside the project directory for reproducibility")
    output = project.path.parent / "textures" / f"{material}.png"
    work = project.path.parent / ".apainty" / material
    if (output.exists() or (work / "doc.json").exists()) and not force:
        raise SculptError("OUTPUT_EXISTS", "Painting output or APainty project already exists", "Use --force to replace this material's painting")
    command = ["node", str(binary)] if binary.suffix == ".js" else [str(binary)]
    env = {**os.environ, "APAINTY_PROJECT": str(work)}
    commands = [["new", f"{size}x{size}", "bg=none", f"name={material}", "force=1"],
                ["run", str(script)], ["export", str(output)]]
    logs = []
    for arguments in commands:
        try:
            result = subprocess.run(command + arguments, cwd=project.path.parent, env=env,
                                    capture_output=True, text=True, timeout=120, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SculptError("APAINTY_FAILED", str(exc)) from None
        logs.append({"command": arguments, "exit_code": result.returncode, "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]})
        if result.returncode:
            raise SculptError("APAINTY_FAILED", f"APainty {arguments[0]} failed: {result.stderr[-1200:]}", "The material assignment was not changed")
    try:
        with Image.open(output) as image:
            if image.size != (size, size) or image.format != "PNG":
                raise ValueError("APainty returned unexpected texture dimensions or format")
            image.load()
    except (OSError, ValueError) as exc:
        raise SculptError("INVALID_TEXTURE", str(exc)) from None
    project.apply({"op": "material", "name": material, "values": {"texture": output.relative_to(project.path.parent).as_posix()}})
    project.save(force=True)
    return {"material": material, "texture": str(output), "size": [size, size], "commands": logs}
