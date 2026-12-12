import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(tmp_path, *args, expect=0):
    paths = [str(ROOT), str(ROOT / ".pydeps")]
    paths += [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    result = subprocess.run([sys.executable, "-m", "asculpty.cli", *args], cwd=tmp_path,
                            capture_output=True, text=True, env=env, timeout=120)
    assert result.returncode == expect, result.stderr
    return result


def test_cli_empty_project_build_and_export(tmp_path):
    run_cli(tmp_path, "new", "p.json", "--preset", "empty")
    run_cli(tmp_path, "add", "lathe", "--name", "vase", "-p", "p.json",
            "--options", json.dumps({"profile": [[0, .2], [.4, .25], [.75, .15]], "segments": 20}))
    run_cli(tmp_path, "validate", "-p", "p.json")
    run_cli(tmp_path, "build", "-p", "p.json", "--out", "build", "--force")
    assert (tmp_path / "build" / "asset.glb").exists()
    run_cli(tmp_path, "export", "-p", "p.json", "--out", "vase.obj", "--force")
    assert (tmp_path / "vase.obj").exists() and (tmp_path / "vase.mtl").exists()


def test_overwrite_guard_and_schema(tmp_path):
    run_cli(tmp_path, "new", "p.json", "--preset", "empty")
    result = run_cli(tmp_path, "new", "p.json", "--preset", "empty", expect=2)
    assert "OUTPUT_EXISTS" in result.stderr
    schema = json.loads(run_cli(tmp_path, "schema").stdout)
    assert schema["schema"]["properties"]["mode"]["enum"] == ["realtime", "cgi"]


def test_batch_is_atomic_on_failure(tmp_path):
    run_cli(tmp_path, "new", "p.json", "--preset", "empty")
    before = (tmp_path / "p.json").read_text()
    batch = {"operations": [{"op": "add", "name": "ok", "kind": "box", "options": {}},
                            {"op": "not_a_real_op"}]}
    (tmp_path / "batch.json").write_text(json.dumps(batch))
    result = run_cli(tmp_path, "run", "batch.json", "-p", "p.json", expect=2)
    assert "UNKNOWN_OPERATION" in result.stderr
    assert (tmp_path / "p.json").read_text() == before


def test_validation_failure_blocks_export(tmp_path):
    run_cli(tmp_path, "new", "p.json", "--preset", "empty", "--triangles", "10")
    run_cli(tmp_path, "add", "lathe", "--name", "vase", "-p", "p.json",
            "--options", json.dumps({"profile": [[0, .2], [.4, .25], [.75, .15]], "segments": 24}))
    result = run_cli(tmp_path, "export", "-p", "p.json", "--out", "bad.glb", expect=2)
    assert "VALIDATION_FAILED" in result.stderr
    assert not (tmp_path / "bad.glb").exists()


def test_missing_apainty_is_clean_error(tmp_path):
    run_cli(tmp_path, "new", "p.json", "--preset", "empty")
    result = run_cli(tmp_path, "paint", "--script", "x.apt", "--material", "Clay",
                     "--apainty", str(tmp_path / "missing.js"), "-p", "p.json", expect=2)
    assert "APAINTY_NOT_FOUND" in result.stderr
