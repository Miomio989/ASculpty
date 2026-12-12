from pathlib import Path

import numpy as np
import trimesh

from asculpty.character import generate_warden
from asculpty.export import export
from asculpty.profiles import Budget
from asculpty.renderer import contact_sheet
from asculpty.rig import deform
from asculpty.validation import audit


def test_wayfarer_budget_skin_and_pose(tmp_path):
    budget = Budget(triangles=4200, vertices=12000)
    asset = generate_warden({"resolution": 144, "seed": 3}, budget, "realtime")
    total = sum(len(m.faces) for m in asset.meshes)
    assert total <= budget.triangles
    assert len(asset.skeleton.names) <= budget.bones
    body = next(m for m in asset.meshes if m.name == "body")
    report = audit(body, None, asset.skeleton, require_single=True)
    assert report["ok"], report
    for mesh in asset.meshes:
        assert audit(mesh, None, asset.skeleton)["ok"], mesh.name
    posed = [deform(m, asset.skeleton, {"upper_arm.L": [0, 0, -25], "lower_arm.L": [-20, 0, 0]}) for m in asset.meshes]
    assert all(np.isfinite(m.positions).all() for m in posed)
    assert not np.allclose(posed[0].positions, asset.meshes[0].positions)
    path = tmp_path / "wayfarer.glb"
    export(asset.meshes, asset.materials, path, asset.skeleton, texture_root=tmp_path)
    scene = trimesh.load(path, force="scene")
    assert len(scene.geometry) >= 10
    contact_sheet(asset.meshes, asset.materials, Path(tmp_path / "sheet.png"), size=192, views=1)
    assert (tmp_path / "sheet.png").exists()
