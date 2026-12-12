import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh

from asculpty.errors import SculptError
from asculpty.export import export
from asculpty.materials import Material
from asculpty.mesh import Skeleton
from asculpty.operations import lathe, sweep, transform
from asculpty.profiles import Budget, get_profile
from asculpty.simplify import simplify
from asculpty.surface import Field
from asculpty.validation import audit


def vase():
    return lathe([[0, .2], [.1, .28], [.4, .22], [.65, .12], [.75, .15]], 24, "Vase")


def skin_for(mesh):
    skeleton = Skeleton(("root", "tip"), (-1, 0), [[0, 0, 0], [0, .75, 0]])
    t = np.clip(mesh.positions[:, 1] / .75, 0, 1)
    joints = np.zeros((len(t), 4), dtype=int)
    joints[:, 1] = 1
    return skeleton, joints, np.column_stack((1 - t, t, np.zeros((len(t), 2))))


def assert_closed_scene(scene):
    combined = trimesh.util.concatenate(list(scene.geometry.values()))
    combined.merge_vertices(merge_tex=True, merge_norm=True)
    assert combined.is_watertight
    assert combined.volume > 0


def gltf(path):
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from('<4sII', data)
    assert (magic, version, length) == (b'glTF', 2, len(data))
    size = struct.unpack_from('<I', data, 12)[0]
    return json.loads(data[20:20 + size])


def test_lathe_closed_uv_and_real_export(tmp_path):
    mesh = vase()
    report = audit(mesh, get_profile('realtime').budget)
    assert report['ok'], report
    assert report['metrics']['components'] == 1
    assert mesh.uv.shape == (len(mesh.faces), 3, 2)
    path = export([mesh], [Material('Clay')], tmp_path / 'vase.obj')[0]
    loaded = trimesh.load(path, force='scene', process=False)
    assert_closed_scene(loaded)


def test_negative_scale_preserves_outward_winding():
    mesh = transform(vase(), scale=[-1, 1, 1], translation=[2, 0, 1])
    assert audit(mesh)['ok']
    assert np.allclose(mesh.bounds().mean(axis=0), [2, .375, 1])
    assert audit(transform(mesh, rotation=[10, 20, 30]))['ok']


def test_sweep_bent_path_is_closed():
    mesh = sweep([[0, 0, 0], [0, .3, 0], [.2, .5, 0], [.4, .5, 0]], [.1, .09, .07, .05], 12)
    assert audit(mesh)['ok']


def test_structural_failures_are_not_warnings():
    mesh = vase()
    assert not audit(mesh.replace(faces=mesh.faces[:30], uv=mesh.uv[:30]))['ok']
    assert not audit(mesh.replace(faces=mesh.faces[:, ::-1]))['ok']
    assert not audit(mesh.replace(faces=np.concatenate((mesh.faces, mesh.faces[:1])),
                                  uv=np.concatenate((mesh.uv, mesh.uv[:1]))))['ok']
    bad = mesh.positions.copy()
    bad[0, 0] = np.nan
    assert not audit(mesh.replace(positions=bad))['ok']
    assert not audit(mesh, Budget(triangles=10))['ok']


def test_clean_is_explicit_and_preserves_corner_uv():
    mesh = vase()
    duplicate = mesh.merged(mesh)
    cleaned = duplicate.clean()
    assert len(cleaned.faces) == len(mesh.faces)
    assert audit(cleaned)['ok']
    assert cleaned.uv.shape == (len(cleaned.faces), 3, 2)


def test_skinning_and_glb_roundtrip(tmp_path):
    mesh = vase()
    skeleton, joints, weights = skin_for(mesh)
    mesh = mesh.replace(joints=joints, weights=weights)
    reduced = simplify(mesh, 160, get_profile('realtime').budget, skeleton)
    assert audit(reduced, get_profile('realtime').budget, skeleton)['ok']
    assert len(reduced.faces) <= 160
    path = tmp_path / 'skin.glb'
    export([reduced], [Material('Clay')], path, skeleton)
    doc = gltf(path)
    assert len(doc['skins']) == 1
    assert len(doc['skins'][0]['joints']) == 2
    primitive = doc['meshes'][0]['primitives'][0]
    assert {'POSITION', 'NORMAL', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0'} <= primitive['attributes'].keys()
    scene = trimesh.load(path, force='scene')
    assert len(scene.geometry) == 1
    assert_closed_scene(scene)
    before = path.read_bytes()
    export([reduced], [Material('Clay')], path, skeleton)
    assert path.read_bytes() == before
    with pytest.raises(SculptError, match='OBJ'):
        export([reduced], [Material('Clay')], tmp_path / 'bad.obj', skeleton)


def test_obj_materials_and_determinism(tmp_path):
    mesh = vase()
    materials = [Material('Terracotta', '#bb6745'), Material('Glaze', '#367b79', roughness=.2)]
    mesh = mesh.replace(material_ids=(mesh.positions[mesh.faces].mean(axis=1)[:, 1] > .4).astype(np.int32))
    files = export([mesh], materials, tmp_path / 'vase.obj')
    assert len(files) == 2
    loaded = trimesh.load(files[0], force='scene', process=False)
    assert len(loaded.geometry) == 2
    assert_closed_scene(loaded)
    before = [p.read_bytes() for p in files]
    export([mesh], materials, files[0])
    assert before == [p.read_bytes() for p in files]


def test_sdf_union_and_clipping_guard():
    field = Field([-.5, -.5, -.5], [.5, .5, .5], 32)
    field.ellipsoid([-.15, 0, 0], [.3, .25, .25])
    field.capsule([0, 0, 0], [.35, .2, 0], .12, .1)
    mesh = field.to_mesh()
    report = audit(mesh)
    assert report['ok'], report
    assert report['metrics']['components'] == 1
    assert field.last_cleanup['removed_components'] == 1
    clipped = Field([-.1, -.1, -.1], [.1, .1, .1], 16)
    clipped.ellipsoid([0, 0, 0], [.2, .2, .2])
    with pytest.raises(SculptError) as error:
        clipped.to_mesh()
    assert error.value.code == 'CLIPPED_SURFACE'


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        lathe([[0, 1], [-1, 2]])
    with pytest.raises(ValueError):
        sweep([[0, 0, 0], [0, 0, 0]], .1)
    with pytest.raises(ValueError):
        Budget(triangles=True)
    with pytest.raises(ValueError):
        Material('bad', color='red')
    with pytest.raises(ValueError):
        transform(vase(), scale=0)


def test_embedded_png_and_path_safety(tmp_path):
    from PIL import Image
    Image.new('RGBA', (16, 16), (160, 80, 50, 255)).save(tmp_path / 'color.png')
    material = Material('Painted', texture='color.png')
    path = tmp_path / 'textured.glb'
    export([vase()], [material], path, texture_root=tmp_path, texture_limit=16)
    doc = gltf(path)
    assert doc['images'][0]['mimeType'] == 'image/png'
    assert 'baseColorTexture' in doc['materials'][0]['pbrMetallicRoughness']
    with pytest.raises(SculptError):
        export([vase()], [material], path, texture_root=tmp_path, texture_limit=8)
    with pytest.raises(SculptError):
        export([vase()], [Material('Bad', texture='../outside.png')], path, texture_root=tmp_path)
