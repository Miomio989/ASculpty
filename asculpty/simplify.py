"""Budget enforcement with conservative attribute transfer and post-collapse validation."""
import fast_simplification
import numpy as np
from scipy.spatial import cKDTree

from .errors import SculptError
from .mesh import Mesh, Skeleton
from .validation import audit


def simplify(mesh: Mesh, target: int, budget=None, skeleton: Skeleton | None = None) -> Mesh:
    if type(target) is not int or target < 4:
        raise ValueError("Simplification target must be an integer of at least four triangles")
    if len(mesh.faces) <= target:
        return mesh
    source = mesh.clean()
    points, faces = fast_simplification.simplify(source.positions.astype(np.float64),
                                                source.faces.astype(np.int64), target_count=target, agg=6)
    result = Mesh(points, faces, name=mesh.name).clean()
    report = audit(result)
    if not report["ok"]:
        raise SculptError("SIMPLIFICATION_FAILED", "Edge collapse changed surface validity",
                          "Increase the triangle budget or simplify the source; unsafe output was not exported")
    centers = source.positions[source.faces].mean(axis=1)
    tree = cKDTree(centers)
    _, nearest = tree.query(result.positions, workers=-1)
    triangles = source.positions[source.faces[nearest]]
    changes = {}
    if source.material_ids is not None:        # per FACE: nearest source face to each result face centre
        _, face_nearest = tree.query(result.positions[result.faces].mean(axis=1), workers=-1)
        changes["material_ids"] = source.material_ids[face_nearest]
    if source.uv is not None:
        uv = _barycentric(result.positions, triangles)
        vertex_uv = np.einsum("fci,fc->fi", source.uv[nearest], uv).astype(np.float32)
        changes["uv"] = vertex_uv[result.faces]
        # Keep cylindrical seam crossings in a consistent local coordinate frame.
        spread = changes["uv"][:, :, 0].max(axis=1) - changes["uv"][:, :, 0].min(axis=1)
        seam = spread > 0.5
        changes["uv"][seam, :, 0] -= (changes["uv"][seam, :, 0] > 0.5).astype(np.float32)
        changes["uv"] = np.clip(changes["uv"], 0, 1)
    if source.weights is not None:
        bary = _barycentric(result.positions, triangles)
        influence_count = int(source.joints.max()) + 1
        weights = np.zeros((len(result.positions), 4), np.float32)
        joints = np.zeros((len(result.positions), 4), np.uint16)
        for i, triangle in enumerate(source.faces[nearest]):
            accumulated = np.zeros(influence_count, np.float64)
            np.add.at(accumulated, source.joints[triangle].ravel(),
                      (source.weights[triangle] * bary[i, :, None]).ravel())
            selected = np.argsort(accumulated, kind="stable")[-4:][::-1]
            joints[i, :len(selected)] = selected
            weights[i, :len(selected)] = accumulated[selected]
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        changes.update(weights=weights, joints=joints)
    result = result.replace(**changes)
    if budget:
        check = audit(result, budget, skeleton)
        if not check["ok"]:
            raise SculptError("BUDGET_EXCEEDED", "Simplified asset does not fit the export-vertex budget",
                              "Lower the triangle target to leave room for UV and material seams")
    return result


def _barycentric(points, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v0, v1, v2 = b - a, c - a, points - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return np.clip(np.stack((1 - v - w, v, w), axis=1), 0, 1)
