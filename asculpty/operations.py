"""Continuous ring lofts and parallel-transport sweeps, with optional end caps."""
import math

import numpy as np

from .mesh import Mesh, unit_rows


def _finite_vector(value, size, name):
    v = np.asarray(value, dtype=np.float64)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return v


def sweep(points, radii, sides: int = 16, name: str = "sweep", caps: bool = True) -> Mesh:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("sweep requires at least two 3D points")
    if not np.isfinite(points).all() or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-7):
        raise ValueError("sweep points must be finite and distinct")
    if type(sides) is not int or not 3 <= sides <= 256:
        raise ValueError("sweep sides must be an integer in 3..256")
    r = np.asarray(radii, dtype=np.float64)
    if r.ndim == 0:
        r = np.repeat(r[None], len(points))
    if r.shape == (len(points),):
        r = np.column_stack((r, r))
    if r.shape != (len(points), 2) or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("sweep radii must be positive scalars or one x/z pair per ring")
    tangents = unit_rows(np.gradient(points, axis=0))
    axis = np.eye(3)[np.argmin(np.abs(tangents[0]))]
    normal = unit_rows(np.cross(tangents[0], axis))
    normals = []
    for i, tangent in enumerate(tangents):
        if i:
            previous = tangents[i - 1]
            v, c = np.cross(previous, tangent), np.dot(previous, tangent)
            s = np.linalg.norm(v)
            if s > 1e-10:
                k = v / s
                normal = normal * c + np.cross(k, normal) * s + k * np.dot(k, normal) * (1 - c)
            elif c < 0:
                normal = -normal
            normal = unit_rows(normal - tangent * np.dot(normal, tangent))
        normals.append(normal)
    normals = np.asarray(normals)
    binormals = unit_rows(np.cross(tangents, normals))
    angles = np.arange(sides) * (2 * np.pi / sides)
    rings = (points[:, None] + np.cos(angles)[None, :, None] * normals[:, None] * r[:, :1, None]
             + np.sin(angles)[None, :, None] * binormals[:, None] * r[:, 1:, None])
    mesh = _rings(rings, caps, name)
    # Transport frames have the opposite handedness to the lathe's X/Z rings.
    return mesh.replace(faces=mesh.faces[:, ::-1])


def _rings(rings: np.ndarray, caps: bool, name: str) -> Mesh:
    count, sides, _ = rings.shape
    indices = np.arange(count * sides).reshape(count, sides)
    a, b = indices[:-1], indices[1:]
    an, bn = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    faces = np.concatenate((np.stack((a, b, an), axis=-1).reshape(-1, 3),
                            np.stack((an, b, bn), axis=-1).reshape(-1, 3)))
    positions = rings.reshape(-1, 3)
    distances = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(rings.mean(axis=1), axis=0), axis=1))))
    v = distances / max(distances[-1], 1e-10)
    uv = np.empty((count, sides + 1, 2), np.float32)
    uv[:, :, 0] = np.arange(sides + 1)[None] / sides
    uv[:, :, 1] = v[:, None]
    corner_uv = np.stack((uv[:-1, :-1], uv[1:, :-1], uv[:-1, 1:],
                          uv[:-1, 1:], uv[1:, :-1], uv[1:, 1:]), axis=2).reshape(-1, 3, 2)
    if caps:
        centers = rings.mean(axis=1)[[0, -1]]
        ci = len(positions)
        positions = np.concatenate((positions, centers))
        bottom = np.column_stack((np.full(sides, ci), indices[0], np.roll(indices[0], -1)))
        top = np.column_stack((np.full(sides, ci + 1), np.roll(indices[-1], -1), indices[-1]))
        faces = np.concatenate((faces, bottom, top))
        cap_uv = []
        for ring in (rings[0], rings[-1]):
            rel = ring - ring.mean(axis=0)
            xy = (rel[:, [0, 2]] / max(float(np.abs(rel).max()), 1e-8) + 1) * 0.5
            center = np.array([0.5, 0.5])
            cap_uv.append(np.stack((np.broadcast_to(center, (sides, 2)), xy, np.roll(xy, -1, axis=0)), axis=1))
        corner_uv = np.concatenate((corner_uv, *cap_uv))
    return Mesh(positions, faces, corner_uv, name=name).clean()


def lathe(profile, segments: int = 24, name: str = "lathe", caps: bool = True) -> Mesh:
    """Profile entries: [height, radius] or [height, radius_x, radius_z], ascending height."""
    p = np.asarray(profile, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or len(p) < 2:
        raise ValueError("lathe requires at least two [height, radius] entries")
    if not np.isfinite(p).all() or np.any(p[:, 1:] <= 0) or np.any(np.diff(p[:, 0]) <= 0):
        raise ValueError("lathe heights must ascend and radii must be positive")
    if p.shape[1] == 2:
        p = np.column_stack((p, p[:, 1]))
    if type(segments) is not int or not 3 <= segments <= 256:
        raise ValueError("lathe segments must be an integer in 3..256")
    angles = np.arange(segments) * (2 * np.pi / segments)
    rings = np.stack((np.cos(angles)[None, :] * p[:, 1, None],
                      np.broadcast_to(p[:, 0, None], (len(p), segments)),
                      np.sin(angles)[None, :] * p[:, 2, None]), axis=-1)
    return _rings(rings, caps, name)


def rotation_matrix(degrees) -> np.ndarray:
    x, y, z = np.radians(_finite_vector(degrees, 3, "rotation"))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def transform(mesh: Mesh, translation=(0, 0, 0), rotation=(0, 0, 0), scale=1) -> Mesh:
    t = _finite_vector(translation, 3, "translation")
    s = np.asarray(scale, dtype=np.float64)
    if s.ndim == 0:
        s = np.repeat(s, 3)
    s = _finite_vector(s, 3, "scale")
    if np.any(s == 0):
        raise ValueError("scale cannot be zero")
    matrix = rotation_matrix(rotation) * s
    positions = mesh.positions.astype(np.float64) @ matrix.T + t
    faces = mesh.faces[:, ::-1] if np.linalg.det(matrix) < 0 else mesh.faces
    return mesh.replace(positions=positions, faces=faces)
