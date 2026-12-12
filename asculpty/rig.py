"""Linear blend skinning for diagnostic poses; not a substitute for animation review."""
import numpy as np

from .errors import SculptError
from .mesh import Mesh, Skeleton
from .operations import rotation_matrix


def pose_skeleton(skeleton: Skeleton, rotations: dict) -> tuple[np.ndarray, np.ndarray]:
    index = {name: i for i, name in enumerate(skeleton.names)}
    unknown = set(rotations) - set(index)
    if unknown:
        raise SculptError("UNKNOWN_JOINT", f"Unknown joints: {', '.join(sorted(unknown))}")
    angles = {}
    for name, value in rotations.items():
        angle = np.asarray(value, dtype=float)
        if angle.shape != (3,) or not np.isfinite(angle).all() or np.any(np.abs(angle) > 360):
            raise SculptError("INVALID_POSE", f"{name}: use three finite Euler angles in degrees (-360..360)")
        angles[index[name]] = rotation_matrix(angle)
    local = skeleton.local_positions()
    matrices = [np.eye(4) for _ in skeleton.names]
    for i, parent in enumerate(skeleton.parents):
        transform = np.eye(4)
        transform[:3, :3] = angles.get(i, np.eye(3))
        transform[:3, 3] = local[i]
        matrices[i] = (matrices[parent] @ transform) if parent >= 0 else transform
    return np.array([m[:3, :3] for m in matrices]), np.array([m[:3, 3] for m in matrices])


def deform(mesh: Mesh, skeleton: Skeleton, rotations: dict) -> Mesh:
    if mesh.weights is None or mesh.joints is None:
        return mesh
    matrices, positions = pose_skeleton(skeleton, rotations)
    p = mesh.positions.astype(np.float64)
    result = np.zeros_like(p)
    for slot in range(4):
        joint = mesh.joints[:, slot].astype(int)
        if np.any(joint >= len(skeleton.names)):
            raise SculptError("INVALID_JOINT_INDEX", "Pose references a missing joint")
        transformed = np.einsum("vij,vj->vi", matrices[joint], p - skeleton.positions[joint]) + positions[joint]
        result += transformed * mesh.weights[:, slot, None]
    if not np.isfinite(result).all():
        raise SculptError("INVALID_DEFORMATION", "Pose produced nonfinite positions")
    return mesh.replace(positions=result)
