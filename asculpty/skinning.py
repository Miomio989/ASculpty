"""Rigging: topology-aware auto-skinning, forward-kinematic posing with linear blend skinning, pose presets.

Skeleton joints are rest-pose positions (core `Skeleton`). Pose rotations are Euler degrees (X then Y then Z) applied about
the joint, expressed in the REST-pose world axes: -X = character's left, +Y up, -Z forward (repo convention).
Example: `pose forearm.L rot=110,0,0` bends the left elbow so the forearm swings forward.
"""
import numpy as np
from scipy.sparse import csr_matrix, diags

from .operations import rotation_matrix
from .tools import adjacency


def point_segment_distance(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-14), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def bone_segments(skel):
    """Bone i runs from joint i to the mean of its children (or a short stub along the parent direction)."""
    n = len(skel.names)
    ends = []
    for i in range(n):
        kids = [j for j in range(n) if skel.parents[j] == i]
        if kids:
            ends.append(np.mean([skel.positions[j] for j in kids], axis=0))
        else:
            p = skel.parents[i]
            d = skel.positions[i] - skel.positions[p] if p >= 0 else np.array([0, 0.1, 0])
            ends.append(skel.positions[i] + d / max(np.linalg.norm(d), 1e-9) * 0.05)
    return np.array(ends)


def auto_skin(mesh, skel, slot_bone=None, slots=None, iters=14, alpha=0.65, limit=4, min_weight=0.015):
    """Initial weights come from region->bone assignments (or nearest bone), then are diffused along mesh edges.

    Diffusion works on the surface graph, so a left arm never picks up weight from the torso it merely passes near and the
    blend width at joints follows the real vertex spacing. Returns (joints (n,4) uint16, weights (n,4) float32).
    """
    n, nb = len(mesh.positions), len(skel.names)
    P = mesh.positions.astype(np.float64)
    idx = {name: i for i, name in enumerate(skel.names)}
    W = np.zeros((n, nb))
    ends = bone_segments(skel)
    if slot_bone and slots is not None and mesh.material_ids is not None:
        face_bone = np.array([idx.get(slot_bone.get(s, ""), -1) for s in slots])[mesh.material_ids]
        votes = np.zeros((n, nb + 1))
        for k in range(3):
            np.add.at(votes, (mesh.faces[:, k], np.where(face_bone >= 0, face_bone, nb)), 1)
        has = votes[:, :nb].sum(axis=1) > 0
        W[has, votes[has, :nb].argmax(axis=1)] = 1
    else:
        has = np.zeros(n, bool)
    if (~has).any():                                     # unmapped vertices: nearest bone segment
        D = np.stack([point_segment_distance(P[~has], skel.positions[i], ends[i]) for i in range(nb)], axis=1)
        W[np.flatnonzero(~has), D.argmin(axis=1)] = 1
    A = adjacency(mesh)
    deg = np.asarray(A.sum(axis=1)).ravel()
    S = diags(1 / np.maximum(deg, 1)) @ A
    for _ in range(iters):
        W = (1 - alpha) * W + alpha * (S @ W)
    order = np.argsort(-W, axis=1)[:, :limit]
    w = np.take_along_axis(W, order, axis=1)
    w[w < min_weight] = 0
    s = w.sum(axis=1, keepdims=True)
    w = np.where(s > 0, w / np.maximum(s, 1e-12), np.eye(limit)[0][None, :])
    joints = np.where(w > 0, order, 0).astype(np.uint16)
    return joints, w.astype(np.float32)


def pose_transforms(skel, pose):
    """World-space deformation matrices D_b (rest -> posed). pose: {bone: [rx,ry,rz] degrees | {'rot':[..], 'loc':[..]}}."""
    n = len(skel.names)
    idx = {name: i for i, name in enumerate(skel.names)}
    D = [None] * n
    for i in range(n):                                   # parents precede children in all our skeletons; fall back to a sort
        pass
    order = _topological(skel.parents)
    for i in order:
        p = skel.parents[i]
        entry = pose.get(skel.names[i])
        rot, loc = (entry.get("rot", [0, 0, 0]), entry.get("loc", [0, 0, 0])) if isinstance(entry, dict) else (entry or [0, 0, 0], [0, 0, 0])
        M = np.eye(4)
        M[:3, :3] = rotation_matrix(rot)
        c = skel.positions[i]
        M[:3, 3] = c - M[:3, :3] @ c + np.asarray(loc, float)
        D[i] = M if p < 0 else D[p] @ M
    return np.array(D), idx


def _topological(parents):
    done, order = set(), []
    while len(order) < len(parents):
        for i, p in enumerate(parents):
            if i not in done and (p < 0 or p in done):
                done.add(i)
                order.append(i)
    return order


def skin_positions(mesh, skel, pose):
    """Linear-blend-skinned positions of a skinned mesh in the given pose."""
    D, _ = pose_transforms(skel, pose)
    P = np.c_[mesh.positions.astype(np.float64), np.ones(len(mesh.positions))]
    out = np.zeros((len(P), 3))
    for k in range(4):
        w = mesh.weights[:, k].astype(np.float64)
        if not w.any():
            continue
        out += w[:, None] * np.einsum("nij,nj->ni", D[mesh.joints[:, k].astype(int)], P)[:, :3]
    return out


def rigid_positions(positions, skel, bone, pose):
    D, idx = pose_transforms(skel, pose)
    P = np.c_[positions, np.ones(len(positions))]
    return (P @ D[idx[bone]].T)[:, :3]


# Stress poses used by `view poses`: they expose candy-wrapper twists, collapsing elbows/knees/shoulders and bad weights.
POSES = {
    "rest": {},
    "arms_up": {"upper_arm.L": [0, 0, 130], "upper_arm.R": [0, 0, -130]},
    "reach": {"upper_arm.L": [-80, 0, 40], "upper_arm.R": [-80, 0, -40], "forearm.L": [-30, 0, 0], "forearm.R": [-30, 0, 0]},
    "elbows": {"forearm.L": [-110, 0, 0], "forearm.R": [-110, 0, 0]},
    "squat": {"thigh.L": [-85, 0, 0], "thigh.R": [-85, 0, 0], "shin.L": [95, 0, 0], "shin.R": [95, 0, 0], "spine": [20, 0, 0],
              "hips": {"rot": [0, 0, 0], "loc": [0, -0.35, 0.0]}},
    "stride": {"thigh.L": [-40, 0, 0], "thigh.R": [25, 0, 0], "shin.L": [10, 0, 0], "shin.R": [40, 0, 0], "upper_arm.L": [30, 0, 0], "upper_arm.R": [-30, 0, 0]},
    "twist": {"spine": [0, 35, 0], "chest": [0, 25, 0], "neck": [0, 20, 0], "head": [0, 25, 0], "hips": [0, -15, 0]},
    "bow": {"spine": [35, 0, 0], "chest": [25, 0, 0], "neck": [-15, 0, 0]},
}


def _flip(pose):
    """Presets were authored facing +Z; conjugating by a 180 degree Y turn negates the X and Z rotation components."""
    f = lambda v: [-v[0], v[1], -v[2]]
    return {b: (f(v) if isinstance(v, list) else {"rot": f(v["rot"]), "loc": f(v["loc"])}) for b, v in pose.items()}


POSES = {k: _flip(v) for k, v in POSES.items()}
