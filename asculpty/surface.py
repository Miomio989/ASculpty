"""Sampled signed-distance sculpting. Smooth unions create continuous surfaces, not glued parts."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

from .errors import SculptError
from .mesh import Mesh


def smooth_min(a, b, radius: float):
    if radius <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / radius, 0, 1)
    return b * (1 - h) + a * h - radius * h * (1 - h)


@dataclass
class Field:
    low: np.ndarray
    high: np.ndarray
    resolution: int = 96
    values: np.ndarray | None = None

    def __post_init__(self):
        self.low = np.asarray(self.low, dtype=np.float64)
        self.high = np.asarray(self.high, dtype=np.float64)
        if self.low.shape != (3,) or self.high.shape != (3,) or np.any(self.high <= self.low):
            raise ValueError("Field bounds must be two distinct finite 3D points")
        if not np.isfinite(self.low).all() or not np.isfinite(self.high).all():
            raise ValueError("Field bounds must be finite")
        if type(self.resolution) is not int or not 16 <= self.resolution <= 320:
            raise ValueError("Field resolution must be an integer in 16..320")
        extent = self.high - self.low
        self.shape = tuple(np.maximum(8, np.ceil(extent / extent.max() * self.resolution).astype(int) + 1))
        self.spacing = extent / (np.asarray(self.shape) - 1)
        self.axes = [np.linspace(lo, hi, n) for lo, hi, n in zip(self.low, self.high, self.shape, strict=False)]
        if self.values is None:
            self.values = np.full(self.shape, 1e3, dtype=np.float32)
        self.operations = 0
        self.last_cleanup = {"removed_components": 0, "removed_volume_m3": 0.0}

    def xyz(self):
        return np.meshgrid(*self.axes, indexing="ij")

    def union(self, distance, blend: float = 0):
        self.values = smooth_min(self.values, distance, blend).astype(np.float32)
        self.operations += 1
        return self

    def ellipsoid(self, center, radius, blend=0.0):
        x, y, z = self.xyz()
        c, r = np.asarray(center), np.asarray(radius)
        if r.shape != (3,) or np.any(r <= 0):
            raise ValueError("Ellipsoid radii must be three positive numbers")
        q = np.sqrt(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2)
        # Conservative scaled sphere distance: safe sphere tracing / narrow-band ordering.
        return self.union((q - 1) * min(r), blend)

    def capsule(self, a, b, radius, blend=0.0, end_radius=None):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ab = b - a
        length2 = float(ab @ ab)
        if length2 < 1e-14:
            return self.ellipsoid(a, [radius] * 3, blend)
        x, y, z = self.xyz()
        px, py, pz = x - a[0], y - a[1], z - a[2]
        h = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / length2, 0, 1)
        distance = np.sqrt((px - ab[0] * h) ** 2 + (py - ab[1] * h) ** 2 + (pz - ab[2] * h) ** 2)
        if end_radius is not None:
            distance -= radius * (1 - h) + end_radius * h
        return self.union(distance, blend)

    def round_box(self, center, size, radius=0.02, blend=0):
        x, y, z = self.xyz()
        c, half = np.asarray(center), np.asarray(size) * 0.5 - radius
        if np.any(half <= 0):
            raise ValueError("Rounded box radius is too large for its dimensions")
        qx, qy, qz = (np.abs(x - c[0]) - half[0], np.abs(y - c[1]) - half[1], np.abs(z - c[2]) - half[2])
        distance = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
        return self.union(distance + np.minimum(np.maximum.reduce([qx, qy, qz]), 0) - radius, blend)

    def to_mesh(self, name="surface") -> Mesh:
        if not np.any(self.values < 0):
            raise SculptError("EMPTY_SURFACE", "Field contains no solid geometry")
        if np.any(self.values[[0, -1]] < 0) or np.any(self.values[:, [0, -1]] < 0) or np.any(self.values[:, :, [0, -1]] < 0):
            raise SculptError("CLIPPED_SURFACE", "Geometry touches its sampling bounds", "Increase field bounds; cropped surfaces are never exported as closed meshes")
        # Negative inside, positive outside. Ascent gives outward normals for this convention.
        # An isosurface passing (almost) exactly through a sample yields sub-tolerance triangles; keep samples >= 2% of a cell off zero
        eps = 0.02 * float(np.min(self.spacing))
        field = np.where(np.abs(self.values) < eps, np.where(self.values < 0, -eps, eps), self.values).astype(np.float32)
        vertices, faces, _, _ = marching_cubes(field, 0, spacing=tuple(self.spacing),
                                              gradient_direction="ascent", allow_degenerate=False)
        mesh = Mesh(vertices + self.low, faces, name=name).clean()
        volume = float(np.einsum("ij,ij->i", mesh.positions[mesh.faces[:, 0]].astype(np.float64),
                      np.cross(mesh.positions[mesh.faces[:, 1]], mesh.positions[mesh.faces[:, 2]])) .sum() / 6)
        if volume < 0:
            mesh = mesh.replace(faces=mesh.faces[:, ::-1])
        edges = np.concatenate((mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]))
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(mesh.positions),) * 2)
        count, labels = connected_components(graph, directed=False)
        face_labels = labels[mesh.faces[:, 0]]
        p = mesh.positions[mesh.faces].astype(np.float64)
        signed = np.bincount(face_labels, weights=np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6, minlength=count)
        volumes = np.abs(signed)
        cavities = signed < 0                      # sealed voids inside a union (inside-out shells): invisible, never valid geometry
        areas = np.bincount(face_labels, weights=mesh.areas, minlength=count)
        voxel = float(np.prod(self.spacing))
        slivers = (volumes < voxel * 0.02) & (areas < float(np.max(self.spacing) ** 2) * 2)
        drop = np.zeros(count, bool)
        if np.any(slivers) and not np.all(slivers) and volumes[slivers].sum() < volumes.sum() * 0.001:
            drop |= slivers
        lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)       # under-resolved feature tips (spike points, claw ends) pinch off
        vl = labels[mesh.faces[:, 0]] if len(labels) == len(mesh.positions) else None   # into islands smaller than ~3 cells: never intended geometry
        if vl is not None:
            for ax in range(3):
                np.minimum.at(lo[:, ax], labels, mesh.positions[:, ax])
                np.maximum.at(hi[:, ax], labels, mesh.positions[:, ax])
            islands = ((hi - lo).max(axis=1) < 3.0 * float(np.max(self.spacing))) & (volumes < volumes.max() * 0.002)
            if np.any(islands) and not np.all(islands):
                drop |= islands
        if np.any(cavities) and not np.all(cavities):
            drop |= cavities
        if drop.any() and not drop.all():
            self.last_cleanup = {"removed_components": int(drop.sum()), "removed_cavities": int(cavities.sum()),
                                 "removed_volume_m3": float(volumes[drop].sum())}
            mesh = mesh.replace(faces=mesh.faces[~drop[face_labels]]).clean()
        return mesh
