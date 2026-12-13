"""Indexed triangles with corner UVs, material slots, and portable four-weight skins."""
from dataclasses import dataclass, replace

import numpy as np


def unit_rows(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    fallback = np.zeros_like(v)
    fallback[..., 1] = 1
    return np.divide(v, lengths, out=fallback, where=lengths > 1e-20)


@dataclass(frozen=True)
class Skeleton:
    names: tuple[str, ...]
    parents: tuple[int, ...]
    positions: np.ndarray

    def __post_init__(self):
        p = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        object.__setattr__(self, "positions", p)
        if not self.names or len(self.names) != len(self.parents) or len(self.names) != len(p):
            raise ValueError("Skeleton names, parents and positions must have equal nonzero length")

    def local_positions(self) -> np.ndarray:
        return np.array([p if parent < 0 else p - self.positions[parent]
                         for p, parent in zip(self.positions, self.parents, strict=False)])


@dataclass(frozen=True)
class Mesh:
    positions: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None
    material_ids: np.ndarray | None = None
    joints: np.ndarray | None = None
    weights: np.ndarray | None = None
    name: str = "mesh"

    def __post_init__(self):
        p = np.asarray(self.positions, dtype=np.float32).reshape(-1, 3)
        f = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        object.__setattr__(self, "positions", p)
        object.__setattr__(self, "faces", f)
        if len(p) and (f.size and (f.min() < 0 or f.max() >= len(p))):
            raise ValueError("Face index outside vertex array")
        if self.uv is not None:
            uv = np.asarray(self.uv, dtype=np.float32)
            if uv.shape == (len(p), 2):
                uv = uv[f]
            object.__setattr__(self, "uv", uv.reshape(-1, 3, 2))
        if self.material_ids is not None:
            object.__setattr__(self, "material_ids",
                               np.asarray(self.material_ids, dtype=np.int32).reshape(-1))
        for key in ("joints", "weights"):
            value = getattr(self, key)
            if value is not None:
                array = np.asarray(value)
                dtype = np.float32 if key == "weights" else (np.uint8 if array.max(initial=0) < 256 else np.uint16)
                object.__setattr__(self, key, np.asarray(array, dtype=dtype).reshape(-1, 4))
        for key, count in (("uv", len(f)), ("material_ids", len(f)),
                           ("joints", len(p)), ("weights", len(p))):
            value = getattr(self, key)
            if value is not None and len(value) != count:
                raise ValueError(f"{key} has incorrect attribute count")

    @property
    def face_normals(self) -> np.ndarray:
        p = self.positions[self.faces]
        return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    @property
    def areas(self) -> np.ndarray:
        return np.linalg.norm(self.face_normals, axis=1) * 0.5

    def vertex_normals(self) -> np.ndarray:
        normals = np.zeros_like(self.positions, dtype=np.float64)
        fn = self.face_normals
        for axis in range(3):
            np.add.at(normals, self.faces[:, axis], fn)
        return unit_rows(normals).astype(np.float32)

    def bounds(self) -> np.ndarray:
        if not len(self.positions):
            raise ValueError("Cannot calculate bounds of an empty mesh")
        return np.stack((self.positions.min(axis=0), self.positions.max(axis=0)))

    def replace(self, **changes):
        return replace(self, **changes)

    def clean(self, tolerance: float = 1e-6) -> "Mesh":
        """Weld positions only; never bridge separate surfaces or fill holes silently."""
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Weld tolerance must be finite and positive")
        if not len(self.positions):
            return self
        precision = np.round(self.positions.astype(np.float64) / tolerance).astype(np.int64)
        _, first, inverse = np.unique(precision, axis=0, return_index=True, return_inverse=True)
        faces = inverse[self.faces]
        good = ((faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                & (faces[:, 2] != faces[:, 0]))
        original_faces = np.flatnonzero(good)
        faces = faces[good]
        if len(faces):
            _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
            keep = np.sort(unique)
            faces, original_faces = faces[keep], original_faces[keep]
        used, remap = np.unique(faces, return_inverse=True)
        faces = remap.reshape(-1, 3)
        old_first = first[used]
        changes = {"positions": self.positions[old_first], "faces": faces}
        if self.uv is not None:
            changes["uv"] = self.uv[original_faces]
        if self.material_ids is not None:
            changes["material_ids"] = self.material_ids[original_faces]
        for key in ("joints", "weights"):
            if getattr(self, key) is not None:
                changes[key] = getattr(self, key)[old_first]
        return self.replace(**changes)

    def export_vertex_count(self) -> int:
        """Count actual exporter vertices, including UV and material seams."""
        if not len(self.faces):
            return 0
        uv = self.uv if self.uv is not None else np.zeros((len(self.faces), 3, 2), np.float32)
        materials = (self.material_ids if self.material_ids is not None
                     else np.zeros(len(self.faces), np.int32))
        from .shading import (  # hard edges split vertices in the exporter, so they count
            DEFAULT_CREASE,
            corner_normals,
        )
        normals = corner_normals(self.positions, self.faces, DEFAULT_CREASE).reshape(-1, 3)
        keys = np.concatenate((self.faces.reshape(-1, 1), uv.reshape(-1, 2),
                               np.repeat(materials[:, None], 3, axis=1).reshape(-1, 1), np.round(normals, 4)), axis=1)
        return len(np.unique(np.round(keys.astype(np.float64), 5), axis=0))

    def with_analytic_uv(self) -> "Mesh":
        """Seam-aware cylindrical authoring coordinates; not an overlap-free atlas."""
        p = self.positions
        low, high = self.bounds()
        u = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi)) % 1
        v = (p[:, 1] - low[1]) / max(float(high[1] - low[1]), 1e-8)
        uv = np.stack((u, v), axis=1)[self.faces]
        # Placeholder cylindrical UVs stay in the unit tile. A production atlas must
        # split seam-crossing faces deliberately; this is not a packed lightmap UV set.
        return self.replace(uv=np.clip(uv, 0, 1).astype(np.float32))

    def merged(self, other: "Mesh") -> "Mesh":
        if (self.joints is None) != (other.joints is None):
            raise ValueError("Cannot merge skinned and unskinned meshes without explicit binding")
        n, nf = len(self.positions), len(self.faces)
        changes = {"positions": np.concatenate((self.positions, other.positions)),
                   "faces": np.concatenate((self.faces, other.faces + n))}
        for key, count, default in (("uv", nf, (3, 2)), ("material_ids", nf, ())):
            a, b = getattr(self, key), getattr(other, key)
            if a is None and b is None:
                continue
            if a is None:
                a = np.zeros((count, *default), np.float32 if key == "uv" else np.int32)
            if b is None:
                b = np.zeros((count, *default), np.float32 if key == "uv" else np.int32)
            changes[key] = np.concatenate((a, b))
        if self.joints is not None:
            for key in ("joints", "weights"):
                changes[key] = np.concatenate((getattr(self, key), getattr(other, key)))
        return self.replace(**changes)
