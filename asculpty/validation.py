"""Structural gates with explicit limits: clean topology is not an art-quality certificate."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh, Skeleton
from .profiles import Budget


def audit(mesh: Mesh, budget: Budget | None = None, skeleton: Skeleton | None = None,
          allow_open: bool = False, require_single: bool = False) -> dict:
    errors, warnings = [], []

    def error(code, message):
        errors.append({"code": code, "message": message})

    def warn(code, message):
        warnings.append({"code": code, "message": message})

    p, f = mesh.positions, mesh.faces
    metrics = {"name": mesh.name, "triangles": len(f), "raw_vertices": len(p),
               "export_vertices": mesh.export_vertex_count()}
    if not len(p) or not len(f):
        error("EMPTY_MESH", "A mesh must contain vertices and triangles")
        return _report(mesh, metrics, errors, warnings)
    if not np.isfinite(p).all():
        error("NONFINITE_POSITION", "Vertex positions must all be finite")
        return _report(mesh, metrics, errors, warnings)
    areas = mesh.areas
    degenerate = int(np.count_nonzero(areas <= 1e-12))
    if degenerate:
        error("DEGENERATE_FACE", f"{degenerate} zero-area or sub-tolerance triangles")
    if len(np.unique(f, axis=1)) != len(f):
        error("REPEATED_VERTEX_FACE", "A triangle references the same vertex more than once")
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    canonical = np.sort(edges, axis=1)
    unique_edges, inverse, counts = np.unique(canonical, axis=0, return_inverse=True, return_counts=True)
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    directed, directed_counts = np.unique(edges, axis=0, return_counts=True)
    inconsistent = int(np.count_nonzero(directed_counts > 1))
    duplicate_faces = len(f) - len(np.unique(np.sort(f, axis=1), axis=0))
    if duplicate_faces:
        error("DUPLICATE_FACE", f"{duplicate_faces} duplicated triangles")
    if boundary and not allow_open:
        error("OPEN_BOUNDARY", f"{boundary} boundary edges; surface is not closed")
    if nonmanifold:
        error("NONMANIFOLD_EDGE", f"{nonmanifold} edges have more than two incident triangles")
    if inconsistent:
        error("INCONSISTENT_WINDING", f"{inconsistent} directed edges occur more than once")
    graph = coo_matrix((np.ones(len(unique_edges)), (unique_edges[:, 0], unique_edges[:, 1])), shape=(len(p), len(p)))
    component_count, labels = connected_components(graph, directed=False)
    face_labels = labels[f[:, 0]]
    pd = p.astype(np.float64)
    volumes = np.bincount(face_labels, weights=np.einsum("ij,ij->i", pd[f[:, 0]],
                         np.cross(pd[f[:, 1]], pd[f[:, 2]])) / 6, minlength=component_count)
    if not boundary and not nonmanifold and not inconsistent:
        flipped = int(np.count_nonzero(volumes <= 1e-12))
        if flipped:
            error("INVERTED_OR_EMPTY_VOLUME", f"{flipped} components have nonpositive enclosed volume")
    unused = int(np.count_nonzero(np.bincount(f.ravel(), minlength=len(p)) == 0))
    if unused:
        warn("UNUSED_VERTEX", f"{unused} unreferenced vertices; run clean before export")
    if require_single and component_count != 1:
        error("DISCONNECTED_COMPONENT", f"Expected one connected component, found {component_count}")
    metrics.update({"boundary_edges": boundary, "nonmanifold_edges": nonmanifold,
                    "inconsistent_edges": inconsistent, "degenerate_faces": degenerate,
                    "components": component_count, "unused_vertices": unused,
                    "component_volumes": volumes.tolist(), "bounds_m": mesh.bounds().tolist(),
                    "surface_area_m2": float(areas.sum())})
    if mesh.uv is not None:
        if not np.isfinite(mesh.uv).all():
            error("NONFINITE_UV", "UV coordinates must be finite")
        elif mesh.uv.min() < -1e-5 or mesh.uv.max() > 1 + 1e-5:
            error("UV_OUTSIDE_UNIT_TILE", "Export UVs must be inside 0..1; pack islands before texturing")
        metrics["uv_layers"] = 1
    else:
        warn("NO_UV", "No authored UVs; cylindrical coordinates are only a starting point")
    if budget:
        for key, limit in (("triangles", budget.triangles), ("export_vertices", budget.vertices)):
            metrics[f"budget_{key}"] = limit
            if metrics[key] > limit:
                error("BUDGET_EXCEEDED", f"{key}: {metrics[key]} exceeds {limit}")
    if mesh.weights is not None or mesh.joints is not None:
        if mesh.weights is None or mesh.joints is None or skeleton is None:
            error("INCOMPLETE_SKIN", "Skinning requires joints, weights and a skeleton")
        else:
            w, j = mesh.weights, mesh.joints
            joint_error = _audit_skeleton(skeleton)
            if joint_error:
                error("INVALID_SKELETON", joint_error)
            elif np.any(j >= len(skeleton.names)):
                error("INVALID_JOINT_INDEX", "A skin weight references a nonexistent joint")
            if not np.isfinite(w).all() or np.any(w < 0):
                error("INVALID_WEIGHT", "Skin weights must be finite and nonnegative")
            else:
                if np.any(np.abs(w.sum(axis=1) - 1) > 1e-4):
                    error("UNNORMALIZED_WEIGHT", "Every vertex's weights must sum to one")
                influences = int(np.count_nonzero(w > 1e-6, axis=1).max())
                metrics["max_influences"] = influences
                if budget and influences > budget.influences:
                    error("BUDGET_EXCEEDED", "Skin influence limit exceeded")
            metrics["bones"] = len(skeleton.names)
            if budget and len(skeleton.names) > budget.bones:
                error("BUDGET_EXCEEDED", "Joint count exceeds budget")
    elif skeleton:
        warn("UNBOUND_SKELETON", "Skeleton exists but this mesh has no weights")
    return _report(mesh, metrics, errors, warnings)


def _audit_skeleton(s: Skeleton) -> str | None:
    if len(set(s.names)) != len(s.names) or any(not n for n in s.names):
        return "Joint names must be nonempty and unique"
    if not np.isfinite(s.positions).all():
        return "Joint positions must be finite"
    if s.parents.count(-1) != 1:
        return "Skeleton must have exactly one root"
    for i, parent in enumerate(s.parents):
        if parent >= len(s.names) or (parent < 0 and parent != -1):
            return "Parent index out of range"
        seen = set()
        while i >= 0:
            if i in seen:
                return "Skeleton hierarchy contains a cycle"
            seen.add(i)
            i = s.parents[i]
    if any(np.linalg.norm(s.positions[i] - s.positions[p]) < 1e-7
           for i, p in enumerate(s.parents) if p >= 0):
        return "Parent and child joints must be distinct"
    return None


def _report(mesh, metrics, errors, warnings):
    return {"ok": not errors, "mesh": mesh.name, "metrics": metrics,
            "errors": errors, "warnings": warnings,
            "review_required": ["artistic_quality", "reference_match", "texture_seams",
                                "posed_deformation", "target_engine_performance"]}
