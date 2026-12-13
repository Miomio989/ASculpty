"""Primitive meshes (watertight, outward-facing triangle meshes) built on the core lathe/sweep."""
import numpy as np
from scipy.interpolate import CubicSpline

from .mesh import Mesh
from .operations import lathe, sweep
from .tools import fix_winding


def _grid(origin, du, dv, nu, nv):
    i, j = np.meshgrid(np.arange(nu + 1), np.arange(nv + 1), indexing="ij")
    P = np.asarray(origin) + np.asarray(du) * (i / nu)[..., None] + np.asarray(dv) * (j / nv)[..., None]
    idx = i * (nv + 1) + j
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    return P.reshape(-1, 3), np.concatenate((np.stack((a, b, c), -1).reshape(-1, 3), np.stack((a, c, d), -1).reshape(-1, 3)))


def _assemble(parts, name):
    P, F, off = [], [], 0
    for p, f in parts:
        P.append(p)
        F.append(f + off)
        off += len(p)
    m = Mesh(np.concatenate(P), np.concatenate(F), name=name).clean(1e-7)
    return fix_winding(m)[0]


def box(size=(1, 1, 1), seg=(1, 1, 1), name="box"):
    sx, sy, sz = size
    nx, ny, nz = seg
    h = np.array(size) / 2
    parts = [_grid((h[0], -h[1], -h[2]), (0, sy, 0), (0, 0, sz), ny, nz), _grid((-h[0], -h[1], -h[2]), (0, sy, 0), (0, 0, sz), ny, nz),
             _grid((-h[0], h[1], -h[2]), (sx, 0, 0), (0, 0, sz), nx, nz), _grid((-h[0], -h[1], -h[2]), (sx, 0, 0), (0, 0, sz), nx, nz),
             _grid((-h[0], -h[1], h[2]), (sx, 0, 0), (0, sy, 0), nx, ny), _grid((-h[0], -h[1], -h[2]), (sx, 0, 0), (0, sy, 0), nx, ny)]
    return _assemble(parts, name)


def _axis_coords(h, r, m, seg):
    """Ascending grid coordinates along one axis of a rounded box: a bevel arc, the straight run, the mirrored arc.
    Arc stations are spaced by equal ANGLE (tangent-spaced on the cube face), so a bevel of 2m segments per 90 degrees is a true circular arc."""
    psi = np.radians(45.0) * (1 - np.arange(m + 1) / m)
    low = -h + r * (1 - np.tan(psi))                           # -h ... -(h-r)
    mid = np.linspace(-(h - r), h - r, seg + 1)[1:-1] if h - r > 1e-9 else np.empty(0)
    high = -low[::-1]
    if h - r <= 1e-9:
        high = high[1:]                                       # the two arcs meet at 0: do not duplicate the station
    return np.concatenate((low, mid, high))


def rbox(size=(1, 1, 1), radius=0.05, bevel_seg=2, seg=(1, 1, 1), name="rbox"):
    """Box with true rounded edges and corners (Minkowski sum of an inner box and a sphere of `radius`): the bevel every hard-surface
    prop needs so edges catch light. `bevel_seg` = segments per 45 degrees of the arc (1 -> 2 per 90 deg, 2 -> 4 per 90 deg); `seg` subdivides the flat runs."""
    h = np.asarray(size, float) / 2
    r = float(min(radius, h.min() * 0.999))
    if r <= 0:
        return box(size, seg, name)
    ax = [_axis_coords(h[i], r, max(1, bevel_seg), max(1, int(seg[i]))) for i in range(3)]
    inner = h - r
    parts = []
    for fixed in range(3):
        u, v = [i for i in range(3) if i != fixed]
        for sign in (-1.0, 1.0):
            U, V = np.meshgrid(ax[u], ax[v], indexing="ij")
            P = np.zeros(U.shape + (3,))
            P[..., fixed], P[..., u], P[..., v] = sign * h[fixed], U, V
            Q = np.clip(P, -inner, inner)
            D = P - Q
            L = np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-12)
            P = Q + r * D / L
            nu, nv = U.shape
            idx = np.arange(nu * nv).reshape(nu, nv)
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            F = np.concatenate((np.stack((a, b, c), -1).reshape(-1, 3), np.stack((a, c, d), -1).reshape(-1, 3)))
            parts.append((P.reshape(-1, 3), F))
    return _assemble(parts, name)


def sphere(radii=(0.5, 0.5, 0.5), seg=6, name="sphere"):
    """Cube-sphere: even triangle sizes, no pole pinching."""
    m = box((2, 2, 2), (seg, seg, seg), name)
    p = m.positions.astype(np.float64)
    x, y, z = p.T
    q = np.stack((x * np.sqrt(1 - y * y / 2 - z * z / 2 + y * y * z * z / 3), y * np.sqrt(1 - z * z / 2 - x * x / 2 + z * z * x * x / 3),
                  z * np.sqrt(1 - x * x / 2 - y * y / 2 + x * x * y * y / 3)), 1)
    return m.replace(positions=q * np.asarray(radii))


def cylinder(r=0.5, h=1.0, seg=16, rings=1, rtop=None, cap=True, name="cylinder"):
    rt = r if rtop is None else max(rtop, r * 1e-3)
    hs = np.linspace(-h / 2, h / 2, rings + 1)
    return lathe([[y, r + (rt - r) * (k / rings)] for k, y in enumerate(hs)], seg, name, cap)


def capsule(r=0.25, h=1.0, seg=16, dome=4, name="capsule"):
    prof = [[-h / 2 - r, r * 1e-3]]
    prof += [[-h / 2 - r * np.cos(np.pi / 2 * i / (dome + 1)), r * np.sin(np.pi / 2 * i / (dome + 1))] for i in range(1, dome + 1)]
    prof += [[-h / 2, r], [h / 2, r]]
    prof += [[h / 2 + r * np.cos(np.pi / 2 * i / (dome + 1)), r * np.sin(np.pi / 2 * i / (dome + 1))] for i in range(dome, 0, -1)]
    prof += [[h / 2 + r, r * 1e-3]]
    return lathe(prof, seg, name, True)           # caps close the (tiny) pole holes: the capsule must be watertight


def torus(R=0.5, r=0.15, seg=32, rseg=14, name="torus"):
    a = np.arange(seg) * 2 * np.pi / seg
    b = np.arange(rseg) * 2 * np.pi / rseg
    A, B = np.meshgrid(a, b, indexing="ij")
    P = np.stack(((R + r * np.cos(B)) * np.cos(A), r * np.sin(B), (R + r * np.cos(B)) * np.sin(A)), -1).reshape(-1, 3)
    idx = np.arange(seg * rseg).reshape(seg, rseg)
    i1, j1 = np.roll(idx, -1, 0), np.roll(idx, -1, 1)
    c = np.roll(i1, -1, 1)                                   # (i+1, j+1)
    F = np.concatenate((np.stack((idx, i1, c), -1).reshape(-1, 3), np.stack((idx, c, j1), -1).reshape(-1, 3)))
    return fix_winding(Mesh(P, F, name=name))[0]


def plane(size=(1, 1), seg=(1, 1), name="plane"):
    P, F = _grid((-size[0] / 2, 0, -size[1] / 2), (size[0], 0, 0), (0, 0, size[1]), seg[0], seg[1])
    m = Mesh(P, F, name=name)
    n = m.face_normals
    return m.replace(faces=m.faces[:, ::-1]) if n[:, 1].sum() < 0 else m


def tube(points, radii, sides=12, rings=16, cap=True, name="tube"):
    pts = np.asarray(points, float)
    if len(pts) > 2:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = np.linspace(0, d[-1], rings + 1)
        path = CubicSpline(d, pts, bc_type="natural")(t)
    else:
        path = pts[0] + (pts[1] - pts[0]) * np.linspace(0, 1, rings + 1)[:, None]
        t, d = np.linspace(0, 1, rings + 1), np.array([0, 1.0])
    r = np.asarray(radii, float)
    rad = np.full(len(path), r[0]) if len(r) == 1 else np.interp(np.linspace(0, 1, len(path)), np.linspace(0, 1, len(r)), r)
    return sweep(path, rad, sides, name, cap)
