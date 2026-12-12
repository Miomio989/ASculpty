"""A deliberately stylized, editable character recipe, not a universal character-quality claim."""
import math
from dataclasses import dataclass

import numpy as np

from .errors import SculptError
from .materials import Material
from .mesh import Mesh, Skeleton
from .operations import lathe, sweep, transform
from .simplify import simplify, simplify_region
from .surface import Field

PALETTES = {
    "moss": ("#386b5b", "#254a43", "#76503a", "#d4a451"),
    "ember": ("#984c37", "#63382f", "#493c35", "#deb466"),
    "frost": ("#527d91", "#354f69", "#55515c", "#c5b886"),
}


@dataclass
class Character:
    meshes: list[Mesh]
    materials: list[Material]
    skeleton: Skeleton
    metadata: dict


def _sphere(center, radius, segments=10, rings=6, name="detail"):
    profile = []
    for i in range(rings + 1):
        angle = -math.pi / 2 + math.pi * i / rings
        profile.append([math.sin(angle) * radius[1], max(0.0005, math.cos(angle) * radius[0]),
                        max(0.0005, math.cos(angle) * radius[2])])
    mesh = lathe(profile, segments, name)
    return transform(mesh, translation=center)


def _skeleton(fingers):
    names, parents, positions = [], [], []

    def joint(name, parent, position):
        names.append(name)
        parents.append(names.index(parent) if parent else -1)
        positions.append(position)

    joint("root", None, [0, .92, 0])
    joint("spine", "root", [0, 1.10, 0])
    joint("chest", "spine", [0, 1.32, 0])
    joint("neck", "chest", [0, 1.48, 0])
    joint("head", "neck", [0, 1.64, 0])
    joint("head_tip", "head", [0, 1.84, 0])
    for side, sign in (("L", 1), ("R", -1)):
        joint(f"upper_arm.{side}", "chest", [sign * .20, 1.34, 0])
        joint(f"lower_arm.{side}", f"upper_arm.{side}", [sign * .32, 1.08, -.005])
        joint(f"hand.{side}", f"lower_arm.{side}", [sign * .40, .89, -.02])
        for finger, points in fingers[side].items():
            parent = f"hand.{side}"
            for i, point in enumerate(points[:-1], 1):
                name = f"{finger}.{i:02d}.{side}"
                joint(name, parent, point)
                parent = name
            joint(f"{finger}_tip.{side}", parent, points[-1])
        joint(f"thigh.{side}", "root", [sign * .095, .94, 0])
        joint(f"shin.{side}", f"thigh.{side}", [sign * .11, .55, -.015])
        joint(f"foot.{side}", f"shin.{side}", [sign * .11, .16, 0])
        joint(f"toe.{side}", f"foot.{side}", [sign * .11, .07, -.16])
    return Skeleton(tuple(names), tuple(parents), positions)


def _bind(mesh, skeleton):
    names = skeleton.names
    index = {name: i for i, name in enumerate(names)}
    p = mesh.positions.astype(np.float64)
    joints = np.zeros((len(p), 4), np.uint8)
    weights = np.zeros((len(p), 4), np.float32)
    segments = {0: (skeleton.positions[0], np.zeros(3), 1e-12)}
    for i, parent in enumerate(skeleton.parents):
        if parent >= 0:
            a, b = skeleton.positions[parent], skeleton.positions[i]
            ab = b - a
            segments[i] = (a, ab, max(float(ab @ ab), 1e-12))

    def distance(point, i):
        a, ab, length2 = segments[i]
        t = np.clip(np.dot(point - a, ab) / length2, 0, 1)
        return float(np.linalg.norm(point - a - ab * t))

    def nearest(point, candidates, count=3):
        chosen = sorted(candidates, key=lambda i: distance(point, i))[:count]
        values = np.array([1 / (distance(point, i) + .022) ** 3 for i in chosen])
        return chosen, values

    for v, point in enumerate(p):
        x, y, z = point
        side = "L" if x >= 0 else "R"
        if mesh.name in ("hood", "eye.L", "eye.R", "glint.L", "glint.R", "brow.L", "brow.R", "mouth"):
            chosen, values = [index["head"]], [1]
        elif mesh.name.startswith("finger."):
            _, finger_name, finger_side = mesh.name.split(".")
            candidates = [i for name, i in index.items() if name.startswith(finger_name + ".") and name.endswith("." + finger_side)]
            chosen, values = nearest(point, candidates + [index[f"hand.{finger_side}"]])
        elif mesh.name == "boots":
            chosen, values = nearest(point, [index[f"{n}.{side}"] for n in ("shin", "foot", "toe")])
        elif mesh.name in ("belt", "buckle", "satchel"):
            chosen, values = [index["root"]], [1]
        elif mesh.name == "strap":
            chosen, values = [index["chest"], index["root"]], [.75, .25]
        elif mesh.name == "tunic" and abs(x) > .23 and y > 1.08:
            chosen, values = nearest(point, [index[f"upper_arm.{side}"], index[f"lower_arm.{side}"], index["chest"]])
        elif mesh.name == "body" and abs(x) > .30 and y < .81:
            candidates = [i for name, i in index.items() if name.endswith("." + side)
                          and any(name.startswith(n + ".") for n in ("thumb", "index", "middle", "ring", "little"))]
            chosen, values = nearest(point, candidates + [index[f"hand.{side}"]])
        elif mesh.name == "body" and abs(x) > .235 and y > .72:
            chosen, values = nearest(point, [index[f"{n}.{side}"] for n in ("upper_arm", "lower_arm", "hand")])
        elif mesh.name in ("body", "trousers") and y < .91 and abs(x) < .23:
            chosen, values = nearest(point, [index[f"{n}.{side}"] for n in ("thigh", "shin", "foot", "toe")] + [index["root"]])
        elif y > 1.43:
            t = np.clip((y - 1.43) / .13, 0, 1)
            chosen, values = [index["neck"], index["head"]], [1 - t, t]
        else:
            t = np.clip((y - .94) / .38, 0, 1)
            chosen, values = [index["root"], index["spine"], index["chest"]], [max(0, 1 - t * 2), 1 - abs(t * 2 - 1), max(0, t * 2 - 1)]
        values = np.asarray(values, dtype=np.float64)
        values /= max(float(values.sum()), 1e-12)
        joints[v, :len(chosen)] = chosen
        weights[v, :len(chosen)] = values
    return mesh.replace(joints=joints, weights=weights)


def generate_warden(options: dict, budget, mode="realtime") -> Character:
    allowed = {"resolution", "palette", "seed", "proportions"}
    unknown = set(options) - allowed
    if unknown:
        raise SculptError("UNKNOWN_OPTION", f"Unknown warden options: {', '.join(sorted(unknown))}")
    resolution = options.get("resolution", 192 if mode == "realtime" else 256)
    if type(resolution) is not int or not 96 <= resolution <= 320:
        raise SculptError("INVALID_OPTION", "warden resolution must be an integer in 96..320")
    palette = options.get("palette", "moss")
    if palette not in PALETTES:
        raise SculptError("INVALID_OPTION", "palette must be moss, ember or frost")
    seed = options.get("seed", 7)
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise SculptError("INVALID_OPTION", "seed must be a nonnegative 31-bit integer")
    proportions = options.get("proportions", "stylized")
    if proportions not in ("stylized", "natural", "heroic"):
        raise SculptError("INVALID_OPTION", "proportions must be stylized, natural or heroic")
    if budget.triangles < 1800:
        raise SculptError("BUDGET_TOO_SMALL", "The wayfarer needs at least 1800 triangles", "Use the realtime profile or a custom budget of at least 1800")
    rng = np.random.default_rng(seed)
    cloth, hood_color, leather, brass = PALETTES[palette]
    materials = [Material("Skin", "#c99772"), Material("Hair", "#3a2c29", roughness=.95),
                 Material("Tunic", cloth), Material("Hood", hood_color), Material("Leather", leather),
                 Material("Boots", "#393b37"), Material("Brass", brass, .65, .34),
                 Material("Eyes", "#172c2c", roughness=.3), Material("Ivory", "#eadfc5"),
                 Material("Trousers", "#37473b")]
    fingers = {}
    for side, s in (("L", 1), ("R", -1)):
        fingers[side] = {}
        for i, name in enumerate(("index", "middle", "ring", "little")):
            x = s * (.389 + i * .038)
            length = (.080, .094, .086, .068)[i]
            fingers[side][name] = [[x, .80, -.025], [x + s * .003, .80 - length * .42, -.031],
                                   [x + s * .004, .80 - length * .78, -.038], [x + s * .004, .80 - length, -.043]]
        fingers[side]["thumb"] = [[s * .385, .85, -.025], [s * .359, .821, -.043], [s * .348, .792, -.054]]
    skeleton = _skeleton(fingers)
    parts, cleanup = [], []

    def add(mesh, material, weight, surface=None):
        mesh = mesh.with_analytic_uv() if mesh.uv is None else mesh
        mesh = mesh.replace(material_ids=np.full(len(mesh.faces), material, np.int32))
        mesh = _bind(mesh, skeleton)
        parts.append([mesh, weight])
        if surface is not None:
            cleanup.append({"part": mesh.name, **surface.last_cleanup})

    detail = max(48, int(resolution * .58))
    body = Field([-.56, -.015, -.31], [.56, 1.91, .29], resolution)
    body.ellipsoid([0, .96, 0], [.16, .16, .12])
    body.ellipsoid([0, 1.23, 0], [.215, .22, .13], .09)
    body.capsule([0, 1.30, 0], [0, 1.51, 0], .065, .06)
    body.ellipsoid([0, 1.65, 0], [.143, .18, .13], .035)
    body.ellipsoid([0, 1.615, -.132], [.022, .033, .031], .014)
    for s in (-1, 1):
        body.ellipsoid([s * .14, 1.64, .002], [.025, .043, .025], .015)
        body.capsule([s * .19, 1.33, 0], [s * .32, 1.08, -.005], .068, .055, .052)
        body.capsule([s * .32, 1.08, -.005], [s * .40, .88, -.02], .052, .04, .034)
        body.ellipsoid([s * .445, .827, -.023], [.075, .064, .032], .022)
        for points in fingers[side := ("L" if s > 0 else "R")].values():
            for a, b in zip(points[:-1], points[1:], strict=True):
                body.capsule(a, b, .011 if len(points) == 4 else .014, .005)
        body.capsule([s * .095, .96, 0], [s * .11, .55, -.015], .082, .06, .061)
        body.capsule([s * .11, .55, -.015], [s * .11, .16, 0], .061, .05, .045)
        body.capsule([s * .11, .075, .015], [s * .11, .075, -.16], .052, .025)
    add(body.to_mesh("body"), 0, 42, body)

    trousers = Field([-.24, .20, -.16], [.24, 1.16, .16], detail)
    trousers.ellipsoid([0, .95, 0], [.18, .15, .14])
    for s in (-1, 1):
        trousers.capsule([s * .095, .96, 0], [s * .11, .55, -.015], .091, .055, .074)
        trousers.capsule([s * .11, .55, -.015], [s * .11, .31, 0], .074, .045, .066)
    add(trousers.to_mesh("trousers"), 9, 7, trousers)

    tunic = Field([-.40, .77, -.23], [.40, 1.44, .23], detail)
    tunic.ellipsoid([0, .97, 0], [.207, .19, .15])
    tunic.ellipsoid([0, 1.22, 0], [.24, .215, .16], .10)
    for s in (-1, 1):
        tunic.capsule([s * .19, 1.32, 0], [s * .30, 1.12, -.005], .087, .055, .077)
    add(tunic.to_mesh("tunic"), 2, 12, tunic)

    hood = Field([-.23, 1.405, -.24], [.23, 1.925, .25], detail)
    hood.ellipsoid([0, 1.665, .025], [.185, .22, .18])
    inner = Field(hood.low, hood.high, detail)
    inner.ellipsoid([0, 1.66, .018], [.153, .186, .151])
    hood.values = np.maximum(hood.values, -inner.values)
    opening = Field(hood.low, hood.high, detail)
    opening.round_box([0, 1.65, -.205], [.255, .285, .25], .065)
    hood.values = np.maximum(hood.values, -opening.values)
    add(hood.to_mesh("hood"), 3, 9, hood)

    boots = Field([-.24, -.025, -.25], [.24, .46, .15], detail)
    for s in (-1, 1):
        boots.capsule([s * .11, .12, 0], [s * .11, .34, 0], .077, .035, .082)
        boots.round_box([s * .11, .075, -.067], [.17, .15, .28], .047, .04)
    add(boots.to_mesh("boots"), 5, 6, boots)

    add(lathe([[.965, .198, .151], [.978, .213, .16], [1.035, .213, .16], [1.048, .198, .151]], 24, "belt"), 4, 3)
    buckle = Field([-.05, .966, -.185], [.05, 1.052, -.14], 40)
    buckle.round_box([0, 1.009, -.163], [.075, .064, .025], .009)
    add(buckle.to_mesh("buckle"), 6, 1.5, buckle)
    bag = Field([.15, .79, -.065], [.34, 1.02, .12], 56)
    bag.round_box([.245, .90, .025], [.16, .20, .13], .032)
    add(bag.to_mesh("satchel"), 4, 3, bag)
    add(sweep([[-.16, 1.39, -.115], [-.08, 1.27, -.167], [.06, 1.10, -.17], [.21, .98, -.13]], [.014, .014, .014, .014], 6, "strap"), 4, 1.5)
    for s, side in ((1, "L"), (-1, "R")):
        add(_sphere([s * .052, 1.66, -.127], [.025, .014, .010], 10, 4, f"eye.{side}"), 7, 2)
        add(_sphere([s * .047, 1.664, -.140], [.0045, .0045, .003], 6, 4, f"glint.{side}"), 8, .5)
        add(sweep([[s * .028, 1.688, -.126], [s * .052, 1.695, -.127], [s * .077, 1.687, -.116]], .0055, 5, f"brow.{side}"), 1, .7)
    add(sweep([[-.025, 1.568, -.126], [0, 1.565, -.132], [.025, 1.568, -.126]], .0035, 5, "mouth"), 1, .5)
    for side, signs in fingers.items():
        for finger_name, points in signs.items():
            radii = [.014, .012, .010] if finger_name == "thumb" else [.012, .011, .010, .008]
            add(sweep(points, radii, 6, f"finger.{finger_name}.{side}"), 0, 1)

    total_weight = sum(weight for _, weight in parts)
    meshes = []
    for mesh, weight in parts:
        target = max(12, int(budget.triangles * .94 * weight / total_weight))
        if mesh.name == "body":
            centers = mesh.positions[mesh.faces].mean(axis=1)
            hands = (centers[:, 1] < .865) & (np.abs(centers[:, 0]) > .34)
            mesh = simplify_region(mesh, target, hands, skeleton).with_analytic_uv()
        else:
            mesh = simplify(mesh, target, None, skeleton)
        meshes.append(mesh)
    # Deliberate silhouette controls, kept editable in the scene transform.
    width = {"stylized": 1.0, "natural": .94, "heroic": 1.10}[proportions]
    width *= 1 + float(rng.uniform(-.012, .012))
    if width != 1:
        meshes = [transform(mesh, scale=[width, 1, 1]) for mesh in meshes]
        skeleton = Skeleton(skeleton.names, skeleton.parents, skeleton.positions * [width, 1, 1])
    return Character(meshes, materials, skeleton, {
        "generator": "wayfarer", "seed": seed, "palette": palette, "proportions": proportions,
        "resolution": resolution, "sampling_cleanup": cleanup,
        "binding": "Analytic segment-proximity weights; finger and clothing deformation require visual pose review",
        "anatomy": "Closed SFW body beneath separate intersecting garment shells; not a scanned human",
    })
