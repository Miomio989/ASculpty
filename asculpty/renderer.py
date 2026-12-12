"""CPU diagnostic turntable: lit material and wireframe views, no GPU or display required."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .export import atomic_bytes
from .materials import Material
from .mesh import Mesh, unit_rows


def _font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def render_view(meshes: list[Mesh], materials: list[Material], azimuth: float, size=384,
                wireframe=False, clay=False) -> Image.Image:
    width, height = size, int(size * 1.22)
    all_points = np.concatenate([mesh.positions for mesh in meshes])
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    target = (low + high) * .5
    angle, elevation = np.radians(azimuth), np.radians(7)
    direction = np.array([np.sin(angle) * np.cos(elevation), np.sin(elevation), -np.cos(angle) * np.cos(elevation)])
    forward = -direction
    right = unit_rows(np.cross([0, 1, 0], forward))
    up = np.cross(forward, right)
    rel = all_points - target
    px, py = rel @ right, rel @ up
    scale = min(width * .80 / max(float(px.max() - px.min()), .01), height * .84 / max(float(py.max() - py.min()), .01))
    cx, cy = width * .5 - (px.max() + px.min()) * .5 * scale, height * .49 + (py.max() + py.min()) * .5 * scale
    image = Image.new("RGB", (width, height), "#202c2b")
    draw = ImageDraw.Draw(image)
    # A restrained ground plane gives scale without pretending to be a path tracer.
    for i in range(-4, 5):
        t = i * .20
        for a, b in (([-1.2, 0, t], [1.2, 0, t]), ([t, 0, -1.2], [t, 0, 1.2])):
            pts = []
            for point in (a, b):
                r = np.asarray(point) - target
                pts.append((cx + np.dot(r, right) * scale, cy - np.dot(r, up) * scale))
            draw.line(pts, fill="#31413d", width=1)
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    foot_y = cy + (target[1] - low[1]) * scale
    sd.ellipse((width * .27, foot_y - 9, width * .73, foot_y + 9), fill=(0, 0, 0, 100))
    image = Image.alpha_composite(image.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(7))).convert("RGB")
    draw = ImageDraw.Draw(image)
    pixels = np.asarray(image).copy()
    depth = np.full((height, width), -np.inf)
    key = unit_rows(np.array([-.6, .9, -.8]))
    fill = unit_rows(np.array([.7, .3, .2]))
    for mesh in meshes:
        normals = unit_rows(mesh.face_normals)
        ids = mesh.material_ids if mesh.material_ids is not None else np.zeros(len(mesh.faces), np.int32)
        projected = np.stack((cx + (mesh.positions - target) @ right * scale,
                              cy - (mesh.positions - target) @ up * scale,
                              (mesh.positions - target) @ direction), axis=1)
        for face, normal, material_id in zip(mesh.faces, normals, ids, strict=True):
            if np.dot(normal, direction) <= 0:
                continue
            material = materials[int(material_id)]
            base = np.array([.63, .67, .64]) if clay else np.array(material.rgb())
            lighting = .30 + .67 * max(0, np.dot(normal, key)) + .18 * max(0, np.dot(normal, fill))
            lighting += .10 * max(0, np.dot(normal, [0, .3, 1]))
            color = np.clip(np.power(np.power(base, 2.2) * lighting, 1 / 2.2), 0, 1) * 255
            a, b, c = projected[face]
            xmin, xmax = max(0, int(np.floor(min(a[0], b[0], c[0])))), min(width - 1, int(np.ceil(max(a[0], b[0], c[0]))))
            ymin, ymax = max(0, int(np.floor(min(a[1], b[1], c[1])))), min(height - 1, int(np.ceil(max(a[1], b[1], c[1]))))
            if xmin > xmax or ymin > ymax:
                continue
            denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(denominator) < 1e-10:
                continue
            yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
            wa = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / denominator
            wb = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / denominator
            wc = 1 - wa - wb
            mask = (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6)
            z = wa * a[2] + wb * b[2] + wc * c[2]
            region = depth[ymin:ymax + 1, xmin:xmax + 1]
            visible = mask & (z > region)
            region[visible] = z[visible]
            pixels[ymin:ymax + 1, xmin:xmax + 1][visible] = color.astype(np.uint8)
            if wireframe:
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    length = int(max(abs(projected[face[i], :2] - projected[face[j], :2])) * 2) + 1
                    ts = np.linspace(0, 1, length)
                    ex = np.clip(np.round(projected[face[i], 0] * (1 - ts) + projected[face[j], 0] * ts).astype(int), 0, width - 1)
                    ey = np.clip(np.round(projected[face[i], 1] * (1 - ts) + projected[face[j], 1] * ts).astype(int), 0, height - 1)
                    ez = projected[face[i], 2] * (1 - ts) + projected[face[j], 2] * ts
                    on_surface = ez >= depth[ey, ex] - .006
                    pixels[ey[on_surface], ex[on_surface]] = [183, 211, 185]
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    draw.text((16, 13), "ASCULPTY / MATERIAL STUDY", font=_font(max(9, size // 34)), fill="#9cae9e")
    return image


def contact_sheet(meshes: list[Mesh], materials: list[Material], path: Path, size=384,
                  wireframe=False, clay=False, views=6) -> Path:
    if not meshes:
        raise ValueError("Nothing to render")
    if views not in (1, 4, 6) or not 192 <= size <= 1024:
        raise ValueError("views must be 1, 4 or 6; tile size must be 192..1024")
    angles = [0, 45, 90, 180, 225, 270] if views == 6 else ([0, 90, 180, 270] if views == 4 else [25])
    labels = ["FRONT", "THREE-QUARTER", "RIGHT", "BACK", "THREE-QUARTER", "LEFT"] if views == 6 else (["FRONT", "RIGHT", "BACK", "LEFT"] if views == 4 else ["THREE-QUARTER"])
    columns = 3 if views == 6 else (2 if views == 4 else 1)
    rows = (views + columns - 1) // columns
    tile_h = int(size * 1.22)
    sheet = Image.new("RGB", (columns * size, rows * (tile_h + 34) + 46), "#172320")
    draw = ImageDraw.Draw(sheet)
    for i, (angle, label) in enumerate(zip(angles, labels, strict=True)):
        tile = render_view(meshes, materials, angle, size, wireframe, clay)
        x, y = (i % columns) * size, (i // columns) * (tile_h + 34)
        sheet.paste(tile, (x, y))
        draw.text((x + 16, y + tile_h + 7), f"{i + 1:02d}  {label}", font=_font(max(10, size // 30)), fill="#d3bd8d")
    triangles = sum(len(mesh.faces) for mesh in meshes)
    draw.text((16, sheet.height - 31), f"WAYFARER  /  {triangles:,} TRIANGLES  /  ORTHOGRAPHIC  /  CPU DIAGNOSTIC", font=_font(max(10, size // 34)), fill="#9cae9e")
    import io
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    atomic_bytes(Path(path), buffer.getvalue())
    return Path(path)
