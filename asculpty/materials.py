"""Small, portable metallic/roughness material vocabulary."""
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Material:
    name: str
    color: str = "#b8a48a"
    metallic: float = 0.0
    roughness: float = 0.8
    texture: str | None = None
    alpha: str = "OPAQUE"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Material name must be nonempty")
        if not isinstance(self.color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", self.color):
            raise ValueError("Material color must be #rrggbb")
        for key in ("metallic", "roughness"):
            value = getattr(self, key)
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be in 0..1")
        if self.alpha not in ("OPAQUE", "MASK", "BLEND"):
            raise ValueError("alpha must be OPAQUE, MASK or BLEND")

    def rgb(self, linear=False):
        c = [int(self.color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        if linear:
            c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return c

    def as_dict(self):
        return asdict(self)
