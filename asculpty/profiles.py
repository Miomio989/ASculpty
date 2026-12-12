"""Explicit resource contracts. CGi budgets are safety limits, not art targets."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Budget:
    triangles: int = 6000
    vertices: int = 12000
    texture_size: int = 1024
    bones: int = 64
    influences: int = 4

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"budget.{key} must be a positive integer")
        if self.influences > 4:
            raise ValueError("budget.influences cannot exceed 4 (glTF portable skinning)")
        if self.vertices < 3 or self.triangles < 1:
            raise ValueError("Invalid mesh budget")


@dataclass(frozen=True)
class Profile:
    name: str
    budget: Budget
    description: str

    def as_dict(self):
        return {"name": self.name, "description": self.description, **asdict(self.budget)}


PROFILES = {
    "realtime": Profile("realtime", Budget(), "Mobile / mid-2000s triangle and texture envelope"),
    "cgi": Profile("cgi", Budget(250000, 500000, 4096, 256, 4),
                 "Higher-resolution authoring; explicit resource safety limits still apply"),
}


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise ValueError("mode must be realtime or cgi")
    return PROFILES[name]
