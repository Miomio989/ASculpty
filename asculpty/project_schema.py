"""Machine-readable project contract, kept alongside the strict runtime validator."""


def recipe_schema():
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ASculpty project v1", "type": "object", "additionalProperties": False,
        "required": ["schema_version", "name", "mode", "budget", "coordinate_system", "materials", "objects"],
        "properties": {
            "schema_version": {"const": 1}, "name": {"type": "string", "minLength": 1},
            "mode": {"enum": ["realtime", "cgi"]},
            "budget": {"type": "object", "additionalProperties": False,
                       "required": ["triangles", "vertices", "texture_size", "bones", "influences"],
                       "properties": {**{k: {"type": "integer", "minimum": 1} for k in ("triangles", "vertices", "texture_size", "bones")},
                                        "influences": {"type": "integer", "minimum": 1, "maximum": 4}}},
            "coordinate_system": {"const": {"unit": "meters", "up": "+Y", "forward": "-Z"}},
            "materials": {"type": "object"},
            "objects": {"type": "array", "maxItems": 64, "items": {"type": "object", "additionalProperties": False,
                "required": ["name", "kind", "options", "transform"],
                "properties": {"name": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_.-]{0,63}$"},
                               "kind": {"enum": ["warden", "lathe", "sweep", "box", "ellipsoid"]},
                               "options": {"type": "object"}, "transform": {"type": "object"}}}},
        },
    }
