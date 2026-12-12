"""Stable, machine-readable failures without console tracebacks by default."""


class SculptError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None):
        super().__init__(message)
        self.code = code
        self.hint = hint

    def as_dict(self) -> dict:
        result = {"ok": False, "error": {"code": self.code, "message": str(self)}}
        if self.hint:
            result["error"]["hint"] = self.hint
        return result
