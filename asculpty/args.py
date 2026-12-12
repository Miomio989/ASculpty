"""Script tokenizer and typed argument access for the agent CLI.

Grammar: one command per line or separated by `;`, `"quotes"` keep spaces, `//` starts a comment,
`key=value` options, everything else is positional. Keys ignore case, `-` and `_`. Unknown keys are
errors with a suggestion, so a typo can never silently change nothing.
"""
import difflib
import re

from .errors import SculptError


def fail(message, hint=None):
    raise SculptError("USAGE", message, hint) if hint else SculptError("USAGE", message)


def norm_key(key: str) -> str:
    return re.sub(r"[-_]", "", key.lower())


def split_script(text: str) -> list[list[str]]:
    commands = []
    for line in text.splitlines():
        current, token, has, quote = [], "", False, None

        def end_token():
            nonlocal token, has
            if has:
                current.append(token)  # noqa: B023  (closure is rebuilt for every line, so late binding is intended)
            token, has = "", False

        i = 0
        while i < len(line):
            c = line[i]
            if quote:
                if c == quote:
                    quote = None
                else:
                    token += c
            elif c in "\"'":
                quote, has = c, True
            elif c == "/" and line[i + 1:i + 2] == "/" and (not has or line[i - 1:i].isspace()):
                break
            elif c == ";":
                end_token()
                if current:
                    commands.append(current)
                current = []
            elif c.isspace():
                end_token()
            else:
                token += c
                has = True
            i += 1
        if quote:
            fail(f"unterminated quote in: {line.strip()}")
        end_token()
        if current:
            commands.append(current)
    return commands


_OPT = re.compile(r"^([A-Za-z][\w.\-]*)=(.*)$", re.S)


class Args:
    def __init__(self, tokens):
        self.name = (tokens[0] if tokens else "").lower()
        self.pos, self.opt, self.raw = [], {}, {}
        self.used, self.seen = set(), []
        for t in tokens[1:]:
            m = _OPT.match(t)
            if m:
                k = norm_key(m.group(1))
                self.opt[k], self.raw[k] = m.group(2), m.group(1)
            else:
                self.pos.append(t)

    def _find(self, key):
        keys = [norm_key(k) for k in key.split("|")]
        for k in keys:
            if k not in self.seen:
                self.seen.append(k)
        for k in keys:
            if k in self.opt:
                self.used.add(k)
                return self.opt[k]
        return None

    def has(self, key):
        return self._find(key) is not None

    def str(self, key, default=None):
        v = self._find(key)
        return default if v is None else v

    def num(self, key, default=None):
        v = self._find(key)
        if v is None:
            return default
        try:
            x = float(v)
        except ValueError:
            fail(f"{key.split('|')[0]}={v} is not a number")
        if x != x or x in (float("inf"), float("-inf")):
            fail(f"{key.split('|')[0]}={v} must be finite")
        return x

    def int(self, key, default=None):
        x = self.num(key, None)
        return default if x is None else int(round(x))

    def bool(self, key, default=False):
        v = self._find(key)
        return default if v is None else not re.fullmatch(r"(0|false|no|off|none)", v, re.I)

    def vec(self, key, n, default=None, broadcast=True):
        v = self._find(key)
        if v is None:
            return default
        try:
            a = [float(x) for x in re.split(r"[,\s]+", v.strip()) if x != ""]
        except ValueError:
            fail(f"{key.split('|')[0]}={v} must be {n} comma-separated numbers")
        if len(a) == 1 and broadcast and n > 1:
            return a * n
        if n and len(a) != n:
            fail(f"{key.split('|')[0]} needs {n} numbers (got {len(a)}): {v}")
        return a

    def list(self, key, default=None):
        v = self._find(key)
        return default if v is None else [x for x in re.split(r"[,\s]+", v) if x]

    def enum(self, key, allowed, default=None):
        v = self._find(key)
        if v is None:
            return default
        if v.lower() not in allowed:
            fail(f"{key.split('|')[0]}={v} - expected one of: {'|'.join(allowed)}")
        return v.lower()

    def check_unused(self):
        bad = [k for k in self.opt if k not in self.used]
        if bad:
            k = bad[0]
            near = difflib.get_close_matches(k, self.seen, 1, 0.6)
            fail(f"{self.name}: unknown key '{self.raw[k]}'" + (f" (did you mean '{near[0]}'?)" if near else "")
                 + f". Known keys: {' '.join(self.seen) or '(none)'}")
