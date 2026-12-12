"""Sandboxed vectorised expressions for `where=`: parsed with `ast`, only whitelisted names/operators are evaluated."""
import ast
import re

import numpy as np

from .args import fail

FUNCS = {"abs": np.abs, "min": np.minimum, "max": np.maximum, "sin": np.sin, "cos": np.cos, "sqrt": lambda x: np.sqrt(np.maximum(x, 0)),
         "pow": np.power, "floor": np.floor, "round": np.round, "sign": np.sign, "hypot": np.hypot, "atan2": np.arctan2,
         "clamp": lambda x, a, b: np.minimum(np.maximum(x, a), b)}
CONSTS = {"pi": np.pi, "true": True, "false": False}
BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Mod: np.mod, ast.Pow: np.power}
CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}


def compile_expr(src, variables, numeric=False):
    text = re.sub(r"(?<![<>=!])!(?!=)", " not ", src.replace("&&", " and ").replace("||", " or ")).replace("^", "**")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as e:
        fail(f"expression '{src}' is invalid: {e.msg}")

    def ev(node, env):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in CONSTS:
                return CONSTS[node.id]
            fail(f"expression '{src}': unknown name '{node.id}'. Variables: {' '.join(variables)}; functions: {' '.join(FUNCS)}")
        if isinstance(node, ast.BinOp) and type(node.op) in BIN:
            return BIN[type(node.op)](ev(node.left, env), ev(node.right, env))
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand, env)
            return -v if isinstance(node.op, ast.USub) else v if isinstance(node.op, ast.UAdd) else np.logical_not(v)
        if isinstance(node, ast.BoolOp):
            vals = [ev(v, env) for v in node.values]
            f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = vals[0]
            for v in vals[1:]:
                out = f(out, v)
            return out
        if isinstance(node, ast.Compare):
            left, out = ev(node.left, env), True
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if type(op) not in CMP:
                    fail(f"expression '{src}': unsupported comparison")
                right = ev(comp, env)
                out = np.logical_and(out, CMP[type(op)](left, right))
                left = right
            return out
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
            return FUNCS[node.func.id](*[ev(x, env) for x in node.args])
        fail(f"expression '{src}': unsupported syntax ({type(node).__name__})")

    def run(**env):
        out = np.broadcast_to(np.asarray(ev(tree, env)), np.shape(next(iter(env.values()))))
        return out.astype(float) if numeric else out.astype(bool)

    return run
