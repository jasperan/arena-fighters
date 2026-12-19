"""Architecture checks for invariants no behavioural test would notice breaking.

Stable-Baselines3 ``.zip`` checkpoints are cloudpickle payloads: loading one
executes whatever the file contains. The repo therefore deserializes
checkpoints in exactly one place, ``load_trusted_ppo_checkpoint`` in
``scripts/train.py``, which refuses to load unless a trust manifest (or the
explicit legacy override) vouches for the file. These checks scan the source
so a new loader, or a call site that hard-codes the override, fails here.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    [*(ROOT / "src" / "arena_fighters").glob("*.py"), *(ROOT / "scripts").glob("*.py")]
)

GATE_FILE = "scripts/train.py"
GATE_FUNCTION = "load_trusted_ppo_checkpoint"
# Functions that take the "load without a manifest" override. Their callers must
# forward the CLI choice; none may default it on or hard-code it.
GATED_CALLS = {"load_trusted_ppo_checkpoint", "verify_checkpoint_trust"}
OVERRIDE_PARAMS = {"allow_unverified", "allow_unverified_checkpoints"}
OVERRIDE_FLAG = "--allow-unverified-checkpoints"

DESERIALIZER_MODULES = {
    "stable_baselines3",
    "torch",
    "pickle",
    "cloudpickle",
    "dill",
    "joblib",
}
DESERIALIZER_FUNCTIONS = {
    "load",
    "loads",
    "load_from_zip_file",
    "load_from_pkl",
    "load_from_vector",
}


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Map every locally bound import name to its fully qualified name."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                local = item.asname or item.name.split(".")[0]
                names[local] = item.name if item.asname else local
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for item in node.names:
                names[item.asname or item.name] = f"{node.module}.{item.name}"
    return names


def _dotted(func: ast.expr, aliases: dict[str, str]) -> str | None:
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    parts.append(aliases.get(func.id, func.id))
    return ".".join(reversed(parts))


class _CallScan(ast.NodeVisitor):
    """Collect (line, dotted name, enclosing function) for every call."""

    def __init__(self, aliases: dict[str, str]):
        self.aliases = aliases
        self.scope: list[str] = []
        self.calls: list[tuple[int, str, str | None]] = []

    def _function(self, node: ast.AST) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Call(self, node: ast.Call) -> None:
        dotted = _dotted(node.func, self.aliases)
        if dotted:
            self.calls.append((node.lineno, dotted, self.scope[-1] if self.scope else None))
        self.generic_visit(node)


def _scan(path: Path) -> list[tuple[int, str, str | None]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    scan = _CallScan(_aliases(tree))
    scan.visit(tree)
    return scan.calls


def test_checkpoints_are_deserialized_only_by_the_trust_gate():
    deserializers = []
    for path in SOURCES:
        for line, dotted, function in _scan(path):
            module, _, name = dotted.rpartition(".")
            if module.split(".")[0] in DESERIALIZER_MODULES and name in DESERIALIZER_FUNCTIONS:
                deserializers.append((_rel(path), function, line, dotted))

    allowed = [d for d in deserializers if d[:2] == (GATE_FILE, GATE_FUNCTION)]
    rogue = [d for d in deserializers if d not in allowed]

    assert allowed, (
        f"no deserializer call found inside {GATE_FUNCTION} in {GATE_FILE}; if the "
        "loader moved, update GATE_FILE/GATE_FUNCTION here deliberately"
    )
    assert not rogue, (
        "Checkpoints may be loaded only through "
        f"{GATE_FUNCTION}() so the trust manifest is checked before anything is "
        f"deserialized; found direct deserialization at {rogue}"
    )


def test_unverified_override_is_never_hardcoded():
    violations = []
    flag_declared = False
    for path in SOURCES:
        tree = ast.parse(path.read_text(), filename=str(path))
        violations += _override_violations(path, tree)
        flag_declared |= any(
            isinstance(node, ast.Call) and _is_override_flag(node) for node in ast.walk(tree)
        )

    assert flag_declared, f"{OVERRIDE_FLAG} not found in any parser; update OVERRIDE_FLAG here deliberately"
    assert not violations, (
        "The unverified-checkpoint override is for known-local legacy files only: it must "
        "be an explicit CLI choice that callers forward, never a default or a constant: "
        f"{violations}"
    )


def _override_violations(path: Path, tree: ast.AST) -> list[str]:
    where = _rel(path)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = (_dotted(node.func, {}) or "").rpartition(".")[2]
            if callee in GATED_CALLS:
                found += [
                    f"{where}:{node.lineno} passes {kw.arg}=True"
                    for kw in node.keywords
                    if kw.arg in OVERRIDE_PARAMS and _is_true(kw.value)
                ]
            elif callee == "add_argument" and _is_override_flag(node):
                options = {kw.arg: kw.value for kw in node.keywords}
                action = options.get("action")
                if not (isinstance(action, ast.Constant) and action.value == "store_true"):
                    found.append(f"{where}:{node.lineno} {OVERRIDE_FLAG} is not store_true")
                if "default" in options and _is_true(options["default"]):
                    found.append(f"{where}:{node.lineno} {OVERRIDE_FLAG} defaults on")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            positional = [*args.posonlyargs, *args.args]
            defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
            for arg, default in [*zip(positional, defaults), *zip(args.kwonlyargs, args.kw_defaults)]:
                if arg.arg in OVERRIDE_PARAMS and default is not None and _is_true(default):
                    found.append(f"{where}:{node.lineno} {node.name}({arg.arg}=True)")
    return found


def _is_true(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_override_flag(node: ast.Call) -> bool:
    return any(isinstance(arg, ast.Constant) and arg.value == OVERRIDE_FLAG for arg in node.args)
