"""Docs that tell people (and coding agents) how to run this repo must not drift.

``scripts/train.py`` alone has 80+ options and 19 modes, and the README and
``docs/`` playbooks quote them in shell blocks. A renamed flag or a removed mode
silently turns those commands into errors, so every quoted command is checked
against the argparse declarations in ``scripts/``. The text kept for coding agents
(CLAUDE.md and friends) is checked for paths that no longer exist.
"""

from __future__ import annotations

import ast
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Documents whose shell blocks and `--flags` quote the CLI.
COMMAND_DOCS = ("README.md", "CLAUDE.md", "docs/experiments.md", "docs/long_run_protocol.md")
# Agent-facing text; optional files are skipped when absent.
AGENT_TEXT = (
    "CLAUDE.md",
    "GOAL.md",
    "docs/autonomous_improvement_backlog.md",
    "docs/improvement-log.md",
)
# Run output directories are gitignored, so they do not exist in a fresh checkout.
GENERATED_PREFIXES = ("checkpoints/", "evals/", "replays/", "renders/", "tb_logs/", ".venv/")


def _cli_declarations() -> dict[str, tuple[set[str], set[str] | None]]:
    """Per script: its long options and the choices of ``--mode`` (if any)."""
    scripts = {}
    for script in sorted((ROOT / "scripts").glob("*.py")):
        options: set[str] = set()
        modes: set[str] | None = None
        for node in ast.walk(ast.parse(script.read_text(), filename=str(script))):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue
            names = [
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("--")
            ]
            options.update(names)
            if "--mode" in names:
                for kw in node.keywords:
                    if kw.arg == "choices":
                        modes = {elt.value for elt in kw.value.elts}
        scripts[script.name] = (options, modes)
    return scripts


def _shell_commands(markdown: str):
    """Shell-block lines plus inline `code spans` that run a repo script."""
    for block in re.findall(r"```(?:bash|sh|shell)?\n(.*?)```", markdown, flags=re.S):
        for line in re.sub(r"\\\n\s*", " ", block).splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                yield line
    for span in re.findall(r"`([^`\n]+)`", markdown):
        if re.search(r"\bscripts/\w+\.py\b", span):
            yield span


def test_documented_commands_match_the_cli_parsers():
    cli = _cli_declarations()
    every_option = set().union(*(options for options, _ in cli.values()))
    assert "--mode" in cli["train.py"][0] and cli["train.py"][1], "failed to read train.py's parser"

    problems = []
    checked = 0
    for doc in COMMAND_DOCS:
        markdown = (ROOT / doc).read_text()
        for line in _shell_commands(markdown):
            try:
                tokens = shlex.split(line)
            except ValueError as error:
                problems.append(f"{doc}: cannot parse `{line[:60]}`: {error}")
                continue
            script = next(
                (Path(t).name for t in tokens if re.fullmatch(r"(\./)?scripts/\w+\.py", t)), None
            )
            if script is None:
                continue
            checked += 1
            if script not in cli:
                problems.append(f"{doc}: no such script {script}: {line[:70]}")
                continue
            options, modes = cli[script]
            for index, token in enumerate(tokens):
                flag, _, inline_value = token.partition("=")
                if not flag.startswith("--"):
                    continue
                if flag not in options:
                    problems.append(f"{doc}: {script} has no option {flag}")
                elif flag == "--mode" and modes is not None:
                    value = inline_value or (tokens[index + 1] if index + 1 < len(tokens) else "")
                    if value not in modes:
                        problems.append(f"{doc}: {script} has no mode {value!r}")
        for flag in re.findall(r"`(--[a-z0-9][a-z0-9-]*)(?:[ =][^`]*)?`", markdown):
            if flag not in every_option:
                problems.append(f"{doc}: no script declares {flag}")

    assert checked, "no `scripts/*.py` command found in the docs; the scan is broken"
    assert not problems, "Docs quote CLI that scripts/ no longer accepts:\n" + "\n".join(
        sorted(set(problems))
    )


def _path_like(span: str) -> bool:
    if span.startswith(("--", "/", "~")) or span.startswith(GENERATED_PREFIXES):
        return False
    if any(ch in span for ch in " *<>$(){}[]=:,'\"|") or "://" in span:
        return False
    return "/" in span or span.endswith((".py", ".md", ".toml", ".lock", ".json", ".yml"))


def test_agent_text_names_only_paths_that_exist():
    texts = [doc for doc in AGENT_TEXT if (ROOT / doc).exists()]
    assert "CLAUDE.md" in texts

    missing = []
    for doc in texts:
        for span in re.findall(r"`([^`\n]+)`", (ROOT / doc).read_text()):
            if _path_like(span) and not (ROOT / span).exists():
                missing.append(f"{doc}: `{span}`")

    # Code and tests also point readers at docs; a deleted doc must not leave pointers.
    sources = [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py")]
    for source in sorted(sources):
        if source.name == Path(__file__).name:
            continue
        for ref in re.findall(r"\bdocs/[\w.-]+\.md\b", source.read_text()):
            if not (ROOT / ref).exists():
                missing.append(f"{source.relative_to(ROOT)}: {ref}")

    assert not missing, "Agent-facing text points at files that do not exist:\n" + "\n".join(
        missing
    )
