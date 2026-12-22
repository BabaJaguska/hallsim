"""Text files are read and written as UTF-8 whatever the terminal's locale:
a GEO matrix with an accented contributor name does not open under ``C``."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def locale_dependent_calls(tree: ast.AST) -> list[ast.Call]:
    """Text-mode opens, reads and writes that name no encoding."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if any(k.arg == "encoding" for k in node.keywords):
            continue
        func = node.func
        modes = [
            a.value
            for a in [*node.args, *(k.value for k in node.keywords)]
            if isinstance(a, ast.Constant)
            and isinstance(a.value, str)
            and re.fullmatch(r"[rwax][bt]?\+?[bt]?", a.value)
        ]
        binary = any("b" in m for m in modes)
        if isinstance(func, ast.Name) and func.id == "open":
            text = not binary
        elif isinstance(func, ast.Attribute) and func.attr == "open":
            # a bare .open() may be an archive's or an OS handle's
            text = bool(modes) and not binary
        elif isinstance(func, ast.Attribute):
            text = func.attr in ("read_text", "write_text")
        else:
            text = False
        if text:
            found.append(node)
    return found


def test_every_text_file_names_its_encoding():
    offenders = [
        f"{path.relative_to(ROOT)}:{call.lineno}"
        for folder in ("src", "demos", "scripts", "tests")
        for path in sorted((ROOT / folder).rglob("*.py"))
        for call in locale_dependent_calls(
            ast.parse(path.read_text(encoding="utf-8"))
        )
    ]
    assert offenders == []


def test_a_command_prints_beyond_ascii_in_an_ascii_locale():
    code = (
        "from hallsim.cli import simulate\n"
        "simulate.command('arrow')(lambda: print('GX \\u2190 \\u03c3'))\n"
        "simulate(['arrow'])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "LC_ALL": "C",
            "PYTHONUTF8": "0",
            "PYTHONCOERCECLOCALE": "0",
        },
        capture_output=True,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "GX \u2190 \u03c3" in done.stdout.decode("utf-8")
