"""The modules import only downward (the layers in pyproject.toml)."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_import_contracts_are_kept():
    # In a separate process: lint_imports() configures logging with
    # dictConfig, which disables the loggers already created (clip_tools').
    code = (
        "import sys; from importlinter.cli import lint_imports; "
        "sys.exit(lint_imports(no_cache=True))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_module_is_in_a_layer():
    # A module left out of the layers is not checked at all.
    layered = set(
        re.findall(r"clip_tools\.(\w+)", (ROOT / "pyproject.toml").read_text())
    )
    package = ROOT / "clip_tools"
    modules = {p.stem for p in package.glob("*.py") if p.stem != "__init__"}
    modules |= {p.parent.name for p in package.glob("*/__init__.py")}
    assert modules <= layered, sorted(modules - layered)
