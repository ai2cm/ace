"""Enforce that ``dacite`` is only imported via ``fme.core.dacite``.

Every ``fme/`` module other than the facade must use ``fme.core.dacite``
rather than importing ``dacite`` directly, so that every config load gets the
facade's tagged-union dispatch.
"""

import ast
import os
from pathlib import Path

_ALLOWED = {"fme/core/dacite.py"}

_FME_ROOT = Path(__file__).resolve().parents[1]  # fme/


def _is_dacite(module: str) -> bool:
    return module == "dacite" or module.startswith("dacite.")


def _collect_violators() -> list[str]:
    violators = []
    for dirpath, _dirnames, filenames in os.walk(_FME_ROOT):
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, _FME_ROOT.parent)  # relative to fme/..
            if rel in _ALLOWED:
                continue
            try:
                tree = ast.parse(Path(full).read_text(), filename=full)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(_is_dacite(alias.name) for alias in node.names):
                        violators.append(f"{rel}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module and _is_dacite(node.module):
                        violators.append(f"{rel}:{node.lineno}")
    return sorted(violators)


def test_no_direct_dacite_imports():
    """Files other than fme/core/dacite.py must not import dacite directly."""
    violators = _collect_violators()
    assert violators == [], (
        "The following files import dacite directly instead of using "
        "fme.core.dacite:\n  " + "\n  ".join(violators)
    )
