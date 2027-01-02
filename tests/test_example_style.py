from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "examples"
COMPOSABLE_DIR = EXAMPLES_DIR / "composable"


def test_composable_example_numbers_are_unique() -> None:
    """A numbered reference in the guide should identify one example."""
    prefixes = {}
    for path in COMPOSABLE_DIR.rglob("*.py"):
        prefix = path.name.split("_", 1)[0]
        assert re.fullmatch(r"\d+[a-z]?", prefix), path
        assert prefix not in prefixes, f"Duplicate number for {path} and {prefixes.get(prefix)}"
        prefixes[prefix] = path
    for prefix, path in prefixes.items():
        if prefix[-1].isalpha():
            assert prefix[:-1] in prefixes, f"Missing main example for {path}"


def test_python_examples_compile_and_have_module_docstrings() -> None:
    """Every executable guide should be syntactically valid and self-describing."""
    for path in EXAMPLES_DIR.rglob("*.py"):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert ast.get_docstring(module), f"Missing description for {path}"


def test_capability_index_lists_every_executable_example() -> None:
    """The task-oriented index must not omit a runnable Python/config example."""
    capability_index = (ROOT / "docs" / "examples" / "capabilities.md").read_text(encoding="utf-8")
    omitted = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(EXAMPLES_DIR.rglob("*"))
        if path.is_file()
        and path.suffix in {".py", ".json", ".yaml", ".yml"}
        and path.relative_to(ROOT).as_posix() not in capability_index
    ]

    assert omitted == []


def test_documented_example_paths_exist() -> None:
    """Example paths in user documentation should remain valid after reorganizing."""
    documentation = [
        ROOT / "README.md",
        *sorted((ROOT / "docs").rglob("*.md")),
        *sorted(EXAMPLES_DIR.rglob("README.md")),
    ]
    missing: list[str] = []
    pattern = re.compile(r"examples/[A-Za-z0-9_./-]+\.(?:py|json|yaml|yml)")
    for document in documentation:
        text = document.read_text(encoding="utf-8")
        for match in pattern.findall(text):
            if not (ROOT / match).is_file():
                missing.append(f"{document.relative_to(ROOT)}: {match}")

    assert missing == []
