"""Test module boundaries: trustbioeval must not import chemops.

This test inspects the source tree directly, not just trying an import.
"""

import ast
from pathlib import Path


def _get_all_imports(filepath: Path) -> set[str]:
    """Parse a Python file and return all imported module names."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


class TestTrustbioevalBoundary:
    """trustbioeval must NOT import chemops."""

    def test_no_chemops_imports_in_source(self) -> None:
        src_dir = Path(__file__).parent.parent / "src" / "trustbioeval"
        violations: list[str] = []
        for py_file in src_dir.rglob("*.py"):
            imports = _get_all_imports(py_file)
            chemops_imports = [imp for imp in imports if "chemops" in imp]
            if chemops_imports:
                violations.append(f"{py_file.name}: {chemops_imports}")

        assert not violations, "trustbioeval must not import chemops. Found:\n" + "\n".join(
            violations
        )

    def test_no_chemops_imports_in_type_hints(self) -> None:
        """Check TYPE_CHECKING imports too — they still create a dependency."""
        src_dir = Path(__file__).parent.parent / "src" / "trustbioeval"
        violations: list[str] = []
        for py_file in src_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            # Check for chemops in any import statement, including under TYPE_CHECKING
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.module and "chemops" in node.module:
                        violations.append(f"{py_file.name}: from {node.module}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if "chemops" in alias.name:
                            violations.append(f"{py_file.name}: import {alias.name}")

        assert not violations, (
            "trustbioeval must not import chemops (even in type hints). Found:\n"
            + "\n".join(violations)
        )
