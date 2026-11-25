"""Local shadow stub for RDKit.

RDKit ships syntactically broken .pyi files inside its wheel
(rdkit-stubs/Chem/rdMolDescriptors.pyi, rdmolfiles.pyi), which make mypy abort
before any per-module override applies. These shadow stubs type RDKit as Any so
strict checking stays fully active for numpy, pydantic and our own source.
Delete this tree once upstream ships parseable stubs.
"""

from typing import Any

def __getattr__(name: str) -> Any: ...
