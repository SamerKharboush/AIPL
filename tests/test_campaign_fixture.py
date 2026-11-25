"""The synthetic pool must be able to satisfy the protocol it is used to test."""

from __future__ import annotations

from admet_models.types import TaskType
from chemops.identity import structure_key
from chemops.scaffolds import bemis_murcko_scaffold
from chemops.standardize import standardize
from chemops.types import _Accepted
from tests.fixtures.synthetic_campaign import (
    _CORE_TEMPLATES,
    _DECORATIONS,
    pool_statistics,
    synthetic_corpus,
)


def test_generated_pool_is_valid_and_scaffold_diverse() -> None:
    """A malformed decoration must fail loudly; an acyclic pool must not slip through."""
    assert len(_CORE_TEMPLATES) * len(_DECORATIONS) >= 500
    for template in _CORE_TEMPLATES:
        for decoration in _DECORATIONS:
            smiles = template.format(s=decoration)
            result = standardize(smiles)
            assert isinstance(result, _Accepted), f"bad generated SMILES: {smiles!r}"
            assert bemis_murcko_scaffold(result.structure), f"acyclic generated SMILES: {smiles!r}"
            assert structure_key(result.structure).full

    n_scaffolds, acyclic_fraction = pool_statistics()
    assert n_scaffolds >= 20
    assert acyclic_fraction == 0.0


def test_corpus_is_balanced_and_ring_bearing() -> None:
    corpus = synthetic_corpus(seed=101, n_rows=160, task_type=TaskType.BINARY)
    assert len(corpus.rows) == 160
    labels = [row.label for row in corpus.rows]
    assert all(label in (0.0, 1.0) for label in labels)
    assert 0 < sum(labels) < len(labels), "synthetic labels collapsed to one class"
    for row in corpus.rows:
        result = standardize(row.smiles)
        assert isinstance(result, _Accepted), f"corpus SMILES rejected: {row.smiles!r}"
        assert bemis_murcko_scaffold(result.structure), f"acyclic corpus row: {row.smiles!r}"
