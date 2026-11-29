"""Curation of third-party raw corpora into pinned endpoint CSVs.

Nothing in this package computes a metric or a chemistry value: chemistry comes from
``chemops``, digests from ``trustbioeval.digest``.  Curation is deliberately a separate
step from the campaign, so the corpus a result is pinned to is a file on disk with a
recorded digest rather than a transformation that happens inside a run.
"""
