"""Test-scale Branch B capacity configuration, supplied explicitly by the suite.

Ticket 06: these values buy a fast test suite; they are not a shipped default and must
never be imported from ``src``. A real run states the values chosen by nested CV.
"""

TEST_SCALE_LGBM_PARAMS: dict[str, int] = {"n_estimators": 25, "num_leaves": 7}
