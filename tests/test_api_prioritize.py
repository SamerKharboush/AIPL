"""Prioritization tests: the confidence penalty, and flags that cannot lose provenance.

The two properties worth testing here are the two a reviewer cannot verify by reading:
that the confidence penalty actually reorders compounds (rather than being computed and
discarded), and that a ``LiabilityFlag`` is unrepresentable without the provenance that
makes it actionable.
"""

from __future__ import annotations

import pytest

from admet_api.prioritize import (
    OUT_OF_DOMAIN_FACTOR,
    PENALTY_RULE,
    WIDE_INTERVAL_FACTOR,
    CompoundPredictions,
    ConformalEvidence,
    LiabilityFlag,
    build_shortlist,
)
from admet_models.types import Prediction

ENDPOINT = "synthetic_continuous_property"


def _prediction(
    value: float,
    *,
    in_domain: bool = True,
    width: float = 1.0,
    uncertainty: float = 0.1,
    endpoint: str = ENDPOINT,
) -> Prediction:
    return Prediction(
        value=value,
        uncertainty=uncertainty,
        conformal_set=None,
        conformal_interval=(value - width / 2.0, value + width / 2.0),
        in_domain=in_domain,
        endpoint=endpoint,
        model_version="synthetic-v0",
    )


def _compound(compound_id: str, prediction: Prediction) -> CompoundPredictions:
    return CompoundPredictions(
        compound_id=compound_id,
        smiles="c1ccccc1",
        predictions=(prediction,),
    )


class TestTheConfidencePenaltyChangesTheOrder:
    def test_an_out_of_domain_best_value_loses_to_a_confident_runner_up(self) -> None:
        """The whole point of the penalty: point value alone must not win.

        ``best`` has the highest predicted value and would rank first on value alone, but
        it is out of the Applicability Domain, so it must not outrank the confident
        compound behind it.
        """
        compounds = [
            _compound("best-but-out-of-domain", _prediction(10.0, in_domain=False)),
            _compound("confident-runner-up", _prediction(9.0, in_domain=True)),
            _compound("confident-worst", _prediction(0.0, in_domain=True)),
        ]
        shortlist = build_shortlist(compounds, {ENDPOINT: 1.0}, target_coverage=0.9)
        order = [item.compound_id for item in shortlist.items]
        assert order[0] == "confident-runner-up"
        assert order.index("best-but-out-of-domain") > 0

    def test_without_the_penalty_the_same_compound_would_have_ranked_first(self) -> None:
        """Proves the test above is not passing for an unrelated reason."""
        compounds = [
            _compound("best-but-out-of-domain", _prediction(10.0, in_domain=True)),
            _compound("confident-runner-up", _prediction(9.0, in_domain=True)),
            _compound("confident-worst", _prediction(0.0, in_domain=True)),
        ]
        shortlist = build_shortlist(compounds, {ENDPOINT: 1.0}, target_coverage=0.9)
        assert shortlist.items[0].compound_id == "best-but-out-of-domain"

    def test_a_wide_conformal_interval_is_penalized(self) -> None:
        compounds = [
            _compound("wide", _prediction(10.0, width=100.0)),
            _compound("narrow", _prediction(9.5, width=0.1)),
            _compound("also-narrow", _prediction(1.0, width=0.1)),
            _compound("narrow-too", _prediction(0.0, width=0.1)),
        ]
        shortlist = build_shortlist(compounds, {ENDPOINT: 1.0}, target_coverage=0.9)
        assert shortlist.items[0].compound_id == "narrow"

    def test_the_penalty_factors_are_actually_below_one(self) -> None:
        """A penalty of 1.0 would be no penalty at all."""
        assert 0.0 < OUT_OF_DOMAIN_FACTOR < 1.0
        assert 0.0 < WIDE_INTERVAL_FACTOR < 1.0

    def test_a_negative_weight_reverses_the_preferred_direction(self) -> None:
        compounds = [
            _compound("high", _prediction(10.0)),
            _compound("low", _prediction(0.0)),
        ]
        higher_better = build_shortlist(compounds, {ENDPOINT: 1.0}, target_coverage=0.9)
        lower_better = build_shortlist(compounds, {ENDPOINT: -1.0}, target_coverage=0.9)
        assert higher_better.items[0].compound_id == "high"
        assert lower_better.items[0].compound_id == "low"

    def test_the_order_is_deterministic_under_a_tie(self) -> None:
        compounds = [
            _compound("b-tied", _prediction(5.0)),
            _compound("a-tied", _prediction(5.0)),
        ]
        first = build_shortlist(compounds, {ENDPOINT: 1.0}, target_coverage=0.9)
        second = build_shortlist(list(reversed(compounds)), {ENDPOINT: 1.0}, target_coverage=0.9)
        assert [i.compound_id for i in first.items] == [i.compound_id for i in second.items]


class TestTheShortlistShowsWhatProducedIt:
    def test_the_weights_and_the_penalty_rule_travel_with_the_ranking(self) -> None:
        shortlist = build_shortlist(
            [_compound("only", _prediction(1.0))], {ENDPOINT: 2.5}, target_coverage=0.9
        )
        assert shortlist.weights == ((ENDPOINT, 2.5),)
        assert shortlist.penalty_rule == PENALTY_RULE
        assert "out_of_domain" in shortlist.penalty_rule

    def test_weights_have_no_implicit_default(self) -> None:
        with pytest.raises(ValueError, match="weights must name exactly"):
            build_shortlist([_compound("only", _prediction(1.0))], {}, target_coverage=0.9)

    def test_a_weight_for_an_endpoint_that_was_not_predicted_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="extra"):
            build_shortlist(
                [_compound("only", _prediction(1.0))],
                {ENDPOINT: 1.0, "synthetic_unrequested": 1.0},
                target_coverage=0.9,
            )

    def test_a_zero_weight_is_refused_because_the_sign_carries_the_direction(self) -> None:
        with pytest.raises(ValueError, match="finite and non-zero"):
            build_shortlist(
                [_compound("only", _prediction(1.0))], {ENDPOINT: 0.0}, target_coverage=0.9
            )

    def test_an_empty_library_cannot_be_prioritized(self) -> None:
        with pytest.raises(ValueError, match="empty library"):
            build_shortlist([], {ENDPOINT: 1.0}, target_coverage=0.9)


class TestOutOfDomainIsVisibleNotOnlyScoredDown:
    def test_an_out_of_domain_compound_is_marked_and_flagged(self) -> None:
        compounds = [
            _compound("planted-out-of-domain", _prediction(5.0, in_domain=False)),
            _compound("in-domain", _prediction(4.0, in_domain=True)),
        ]
        shortlist = build_shortlist(compounds, {ENDPOINT: 1.0}, target_coverage=0.9)
        marked = {item.compound_id: item.out_of_domain for item in shortlist.items}
        assert marked == {"planted-out-of-domain": True, "in-domain": False}

        flags = [flag for item in shortlist.items for flag in item.flags]
        reasons = {flag.compound_id: flag.reasons for flag in flags}
        assert "out_of_applicability_domain" in reasons["planted-out-of-domain"]
        assert "in-domain" not in reasons


class TestALiabilityFlagCannotLoseItsProvenance:
    def _flag(self, **overrides: object) -> LiabilityFlag:
        base: dict[str, object] = {
            "compound_id": "row-0",
            "endpoint": ENDPOINT,
            "predicted_value": 1.0,
            "uncertainty": 0.1,
            "evidence": ConformalEvidence(
                target_coverage=0.9, conformal_set=None, conformal_interval=(0.5, 1.5)
            ),
            "in_domain": False,
            "model_version": "synthetic-v0",
            "reasons": ("out_of_applicability_domain",),
        }
        base.update(overrides)
        return LiabilityFlag(**base)  # type: ignore[arg-type]

    def test_a_complete_flag_is_constructible(self) -> None:
        assert self._flag().to_dict()["model_version"] == "synthetic-v0"

    def test_a_flag_without_an_endpoint_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must name its endpoint"):
            self._flag(endpoint="  ")

    def test_a_flag_without_a_model_version_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must name the model version"):
            self._flag(model_version="")

    def test_a_flag_that_states_no_reason_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must state why"):
            self._flag(reasons=())

    def test_a_flag_carries_its_conformal_evidence_and_target_coverage(self) -> None:
        blob = self._flag().to_dict()
        assert blob["conformal"]["target_coverage"] == 0.9
        assert blob["conformal"]["conformal_interval"] == [0.5, 1.5]

    def test_conformal_evidence_needs_exactly_one_form(self) -> None:
        """Non-negotiable 2 at the type level: no prediction without an interval or set."""
        with pytest.raises(ValueError, match="exactly one"):
            ConformalEvidence(target_coverage=0.9, conformal_set=None, conformal_interval=None)
        with pytest.raises(ValueError, match="exactly one"):
            ConformalEvidence(
                target_coverage=0.9,
                conformal_set=frozenset({0, 1}),
                conformal_interval=(0.0, 1.0),
            )

    def test_an_inverted_interval_is_refused(self) -> None:
        with pytest.raises(ValueError, match="invalid conformal interval"):
            ConformalEvidence(
                target_coverage=0.9, conformal_set=None, conformal_interval=(1.0, 0.0)
            )

    def test_a_target_coverage_outside_the_open_unit_interval_is_refused(self) -> None:
        with pytest.raises(ValueError, match="target coverage"):
            ConformalEvidence(
                target_coverage=1.0, conformal_set=None, conformal_interval=(0.0, 1.0)
            )
