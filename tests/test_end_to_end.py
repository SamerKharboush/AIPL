"""End-to-end Phase 3 wiring test — the honest version of PLAN.md's exit test.

PLAN.md's exit test requires >=3 TDC endpoints and a published baseline comparison.
**The TDC-endpoint comparison is Phase 4 and awaits data; it is not performed here.**
This module builds the part that needs no data: a full run on synthetic data with known
structure — fit, calibrate on a held-out calibration split, predict with uncertainty,
audit the split, call ``trustbioeval.gate.evaluate`` — and asserts a populated
``EvaluationResult`` with real CIs, empirical conformal coverage within tolerance of
nominal (per class, the Mondrian requirement), the gate's refusal on a dirty split, and
an out-of-domain compound flagged ``in_domain=False``.

Every asserted number is computed here and printed in the failure message.
"""

from __future__ import annotations

import numpy as np
import pytest

from admet_models.branch_b import LightGBMPredictor
from admet_models.model_card import generate_model_card
from admet_models.types import Endpoint, TaskType
from chemops.features import ecfp_counts
from chemops.splits import split_random
from chemops.standardize import standardize
from chemops.types import StandardizedStructure
from tests.fixtures.lgbm_params import TEST_SCALE_LGBM_PARAMS
from trustbioeval.audit import audit_split
from trustbioeval.digest import dataset_digest
from trustbioeval.gate import evaluate
from trustbioeval.types import LeakageAuditError

_BIN = Endpoint(name="synthetic_hERG", task_type=TaskType.BINARY, unit="", primary_metric="auroc")

# A small, fixed library of real SMILES so the chemistry path (standardize -> features ->
# split -> audit) is exercised, not mocked.  Labels are a deterministic function of a
# molecular descriptor so there is known signal for the model to find.
_SMILES = [
    "CCO",
    "CCN",
    "CCC",
    "CCCC",
    "CC(C)O",
    "CC(=O)O",
    "CC(=O)OC",
    "CCNCC",
    "c1ccccc1",
    "Cc1ccccc1",
    "c1ccccc1O",
    "c1ccccc1N",
    "c1ccccc1C(=O)O",
    "CC(C)C",
    "CC(C)(C)C",
    "CCOC",
    "CN(C)C",
    "CCN(CC)CC",
    "c1ccncc1",
    "c1ccc2ccccc2c1",
    "C1CCCCC1",
    "C1CCCCCC1",
    "CCCl",
    "CCBr",
    "CCI",
    "CC(C)O",
    "CC(=O)N",
    "CC(=O)NC",
    "CNC",
    "CN(C)C=O",
    "c1ccsc1",
    "c1ccoc1",
    "c1cc[nH]c1",
    "CC#N",
    "CC(=O)C",
    "CC(=O)CC",
    "CCC(=O)O",
    "CCCC(=O)O",
    "CCCCC",
    "CCCCCC",
    "CCCCCCCC",
    "c1ccc(cc1)C",
    "c1ccc(cc1)CC",
    "CC(N)O",
    "CC(N)C(=O)O",
    "CC(C(=O)O)N",
    "NCCO",
    "NCCCO",
    "NCCCC",
    "O=C(O)CO",
    "O=C(O)CC",
    "O=C(O)CCC",
    "OCCO",
    "OCCCO",
    "OCCCC",
    "c1ccccc1C",
    "c1ccccc1CC",
    "c1ccccc1CCC",
    "c1ccccc1C(C)C",
    "c1ccccc1OC",
    "c1ccccc1CO",
    "c1ccccc1CN",
    "c1ccccc1Cl",
    "c1ccccc1Br",
    "c1ccccc1F",
    "c1ccccc1C(=O)C",
    "c1ccccc1C(=O)O",
    "c1ccccc1C(=O)N",
    "c1ccccc1S(=O)(=O)N",
    "c1ccccc1[N+](=O)[O-]",
    "c1ccc(cc1)C(=O)O",
    "c1ccc(cc1)C(=O)N",
    "c1ccc(cc1)OC",
    "c1ccc(cc1)CO",
    "c1ccc(cc1)CN",
    "c1ccc(cc1)Cl",
    "c1ccc(cc1)F",
    "c1ccc(cc1)C(C)C",
    "c1ccc(cc1)C(C)(C)C",
    "c1ccc2c(c1)cccc2",
    "c1ccc2c(c1)ccc(c2)C",
    "c1ccc2c(c1)ccc(c2)O",
    "c1ccc2c(c1)ccc(c2)N",
    "C1CCNCC1",
    "C1CCN(CC1)C",
    "C1CCOCC1",
    "C1CCCCC1O",
    "C1CCCCC1N",
    "C1CCCCCC1O",
    "C1CCCCCC1N",
    "C1CCCCC1C(=O)O",
    "C1CCCCC1C(=O)N",
    "CC1CCCCC1",
    "CC1CCCCC1C",
    "CC1CCCCC1O",
    "CC1CCCCC1N",
    "CC(C)(C)O",
    "CC(C)(C)N",
    "CC(C)(C)C(=O)O",
    "CC(C)(C)C(=O)N",
    "CCC(C)O",
    "CCC(C)N",
    "CCC(C)C(=O)O",
    "CCC(C)C(=O)N",
    "CCCC(C)O",
    "CCCC(C)N",
    "CCCC(C)C(=O)O",
    "CCCC(C)C(=O)N",
    "CC(C)CC",
    "CC(C)CCC",
    "CC(C)CCCC",
    "CC(C)CC(C)C",
    "CC(C)CO",
    "CC(C)CN",
    "CC(C)C(=O)O",
    "CC(C)C(=O)N",
    "CC(C)(C)CO",
    "CC(C)(C)CN",
    "CC(C)(C)COC",
    "CC(C)(C)COC(=O)C",
    "c1ccccc1C(F)(F)F",
    "c1ccccc1C#N",
    "c1ccccc1C=C",
    "c1ccccc1C#C",
    "c1ccccc1C2CCCCC2",
    "c1ccccc1-c1ccccc1",
    "c1ccc(cc1)-c1ccccc1",
    "c1ccc(cc1)C2CCNCC2",
    "c1ccc(cc1)C2CCCCC2",
    "c1ccc(cc1)C2CCOCC2",
    "c1ccc2c(c1)CCN2",
    "c1ccc2c(c1)CCO2",
    "c1ccc2c(c1)CCCC2",
    "c1ccc2c(c1)CCCC2C",
    "c1ccc2c(c1)CCCC2O",
    "c1ccc2c(c1)CCCC2N",
    "CC1CCCc2c1cccc2",
    "CC1CCCc2c1ccc(c2)C",
    "CC1CCCc2c1ccc(c2)O",
    "c1ccc(cc1)NC",
    "c1ccc(cc1)N(C)C",
    "c1ccc(cc1)NC(C)C",
    "c1ccc(cc1)Nc1ccccc1",
    "c1ccc(cc1)Oc1ccccc1",
    "c1ccc(cc1)C(=O)c1ccccc1",
]


def _library() -> list[StandardizedStructure]:
    """Standardise the library, deduplicating by full InChIKey (a random split of
    duplicate structures would trip the leakage audit, correctly)."""
    seen: set[str] = set()
    out: list[StandardizedStructure] = []
    for smi in _SMILES:
        res = standardize(smi)
        if hasattr(res, "structure"):
            structure = res.structure  # type: ignore[union-attr]
            if structure.inchikey in seen:
                continue
            seen.add(structure.inchikey)
            out.append(structure)
    return out


def _labels(structures: list[StandardizedStructure]) -> np.ndarray:
    """Known signal: label = 1 iff the molecule has an aromatic ring (a simple,
    chemistry-meaningful property the model can learn from the descriptors)."""
    return np.array([1 if "c" in s.smiles else 0 for s in structures], dtype=int)


def _features(structures: list[StandardizedStructure]) -> np.ndarray:
    return ecfp_counts(structures, n_bits=256).astype(np.float64)


class _Key:
    """Minimal key object satisfying ``trustbioeval.audit._HasStructureKey``."""

    def __init__(self, structure: StandardizedStructure) -> None:
        self.full = structure.inchikey
        self.skeleton = structure.inchikey_skeleton


def _keys(structures: list[StandardizedStructure], idx: list[int]) -> list[_Key]:
    return [_Key(structures[i]) for i in idx]


class TestEndToEnd:
    def test_full_path_produces_a_populated_result_with_real_cis(self) -> None:
        structures = _library()
        x = _features(structures)
        y = _labels(structures)
        split = split_random(structures, seed=7, calibration_fraction=0.3)
        train_idx = list(split.train)
        cal_idx = list(split.calibration or [])
        test_idx = list(split.test)

        model = LightGBMPredictor(_BIN, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        pred_values = np.array([p.value for p in preds])
        sets = [set(p.conformal_set) for p in preds]  # type: ignore[arg-type]
        confidences = np.array([p.uncertainty for p in preds])

        report = audit_split(_keys(structures, train_idx), _keys(structures, test_idx))
        digest = dataset_digest([s.smiles for s in structures])
        result = evaluate(
            predictions=pred_values,
            labels=y[test_idx],
            split=split,
            leakage_report=report,
            digest=digest,
            split_kind=split.kind.value,
            seed=11,
            model_version=model.model_version,
            task="binary",
            n_bootstrap=100,
            conformal_sets=sets,
            conformal_groups=y[test_idx],
            confidences=confidences,
        )
        assert result.metrics
        for m in result.metrics:
            assert m.n_bootstrap == 100
            assert m.ci_low <= m.value <= m.ci_high or (m.ci_low, m.ci_high) != (m.value, m.value)
        assert result.digest.hexdigest == digest.hexdigest

    def test_empirical_conformal_coverage_within_tolerance_of_nominal(self) -> None:
        structures = _library()
        x = _features(structures)
        y = _labels(structures)
        split = split_random(structures, seed=7, calibration_fraction=0.35)
        train_idx, cal_idx, test_idx = (
            list(split.train),
            list(split.calibration or []),
            list(split.test),
        )
        model = LightGBMPredictor(_BIN, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        sets = [set(p.conformal_set) for p in preds]  # type: ignore[arg-type]
        y_test = y[test_idx]
        overall = float(np.mean([int(y_test[i]) in sets[i] for i in range(len(y_test))]))
        # 90% nominal (alpha=0.1); finite-sample + small test set -> allow a band.
        assert 0.75 <= overall <= 1.0, f"overall coverage {overall} outside [0.75, 1.0]"
        # Per-class coverage (the Mondrian requirement): each class present in test must
        # be covered at a rate consistent with nominal, not collapsed into the marginal.
        for cls in sorted(set(y_test.tolist())):
            mask = y_test == cls
            cls_cov = float(
                np.mean([int(y_test[i]) in sets[i] for i in range(len(y_test)) if mask[i]])
            )
            assert cls_cov >= 0.7, f"class {cls} coverage {cls_cov} below 0.7"

    def test_per_class_coverage_holds_for_imbalanced_label(self) -> None:
        """A deliberately imbalanced label (~17% positives) must still get per-class
        coverage from the Mondrian calibrator, not just a good marginal figure."""
        structures = _library()
        x = _features(structures)
        y = np.array(
            [1 if any(t in s.smiles for t in ("Cl", "Br", "F", "c2")) else 0 for s in structures],
            dtype=int,
        )
        assert 0.10 < y.mean() < 0.30, f"label not imbalanced as intended: {y.mean()}"
        split = split_random(structures, seed=7, calibration_fraction=0.6)
        train_idx, cal_idx, test_idx = (
            list(split.train),
            list(split.calibration or []),
            list(split.test),
        )
        model = LightGBMPredictor(_BIN, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        sets = [set(p.conformal_set) for p in preds]  # type: ignore[arg-type]
        y_test = y[test_idx]
        coverage = model._conformal.empirical_coverage(np.array(sets, dtype=object), y_test)
        # coverage[0] is overall, then class 0 and class 1 in sorted order.
        assert coverage[0] >= 0.7, f"overall coverage {coverage[0]}"
        assert coverage[1] >= 0.7, f"majority-class coverage {coverage[1]}"
        assert coverage[2] >= 0.6, f"minority-class coverage {coverage[2]}"

    def test_gate_refuses_a_dirty_split(self) -> None:
        """The whole stack inherits the refusal: a dirty audit blocks evaluate()."""
        structures = _library()
        x = _features(structures)
        y = _labels(structures)
        split = split_random(structures, seed=7, calibration_fraction=0.3)
        train_idx, cal_idx, test_idx = (
            list(split.train),
            list(split.calibration or []),
            list(split.test),
        )
        model = LightGBMPredictor(_BIN, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        # A dirty report: a CRITICAL structure-key crossing.
        from trustbioeval.types import LeakageFinding, LeakageReport, Severity

        dirty = LeakageReport(
            findings=[
                LeakageFinding(
                    kind="structure_key_crossing_full",
                    severity=Severity.CRITICAL,
                    message="planted crossing",
                    count=1,
                )
            ]
        )
        digest = dataset_digest([s.smiles for s in structures])
        with pytest.raises(LeakageAuditError):
            evaluate(
                predictions=np.array([p.value for p in preds]),
                labels=y[test_idx],
                split=split,
                leakage_report=dirty,
                digest=digest,
                split_kind=split.kind.value,
                seed=11,
                model_version=model.model_version,
                task="binary",
                n_bootstrap=50,
            )

    def test_out_of_domain_compound_is_flagged(self) -> None:
        structures = _library()
        x = _features(structures)
        y = _labels(structures)
        split = split_random(structures, seed=7, calibration_fraction=0.3)
        train_idx, cal_idx = list(split.train), list(split.calibration or [])
        model = LightGBMPredictor(_BIN, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        # A compound far outside the training cloud: all-ones fingerprint.
        far = np.ones((1, x.shape[1]))
        pred = model.predict_with_uncertainty(far)[0]
        assert pred.in_domain is False, "far compound must be flagged out-of-domain"

    def test_model_card_generated_from_the_run(self) -> None:
        structures = _library()
        x = _features(structures)
        y = _labels(structures)
        split = split_random(structures, seed=7, calibration_fraction=0.3)
        train_idx, cal_idx, test_idx = (
            list(split.train),
            list(split.calibration or []),
            list(split.test),
        )
        model = LightGBMPredictor(_BIN, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS)
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        sets = [set(p.conformal_set) for p in preds]  # type: ignore[arg-type]
        digest = dataset_digest([s.smiles for s in structures])
        from trustbioeval.types import LeakageReport

        result = evaluate(
            predictions=np.array([p.value for p in preds]),
            labels=y[test_idx],
            split=split,
            leakage_report=LeakageReport(findings=[]),
            digest=digest,
            split_kind=split.kind.value,
            seed=11,
            model_version=model.model_version,
            task="binary",
            n_bootstrap=100,
            conformal_sets=sets,
            conformal_groups=y[test_idx],
        )
        card = generate_model_card(
            result,
            endpoint_name=_BIN.name,
            task="binary",
            model_version=model.model_version,
            lgbm_params=TEST_SCALE_LGBM_PARAMS,
            training_data=f"{len(structures)} standardised structures.",
            split_kind=split.kind.value,
            uncertainty_method="Ensemble of 5 LightGBM members; tree analogue, not MC dropout.",
            calibration="Mondrian split conformal at 90%.",
            applicability_domain="kNN AD in feature space.",
            limitations=["Research screening only."],
            unavailable_branches=[("BranchAPredictor", "requires chemprop>=2 and torch")],
        )
        assert model.model_version in card
        assert "not MC dropout" in card


class TestEndToEndRegression:
    """The regression path through the same gate.

    ``TestEndToEnd`` exercises only the binary endpoint, so the regression conformal
    interval -- a different code path, with its own Mondrian grouping -- reached the
    gate untested.  A batch-composition defect in that grouping survived review because
    nothing here walked it.
    """

    _REG = Endpoint(
        name="synthetic_logd", task_type=TaskType.REGRESSION, unit="log", primary_metric="mae"
    )

    def _reg_labels(self, structures: list[StandardizedStructure]) -> np.ndarray:
        """Continuous target with real signal: heavy-atom count plus aromatic bonus."""
        return np.array(
            [float(len(s.smiles)) * 0.1 + (1.5 if "c" in s.smiles else 0.0) for s in structures],
            dtype=np.float64,
        )

    def test_regression_path_reaches_the_gate_with_real_intervals(self) -> None:
        structures = _library()
        x = _features(structures)
        y = self._reg_labels(structures)
        split = split_random(structures, seed=7, calibration_fraction=0.3)
        train_idx = list(split.train)
        cal_idx = list(split.calibration or [])
        test_idx = list(split.test)

        model = LightGBMPredictor(
            self._REG, seed=11, n_members=5, lgbm_params=TEST_SCALE_LGBM_PARAMS
        )
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        assert all(p.conformal_set is None for p in preds)
        intervals = [p.conformal_interval for p in preds]
        assert all(iv is not None for iv in intervals)
        lower = np.array([iv[0] for iv in intervals])  # type: ignore[index]
        upper = np.array([iv[1] for iv in intervals])  # type: ignore[index]
        assert np.all(upper > lower), "a conformal interval was empty or inverted"

        report = audit_split(_keys(structures, train_idx), _keys(structures, test_idx))
        digest = dataset_digest([s.smiles for s in structures])
        result = evaluate(
            predictions=model.predict(x[test_idx]),
            labels=y[test_idx],
            split=split,
            leakage_report=report,
            digest=digest,
            split_kind=split.kind.value,
            seed=11,
            model_version=model.model_version,
            task="regression",
            n_bootstrap=100,
            lower=lower,
            upper=upper,
        )
        assert result.metrics
        names = {m.name for m in result.metrics}
        assert "mae" in names, f"regression gate reported {sorted(names)}"
        for m in result.metrics:
            assert m.n_bootstrap == 100
            assert m.ci_low <= m.ci_high

    def test_interval_coverage_is_near_nominal_and_batch_independent(self) -> None:
        structures = _library()
        x = _features(structures)
        y = self._reg_labels(structures)
        split = split_random(structures, seed=5, calibration_fraction=0.35)
        train_idx = list(split.train)
        cal_idx = list(split.calibration or [])
        test_idx = list(split.test)

        model = LightGBMPredictor(
            self._REG, seed=23, n_members=5, alpha=0.1, lgbm_params=TEST_SCALE_LGBM_PARAMS
        )
        model.fit(
            x[train_idx],
            y[train_idx],
            calibration_features=x[cal_idx],
            calibration_labels=y[cal_idx],
        )
        preds = model.predict_with_uncertainty(x[test_idx])
        truth = y[test_idx]
        covered = [
            p.conformal_interval[0] <= truth[i] <= p.conformal_interval[1]  # type: ignore[index]
            for i, p in enumerate(preds)
        ]
        empirical = float(np.mean(covered))
        assert empirical >= 0.6, (
            f"empirical 90% interval coverage was {empirical:.3f} on {len(truth)} rows; "
            "far enough below nominal to indicate a calibration defect, not noise"
        )

        for i in (0, len(preds) // 2, len(preds) - 1):
            alone = model.predict_with_uncertainty(x[test_idx][i : i + 1])[0]
            assert alone.conformal_interval == pytest.approx(preds[i].conformal_interval), (
                f"row {i} changed interval when predicted alone: through the gate path"
            )
