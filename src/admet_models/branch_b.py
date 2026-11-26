"""Branch B: LightGBM on the MapLight feature union.  The always-available fallback.

ADR-0002 §Decision: Branch B is the audit-surviving, per-dataset-win-taking baseline and
"must never be removed".  It is the only branch buildable today — Branches A and C need
packages and checkpoints that are not approved dependencies (see ``branch_a`` /
``branch_c``).

Uncertainty here is **not** ADR-0003's ensemble MC dropout.  MC dropout is a
neural-network technique and does not apply to a gradient-boosted tree, so this branch
uses the half of ADR-0003's chosen method that does apply: an **ensemble of N LightGBM
members fitted on bootstrap resamples with distinct seeds**, and the spread of member
predictions as the uncertainty estimate.  ADR-0003's own evidence is that "ensembling is
what matters more than the specific Bayesian approximation", so the tree ensemble is the
faithful analogue, not a substitute.  MC dropout arrives with Branch A; this docstring
does not claim to implement it.

Calibration is mandatory: ``fit`` refuses without a dedicated calibration split that
training never saw (docs/SPEC.md non-negotiable 2; ADR-0003 §Decision 2).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor

from admet_models.base import Predictor
from admet_models.types import Endpoint, Prediction, TaskType
from trustbioeval.applicability import KNNApplicabilityDomain
from trustbioeval.conformal import MondrianConformalClassifier, MondrianConformalRegressor

if TYPE_CHECKING:
    from numpy.typing import NDArray

_DEFAULT_N_MEMBERS = 5
_DEFAULT_ALPHA = 0.1
_AD_PERCENTILE = 95.0

_REQUIRED_CAPACITY = ("n_estimators", "num_leaves")
_NO_CAPACITY_DEFAULT = (
    "n_estimators and num_leaves have no default. Real values must be "
    "chosen by trustbioeval.nested_cv on real data, not by hand; test-scale values "
    "belong in tests (TEST_SCALE_LGBM_PARAMS), never in shipped code. Pass "
    "lgbm_params explicitly."
)


def require_lgbm_params(lgbm_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy an explicit capacity configuration, or refuse with a named reason.

    ``None`` is a missing argument, not a fallback.  This is also called at the campaign
    and API boundaries so a config that cannot fit is refused before any chemistry runs.
    """
    if lgbm_params is None:
        raise ValueError(_NO_CAPACITY_DEFAULT)
    params = dict(lgbm_params)
    missing = [name for name in _REQUIRED_CAPACITY if params.get(name) is None]
    if missing:
        raise ValueError(f"{_NO_CAPACITY_DEFAULT} Missing: {', '.join(missing)}.")
    return params


def _require_fitted(value: object, name: str) -> Any:
    if value is None:
        raise RuntimeError(f"{name} must be fitted before use")
    return value


class LightGBMPredictor(Predictor):
    """LightGBM branch: deterministic, calibrated, ensemble-uncertain.

    Parameters
    ----------
    endpoint
        The endpoint being predicted; selects classifier vs regressor by
        ``endpoint.task_type``.
    seed
        **Required.**  The master seed; every member's seed and the conformal/AD
        calibration derive from it.  No default (docs/SPEC.md non-negotiable 5).
    n_members
        Ensemble size for the uncertainty estimate (ADR-0003's "5 members").
    alpha
        Conformal miscoverage level; ``alpha=0.1`` is the 90% interval ADR-0003 requires.
    lgbm_params
        **Required** ``LGBMClassifier``/``LGBMRegressor`` capacity configuration; it must
        state ``n_estimators`` and ``num_leaves``.  There is no shipped default (ticket
        06): real values come from nested CV on real data, and tests pass their own
        explicitly named test-scale mapping.  ``random_state`` and ``n_jobs`` are set by
        this class and must not be passed here.

    Notes
    -----
    ``embed`` returns the **feature matrix itself**, not a learned embedding.  ADR-0003
    puts the applicability domain in Branch A's CheMeleon embedding space, which does not
    exist yet; the kNN AD needs *some* metric space and the MapLight union is the space
    Branch B actually models in.  LightGBM's ``pred_leaf`` co-occurrence was measured and
    rejected: every far-out-of-domain compound collapses to a single leaf path, so the AD
    scores them as *in* domain (measured: 10/10 far compounds flagged in-domain on leaf
    embeddings, 0/10 on the feature matrix).  Phase 3b moves this to the CheMeleon
    embedding, at which point Branch B's AD is re-derived in that space.
    """

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        seed: int,
        n_members: int = _DEFAULT_N_MEMBERS,
        alpha: float = _DEFAULT_ALPHA,
        lgbm_params: Mapping[str, Any] | None = None,
    ) -> None:
        if n_members < 2:
            raise ValueError(f"n_members must be >= 2 for an ensemble spread, got {n_members}")
        self.endpoint = endpoint
        self.seed = int(seed)
        self.n_members = int(n_members)
        self.alpha = float(alpha)
        self._lgbm_params = require_lgbm_params(lgbm_params)
        self._members: list[Any] | None = None
        self._conformal: Any = None
        self._ad: KNNApplicabilityDomain | None = None
        self._ad_threshold: float | None = None
        self._model_version: str | None = None
        self._group_edges: NDArray[Any] | None = None

    # -- Predictor interface -------------------------------------------------------------

    def fit(
        self,
        features: NDArray[Any],
        labels: NDArray[Any],
        *,
        calibration_features: NDArray[Any] | None = None,
        calibration_labels: NDArray[Any] | None = None,
    ) -> None:
        """Fit the ensemble and the conformal/AD calibrators.

        ``calibration_features``/``calibration_labels`` are the dedicated calibration
        split (``chemops.splits`` ``Split.calibration``) that training never saw.  They
        are **required**: a prediction without a calibrated confidence is not shippable
        (docs/SPEC.md non-negotiable 2), so ``fit`` refuses rather than emitting ``None``.

        The ensemble members are fitted on bootstrap resamples of ``features`` with
        distinct per-member seeds derived from ``seed``; the spread of their predictions
        is the uncertainty estimate (see the module docstring).
        """
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if x.ndim != 2:
            raise ValueError("features must be 2-D (n_rows, n_dims)")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"length mismatch: {x.shape[0]} features vs {y.shape[0]} labels")
        if calibration_features is None or calibration_labels is None:
            raise ValueError(
                "LightGBMPredictor.fit requires a dedicated calibration split "
                "(calibration_features/calibration_labels) that training never saw; "
                "ADR-0003 §Decision 2 and docs/SPEC.md non-negotiable 2 forbid a prediction "
                "without a calibrated confidence"
            )
        xc = np.asarray(calibration_features, dtype=np.float64)
        yc = np.asarray(calibration_labels)
        if xc.ndim != 2 or xc.shape[1] != x.shape[1]:
            raise ValueError("calibration_features must be 2-D with the same width as features")
        if xc.shape[0] != yc.shape[0]:
            raise ValueError("calibration_features and calibration_labels must align")

        self._members = self._fit_members(x, y)
        self._conformal = self._fit_conformal(xc, yc)
        self._ad = KNNApplicabilityDomain().fit(x)
        self._ad_threshold = self._ad.threshold_from_train(_AD_PERCENTILE)
        self._model_version = self._compute_model_version(x, y, xc, yc)

    def predict(self, features: NDArray[Any]) -> NDArray[Any]:
        """Point estimate: the mean of the ensemble members' predictions."""
        members = _require_fitted(self._members, "LightGBMPredictor")
        x = np.asarray(features, dtype=np.float64)
        preds = np.stack([self._member_predict(m, x) for m in members], axis=0)
        return preds.mean(axis=0)

    def predict_with_uncertainty(self, features: NDArray[Any]) -> list[Prediction]:
        """Predict with ensemble spread, conformal set/interval, and AD flag.

        Every field of every ``Prediction`` is populated.  ``uncertainty`` is the
        standard deviation of the ensemble members' predictions (the tree analogue of
        ADR-0003's ensemble; not MC dropout).  ``conformal_set``/``conformal_interval``
        come from the Mondrian calibrator fitted on the held-out calibration split.
        ``in_domain`` is the kNN AD flag with the threshold derived from training-set
        distances.
        """
        members = _require_fitted(self._members, "LightGBMPredictor")
        conformal = _require_fitted(self._conformal, "LightGBMPredictor.conformal")
        ad = _require_fitted(self._ad, "LightGBMPredictor.ad")
        threshold = _require_fitted(self._ad_threshold, "LightGBMPredictor.ad_threshold")
        version = _require_fitted(self._model_version, "LightGBMPredictor.model_version")

        x = np.asarray(features, dtype=np.float64)
        member_preds = np.stack([self._member_predict(m, x) for m in members], axis=0)
        point = member_preds.mean(axis=0)
        spread = member_preds.std(axis=0)
        in_domain = ad.in_domain(x, threshold)

        if self.endpoint.task_type is TaskType.BINARY:
            raw_sets = conformal.predict_set(self._score_matrix(point), np.array([0, 1]))
            conformal_sets: list[frozenset[int] | None] = [frozenset(s) for s in raw_sets]
            intervals: list[tuple[float, float] | None] = [None] * x.shape[0]
        else:
            groups = self._regression_groups(point)
            lower, upper = conformal.predict_interval(point, groups)
            conformal_sets = [None] * x.shape[0]
            intervals = list(zip(lower.tolist(), upper.tolist(), strict=True))

        return [
            Prediction(
                value=float(point[i]),
                uncertainty=float(spread[i]),
                conformal_set=conformal_sets[i],
                conformal_interval=intervals[i],
                in_domain=bool(in_domain[i]),
                endpoint=self.endpoint.name,
                model_version=version,
            )
            for i in range(x.shape[0])
        ]

    def embed(self, features: NDArray[Any]) -> NDArray[Any]:
        """Return the feature matrix itself as the AD space (see class docstring)."""
        return np.asarray(features, dtype=np.float64)

    # -- internals -----------------------------------------------------------------------

    def _base_params(self) -> dict[str, Any]:
        # verbose/n_jobs are hygiene, not modelling choices: silence the learner and keep
        # one thread per member. Capacity is caller-supplied from nested CV; no fallback.
        params: dict[str, Any] = {"verbose": -1, "n_jobs": 1}
        params.update(self._lgbm_params)
        return params

    def _new_member(self, member_seed: int) -> Any:
        params = self._base_params()
        params["random_state"] = member_seed
        if self.endpoint.task_type is TaskType.BINARY:
            return LGBMClassifier(**params)
        return LGBMRegressor(**params)

    def _fit_members(self, x: NDArray[Any], y: NDArray[Any]) -> list[Any]:
        n = x.shape[0]
        members: list[Any] = []
        for i in range(self.n_members):
            member_seed = self.seed + 1000 + i
            rng = np.random.default_rng(member_seed)
            idx = rng.integers(0, n, size=n)  # bootstrap resample
            member = self._new_member(member_seed)
            member.fit(x[idx], y[idx])
            members.append(member)
        return members

    def _member_predict(self, member: Any, x: NDArray[Any]) -> NDArray[Any]:
        if self.endpoint.task_type is TaskType.BINARY:
            return member.predict_proba(x)[:, 1]
        return member.predict(x)

    def _fit_conformal(self, xc: NDArray[Any], yc: NDArray[Any]) -> Any:
        if self.endpoint.task_type is TaskType.BINARY:
            members = _require_fitted(self._members, "members")
            point = np.stack([self._member_predict(m, xc) for m in members], axis=0).mean(axis=0)
            yc_int = np.asarray(yc, dtype=int)
            # Mondrian scores are nonconformity of the TRUE label: 1 - p for label 1,
            # p for label 0.  Using 1 - p for every row would make calibration quantiles
            # wrong for the negative class (and coverage trivially 100%).
            scores = np.where(yc_int == 1, 1.0 - point, point)
            conf: Any = MondrianConformalClassifier(alpha=self.alpha)
            conf.fit(scores, yc_int)
            return conf
        point = self.predict(xc)
        residuals = np.abs(yc.astype(np.float64) - point)
        # Freeze the bin edges on the CALIBRATION predictions, before any grouping, so
        # every later batch is binned against the same edges the quantiles were fitted
        # under.  Deriving them per batch instead made a molecule's interval depend on
        # which other molecules were submitted with it (see _regression_groups).
        self._group_edges = self._compute_group_edges(point)
        groups = self._regression_groups(point)
        conf = MondrianConformalRegressor(alpha=self.alpha)
        conf.fit(residuals, groups)
        return conf

    def _score_matrix(self, point: NDArray[Any]) -> NDArray[Any]:
        """Per-candidate nonconformity matrix for the Mondrian classifier.

        For a binary endpoint the nonconformity of assigning row ``i`` to label ``j`` is
        ``1 - p_j`` where ``p_1 = point`` and ``p_0 = 1 - point``.  Higher means less
        conforming, matching ``MondrianConformalClassifier``'s contract.
        """
        p1 = np.clip(point, 0.0, 1.0)
        # Nonconformity of assigning label 1 is 1 - p1; of label 0 is p1.  Higher means
        # less conforming, matching the calibration scores (1 - p_true) and the
        # MondrianConformalClassifier contract.
        return np.stack([p1, 1.0 - p1], axis=1)

    def _min_per_group(self) -> int:
        """Calibration points a Mondrian group needs for the finite-sample correction.

        ``MondrianConformalRegressor`` refuses a group with fewer than
        ``ceil((1 - alpha) / alpha)`` points, because ``ceil((n + 1)(1 - alpha))`` must
        not exceed ``n``.  Mirrored here so the binning is chosen to satisfy the
        constraint rather than discovering it as an exception.
        """
        return math.ceil((1.0 - self.alpha) / self.alpha)

    def _compute_group_edges(self, point: NDArray[Any]) -> NDArray[Any]:
        """Edges splitting the calibration predictions into **equal-frequency** bins.

        Called exactly once, at fit time, on the calibration predictions.  Three bins
        gives the ADMET-relevant "low / mid / high predicted value" conditioning.

        The edges are quantiles, not an equal-width carve of the range.  Predicted
        values cluster, so equal-width bins are unevenly populated: on a small
        calibration split the middle bin of an equal-width carve held 2 points against
        the 9 that ``alpha=0.1`` requires, and the conformal fit raised rather than
        producing an interval.  Quantile edges put ~n/3 points in each bin by
        construction.

        If even equal-frequency bins cannot satisfy ``_min_per_group`` -- a small
        calibration split, or ties that collapse a quantile -- the binning falls back to
        2 bins and then to a single group.  Returning fewer groups costs conditioning
        sharpness; returning groups too thin to calibrate would cost correctness.  An
        empty array means one group.
        """
        needed = self._min_per_group()
        for n_bins in (3, 2):
            if point.size < n_bins * needed:
                continue
            qs = [i / n_bins for i in range(1, n_bins)]
            edges = np.unique(np.quantile(point, qs))
            if edges.size != n_bins - 1:
                continue  # ties collapsed a quantile; try a coarser split
            counts = np.bincount(
                np.clip(np.digitize(point, edges), 0, n_bins - 1), minlength=n_bins
            )
            if int(counts.min()) >= needed:
                return np.asarray(edges, dtype=np.float64)
        return np.array([], dtype=np.float64)

    def _regression_groups(self, point: NDArray[Any]) -> NDArray[Any]:
        """Bin predictions against the edges frozen at fit time.

        The edges come from the calibration predictions and are stored on the instance;
        they are **never** re-derived from the batch being predicted.  Deriving them per
        batch makes a group id mean something different at calibration time than at
        predict time, so a row receives another group's quantile -- and it makes a
        molecule's conformal interval depend on which other molecules happened to be in
        the same call, which breaks the Mondrian conditioning ADR-0003 requires.  A
        prediction beyond the calibration range clips into the outer bin, which is the
        intended behaviour: it is a low or high prediction.
        """
        edges = _require_fitted(self._group_edges, "LightGBMPredictor.group_edges")
        if edges.size == 0:
            return np.zeros(point.shape[0], dtype=int)
        return np.clip(np.digitize(point, edges), 0, edges.size).astype(int)

    def _compute_model_version(
        self, x: NDArray[Any], y: NDArray[Any], xc: NDArray[Any], yc: NDArray[Any]
    ) -> str:
        """Identify the fitted artefact: library version, hyperparameters, seed, digests."""
        payload = {
            "branch": "B",
            "learner": "lightgbm",
            "lightgbm_version": lgb.__version__,
            "endpoint": self.endpoint.name,
            "task_type": self.endpoint.task_type.value,
            "seed": self.seed,
            "n_members": self.n_members,
            "alpha": self.alpha,
            "lgbm_params": self._base_params(),
            "train_digest": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
            "calibration_digest": hashlib.sha256(
                np.ascontiguousarray(
                    np.hstack([xc, yc.reshape(-1, 1).astype(np.float64)])
                ).tobytes()
            ).hexdigest(),
        }
        blob = json.dumps(payload, sort_keys=True).encode("utf-8")
        return f"branchB-lightgbm-{hashlib.sha256(blob).hexdigest()[:16]}"

    @property
    def model_version(self) -> str:
        version = _require_fitted(self._model_version, "LightGBMPredictor.model_version")
        return str(version)

    @classmethod
    def is_available(cls) -> bool:
        """Branch B is always available: it is the fallback ADR-0002 forbids removing."""
        return True
