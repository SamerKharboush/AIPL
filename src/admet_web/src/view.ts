import type { ConformalEvidence, CompoundReport, RiskCoverage } from './types';

export interface CurvePoint {
  index: number;
  coverage: number;
  risk: number;
}

export function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function formatNumber(value: number): string {
  return value.toFixed(4);
}

export function confidenceLabel(evidence: ConformalEvidence): string {
  const bound =
    evidence.conformal_interval !== null
      ? `[${formatNumber(evidence.conformal_interval[0])}, ${formatNumber(evidence.conformal_interval[1])}]`
      : `{${evidence.conformal_set.join(', ')}}`;
  return `${bound} at ${formatPercent(evidence.target_coverage)} target coverage`;
}

export function curvePoints(curve: RiskCoverage): CurvePoint[] {
  if (curve.coverages.length !== curve.risks.length) {
    throw new Error('risk-coverage curve has mismatched coverage and risk arrays');
  }
  return curve.coverages.map((coverage, index) => {
    const risk = curve.risks[index];
    if (risk === undefined) {
      throw new Error('risk-coverage curve has no risk at a measured coverage');
    }
    return { index, coverage, risk };
  });
}

export function measuredPointForTarget(points: CurvePoint[], target: number): CurvePoint {
  const first = points[0];
  if (first === undefined) {
    throw new Error('risk-coverage curve has no measured points');
  }
  return points.reduce((best, point) =>
    Math.abs(point.coverage - target) < Math.abs(best.coverage - target) ? point : best,
  );
}

/**
 * The compounds the dial retains at `coverage`, ordered the way the API's curve is.
 *
 * This must agree with `trustbioeval.risk_coverage_curve`, because the dial shows that
 * curve's error beside this set. Two details make it agree, and both matter:
 *
 * 1. **One endpoint, not an aggregate.** The displayed error comes from
 *    `endpoints[active].risk_coverage`, so retention is ranked on that same endpoint's
 *    uncertainty. Ranking by the worst uncertainty across every endpoint would mean the
 *    set on screen and the error beside it described different orderings as soon as a
 *    second endpoint was requested.
 * 2. **Ties break by original row order.** The curve sorts confidence descending with a
 *    stable sort, so equal-confidence rows keep their input order. Compound ids are
 *    `row-N` strings, and a lexicographic tie-break puts `row-10000` before `row-2`.
 *
 * The API's confidence is `1 / (1 + uncertainty)`, which is monotonically decreasing in
 * uncertainty, so ascending uncertainty here is the same ordering as descending
 * confidence there.
 */
export function retainedCompoundIds(
  compounds: CompoundReport[],
  coverage: number,
  endpointName: string,
): Set<string> {
  const ranked = compounds
    .map((compound, rowOrder) => {
      const prediction = compound.predictions.find((item) => item.endpoint === endpointName);
      return {
        id: compound.compound_id,
        rowOrder,
        // A compound with no prediction for this endpoint sorts last rather than being
        // silently treated as maximally confident.
        uncertainty: prediction === undefined ? Number.POSITIVE_INFINITY : prediction.uncertainty,
      };
    })
    .sort((a, b) => a.uncertainty - b.uncertainty || a.rowOrder - b.rowOrder);
  const retained = Math.max(0, Math.min(ranked.length, Math.round(coverage * ranked.length)));
  return new Set(ranked.slice(0, retained).map((item) => item.id));
}
