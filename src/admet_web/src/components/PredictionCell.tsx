import type { Prediction } from '../types';
import { confidenceLabel, formatNumber } from '../view';

interface PredictionCellProps {
  prediction: Prediction;
}

export function PredictionCell({ prediction }: PredictionCellProps) {
  const evidence = prediction.conformal;
  if (
    evidence === null ||
    evidence === undefined ||
    (evidence.conformal_interval === null && evidence.conformal_set === null)
  ) {
    throw new Error('a prediction cannot be rendered without conformal evidence');
  }
  if (!Number.isFinite(evidence.target_coverage)) {
    throw new Error('conformal evidence must state a target coverage');
  }

  return (
    <span
      className={`prediction${prediction.in_domain ? '' : ' prediction--ood'}`}
      data-testid="prediction-cell"
    >
      <strong>{formatNumber(prediction.value)}</strong>
      <span className="prediction__confidence">
        ± {formatNumber(prediction.uncertainty)} · {confidenceLabel(evidence)}
      </span>
      {!prediction.in_domain && (
        <span className="prediction__flag">! OUT OF DOMAIN</span>
      )}
    </span>
  );
}
