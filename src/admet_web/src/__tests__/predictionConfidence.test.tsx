import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { PredictionCell } from '../components/PredictionCell';
import type { Prediction } from '../types';

function syntheticPrediction(): Prediction {
  return {
    endpoint: 'SYNTHETIC_ENDPOINT_ALPHA',
    model_version: 'synthetic-model-v0',
    value: 1.25,
    uncertainty: 0.5,
    conformal: {
      target_coverage: 0.9,
      conformal_interval: [1, 1.5],
      conformal_set: null,
    },
    in_domain: true,
  };
}

describe('prediction confidence', () => {
  it('never renders a bare point prediction without conformal evidence', () => {
    const valid = render(<PredictionCell prediction={syntheticPrediction()} />);
    expect(screen.getByTestId('prediction-cell').textContent).toContain('1.2500');
    expect(screen.getByTestId('prediction-cell').textContent).toContain('[1.0000, 1.5000]');
    expect(screen.getByTestId('prediction-cell').textContent).toContain('90.0% target coverage');
    valid.unmount();

    const malformed = {
      ...syntheticPrediction(),
      conformal: { target_coverage: 0.9, conformal_interval: null, conformal_set: null },
    } as unknown as Prediction;
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    expect(() => render(<PredictionCell prediction={malformed} />)).toThrow(
      /without conformal evidence/,
    );
  });
});
