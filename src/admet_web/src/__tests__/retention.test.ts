import { describe, expect, it } from 'vitest';
import type { CompoundReport, Prediction } from '../types';
import { retainedCompoundIds } from '../view';

const ALPHA = 'SYNTHETIC_ENDPOINT_ALPHA';
const BETA = 'SYNTHETIC_ENDPOINT_BETA';

function prediction(endpoint: string, uncertainty: number): Prediction {
  return {
    endpoint,
    model_version: 'synthetic-model-v0',
    value: 1,
    uncertainty,
    conformal: {
      target_coverage: 0.9,
      conformal_interval: [0.5, 1.5],
      conformal_set: null,
    },
    in_domain: true,
  };
}

function compound(id: string, alpha: number, beta: number): CompoundReport {
  return {
    compound_id: id,
    smiles: `SYNTHETIC-${id}`,
    predictions: [prediction(ALPHA, alpha), prediction(BETA, beta)],
  };
}

describe('retention agrees with the curve the dial is showing', () => {
  it('ranks on the dial endpoint, not on the worst endpoint', () => {
    // `keep-for-alpha` is the most confident compound on ALPHA and the least confident on
    // BETA.  Ranking by the worst uncertainty across endpoints would set it aside while
    // the dial displayed ALPHA's error, so the retained set and the error beside it would
    // describe different orderings.
    const compounds = [
      compound('keep-for-alpha', 0.01, 0.99),
      compound('keep-for-beta', 0.99, 0.01),
    ];

    expect(retainedCompoundIds(compounds, 0.5, ALPHA)).toEqual(new Set(['keep-for-alpha']));
    expect(retainedCompoundIds(compounds, 0.5, BETA)).toEqual(new Set(['keep-for-beta']));
  });

  it('breaks ties by row order, the way the stable sort behind the curve does', () => {
    // Compound ids are `row-N`, so a lexicographic tie-break would put `row-10` before
    // `row-2`.  The API's curve keeps the input order for equal confidence.
    const tied = [
      compound('row-2', 0.5, 0.5),
      compound('row-10', 0.5, 0.5),
      compound('row-3', 0.5, 0.5),
    ];
    expect(retainedCompoundIds(tied, 1 / 3, ALPHA)).toEqual(new Set(['row-2']));
    expect(retainedCompoundIds(tied, 2 / 3, ALPHA)).toEqual(new Set(['row-2', 'row-10']));
  });

  it('sets aside a compound with no prediction for the dial endpoint', () => {
    const partial: CompoundReport[] = [
      compound('has-both', 0.5, 0.5),
      { compound_id: 'beta-only', smiles: 'SYNTHETIC-beta', predictions: [prediction(BETA, 0.01)] },
    ];
    // Not treated as maximally confident just because the value is missing.
    expect(retainedCompoundIds(partial, 0.5, ALPHA)).toEqual(new Set(['has-both']));
  });

  it('retains everything at full coverage and nothing at zero', () => {
    const compounds = [compound('row-0', 0.1, 0.2), compound('row-1', 0.3, 0.4)];
    expect(retainedCompoundIds(compounds, 1, ALPHA).size).toBe(2);
    expect(retainedCompoundIds(compounds, 0, ALPHA).size).toBe(0);
  });
});
