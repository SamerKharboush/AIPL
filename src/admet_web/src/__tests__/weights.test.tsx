import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import {
  SYNTHETIC_ENDPOINT_ALPHA,
  createSyntheticReport,
  runScreeningFromUi,
  stubSuccessfulApi,
} from '../test/fixtures';

describe('prioritized shortlist weights', () => {
  it('sends changed weights to the API and renders the API returned order', async () => {
    const first = createSyntheticReport({ nCompounds: 4, itemOrder: 'natural' });
    const second = createSyntheticReport({ nCompounds: 4, itemOrder: 'reversed' });
    const { jobBodies } = stubSuccessfulApi(first, { reports: [first, second] });
    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getAllByTestId('shortlist-row')).toHaveLength(4);
    });
    expect(screen.getAllByTestId('shortlist-row')[0]?.textContent).toContain('synthetic-row-0');
    expect(jobBodies).toHaveLength(1);
    expect(jobBodies[0]?.weights[SYNTHETIC_ENDPOINT_ALPHA]).toBe(1);

    fireEvent.change(screen.getByLabelText(`${SYNTHETIC_ENDPOINT_ALPHA} direction`), {
      target: { value: 'lower' },
    });

    await waitFor(() => {
      expect(jobBodies).toHaveLength(2);
    });
    expect(jobBodies[1]?.weights[SYNTHETIC_ENDPOINT_ALPHA]).toBe(-1);
    await waitFor(() => {
      expect(screen.getAllByTestId('shortlist-row')[0]?.textContent).toContain('synthetic-row-3');
    });
    expect(screen.getByTestId('penalty-rule').textContent).toContain('synthetic penalty rule');
  });
});
