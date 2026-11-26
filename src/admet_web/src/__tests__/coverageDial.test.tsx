import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import {
  SYNTHETIC_ENDPOINT_ALPHA,
  SYNTHETIC_RISK_AT_FULL,
  SYNTHETIC_RISK_AT_HALF,
  createSyntheticReport,
  runScreeningFromUi,
  stubSuccessfulApi,
} from '../test/fixtures';

describe('coverage dial', () => {
  it('changes the retained rows and shows the API-measured error at the selected coverage', async () => {
    const report = createSyntheticReport({ nCompounds: 4 });
    stubSuccessfulApi(report);
    render(<App />);
    await runScreeningFromUi();

    await waitFor(() => {
      expect(screen.getByTestId('error-at-coverage')).toBeTruthy();
    });
    const readout = screen.getByTestId('error-at-coverage');
    expect(readout.textContent).toContain('100.0% coverage');
    expect(readout.textContent).toContain(`error is ${SYNTHETIC_RISK_AT_FULL.toFixed(4)}`);
    expect(screen.getAllByTestId('library-row')).toHaveLength(4);

    fireEvent.change(screen.getByLabelText(/Retain the most-confident compounds/), {
      target: { value: '1' },
    });

    await waitFor(() => {
      expect(screen.getByTestId('error-at-coverage').textContent).toContain('50.0% coverage');
    });
    expect(screen.getByTestId('error-at-coverage').textContent).toContain(
      `error is ${SYNTHETIC_RISK_AT_HALF.toFixed(4)}`,
    );
    expect(screen.getByTestId('error-at-coverage').textContent).toContain('2 retained · 2 set aside');
    expect(screen.getAllByTestId('library-row')).toHaveLength(2);
    expect(screen.getByTestId('risk-coverage-line')).toBeTruthy();
    expect(screen.getByText(`Curve: ${SYNTHETIC_ENDPOINT_ALPHA}`)).toBeTruthy();
  });
});
