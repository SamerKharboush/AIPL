import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import { createSyntheticReport, runScreeningFromUi, stubSuccessfulApi } from '../test/fixtures';

describe('out-of-domain visibility', () => {
  it('marks the compound in its library row with text and shows flag provenance on selection', async () => {
    const report = createSyntheticReport({ nCompounds: 4, oodIndex: 0 });
    stubSuccessfulApi(report);
    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getAllByTestId('library-row')).toHaveLength(4);
    });

    const row = screen
      .getAllByTestId('library-row')
      .find((item) => item.textContent?.includes('synthetic-row-0'));
    expect(row).toBeDefined();
    if (row === undefined) {
      throw new Error('synthetic out-of-domain row not rendered');
    }
    expect(within(row).getByTestId('ood-marker').textContent).toContain('! OUT OF DOMAIN');

    fireEvent.click(within(row).getByRole('button', { name: 'synthetic-row-0' }));
    await waitFor(() => {
      expect(screen.getAllByTestId('liability-flag')).toHaveLength(1);
    });
    const flag = screen.getByTestId('liability-flag');
    expect(flag.textContent).toContain('SYNTHETIC_ENDPOINT_ALPHA');
    expect(flag.textContent).toContain('OUT OF DOMAIN');
    expect(flag.textContent).toContain('synthetic-model-v0');
    expect(flag.textContent).toContain('90.0% target coverage');
    expect(flag.textContent).toContain('synthetic_out_of_domain_reason');
  });
});
