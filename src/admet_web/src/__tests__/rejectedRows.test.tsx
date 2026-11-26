import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import { createSyntheticReport, stubSuccessfulApi } from '../test/fixtures';

describe('rejected rows', () => {
  it('displays the API rejection count and the rejection reasons', async () => {
    stubSuccessfulApi(createSyntheticReport({ nCompounds: 4, nRejected: 7 }));
    render(<App />);
    fireEvent.change(screen.getByLabelText('SMILES CSV text'), {
      target: { value: 'smiles\nSYNTHETIC-0\nSYNTHETIC-1' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Load library' }));

    await waitFor(() => {
      expect(screen.getByTestId('rejected-count').textContent).toContain('7 rejected');
    });
    fireEvent.click(screen.getByText('Rejected rows and reasons'));
    expect(screen.getAllByText('synthetic_rejection')).toHaveLength(7);
    expect(screen.getByText('SYNTHETIC-REJECTED-0')).toBeTruthy();
  });
});
