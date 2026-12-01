import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import App from '../App';
import {
  SYNTHETIC_CSV,
  SYNTHETIC_ENDPOINT_ALPHA,
  createSyntheticReport,
  stubSuccessfulApi,
} from '../test/fixtures';

describe('screening setup', () => {
  it('uses the curated manifest endpoint, nested-CV capacity, and temporal column in the API request', async () => {
    const { jobBodies } = stubSuccessfulApi(createSyntheticReport());
    render(<App />);

    fireEvent.change(screen.getByLabelText('SMILES CSV text'), {
      target: { value: SYNTHETIC_CSV },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Load library' }));
    await waitFor(() => expect(screen.getByText(/Library digest:/)).toBeTruthy());

    fireEvent.change(screen.getByLabelText('Endpoint 1 curated preset'), {
      target: { value: SYNTHETIC_ENDPOINT_ALPHA },
    });
    fireEvent.click(
      screen.getByRole('button', {
        name: `Use ${SYNTHETIC_ENDPOINT_ALPHA} nested-CV capacity`,
      }),
    );
    expect(screen.getByLabelText('Endpoint 1 date column')).toHaveProperty('value', 'date');
    fireEvent.click(screen.getByRole('button', { name: 'Submit screening job' }));

    await waitFor(() => expect(jobBodies).toHaveLength(1));
    expect(jobBodies[0]).toMatchObject({
      lgbm_params: {
        n_estimators: 1200,
        num_leaves: 63,
        learning_rate: 0.02,
      },
      endpoints: [
        {
          name: SYNTHETIC_ENDPOINT_ALPHA,
          training_csv: 'synthetic-curated.csv',
          expected_digest: 'synthetic-training-digest',
          date_column: 'date',
        },
      ],
    });
  });
});
