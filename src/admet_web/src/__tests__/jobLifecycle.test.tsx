import { render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from '../App';
import type { JobFailure } from '../types';
import {
  bodyOf,
  createSyntheticReport,
  jsonResponse,
  runScreeningFromUi,
  stubSuccessfulApi,
  urlOf,
} from '../test/fixtures';

describe('job lifecycle', () => {
  it('polls a queued job through running to succeeded and then loads the report', async () => {
    const report = createSyntheticReport();
    const states = ['queued', 'running', 'succeeded'];
    let statusCalls = 0;
    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      const url = urlOf(input);
      if (url === '/curated-endpoints') {
        return jsonResponse([]);
      }
      if (url === '/libraries' && init?.method === 'POST') {
        return jsonResponse({
          library_digest: 'synthetic-library-digest',
          validation_summary: report.validation_summary,
          provenance: {},
        });
      }
      if (url === '/jobs' && init?.method === 'POST') {
        expect(bodyOf(init)).toMatchObject({ library_digest: 'synthetic-library-digest' });
        return jsonResponse({ job_id: 'synthetic-job', state: 'queued', provenance: {} }, 202);
      }
      if (url === '/jobs/synthetic-job') {
        const state = states[Math.min(statusCalls, states.length - 1)] ?? 'succeeded';
        statusCalls += 1;
        return jsonResponse({
          job_id: 'synthetic-job',
          state,
          failure: null,
          provenance: {},
          result_available: state === 'succeeded',
        });
      }
      if (url === '/jobs/synthetic-job/report.json') {
        return jsonResponse({ job_id: 'synthetic-job', provenance: {}, report });
      }
      throw new Error(`unexpected fetch: ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getByTestId('error-at-coverage')).toBeTruthy();
    });
    expect(statusCalls).toBeGreaterThanOrEqual(3);
    expect(screen.getByRole('link', { name: 'Export PDF' })).toBeTruthy();
  });

  it('shows a leakage refusal as a result with the API findings', async () => {
    const failure: JobFailure = {
      code: 'leakage_refusal',
      message: 'synthetic leakage audit refusal',
      exception_type: 'SyntheticLeakageAuditError',
      endpoint: 'SYNTHETIC_ENDPOINT_ALPHA',
      leakage_report: {
        findings: [
          {
            kind: 'synthetic_structure_key_crossing',
            severity: 'error',
            message: 'synthetic key crossed the split',
            count: 2,
            examples: ['synthetic-key-a', 'synthetic-key-b'],
          },
        ],
        checks_run: ['synthetic_exact_key_check'],
      },
    };
    stubSuccessfulApi(createSyntheticReport(), { failure });
    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getByTestId('failure-panel')).toBeTruthy();
    });
    expect(screen.getByTestId('failure-panel').textContent).toContain(
      'Screening refused by the leakage audit',
    );
    expect(screen.getByText('synthetic key crossed the split')).toBeTruthy();
    expect(screen.getByTestId('failure-panel').textContent).toContain(
      'synthetic_exact_key_check',
    );
  });

  it('shows an unavailable endpoint with the reason supplied by the API', async () => {
    const failure: JobFailure = {
      code: 'unavailable_endpoint',
      message: "endpoint 'SYNTHETIC_ENDPOINT_ALPHA' unavailable: synthetic branch not installed",
      exception_type: 'UnavailableEndpointError',
      endpoint: 'SYNTHETIC_ENDPOINT_ALPHA',
      leakage_report: null,
    };
    stubSuccessfulApi(createSyntheticReport(), { failure });
    render(<App />);
    await runScreeningFromUi();
    await waitFor(() => {
      expect(screen.getByTestId('failure-panel')).toBeTruthy();
    });
    expect(screen.getByTestId('failure-panel').textContent).toContain('Endpoint unavailable');
    expect(screen.getByTestId('failure-panel').textContent).toContain(
      'synthetic branch not installed',
    );
  });
});
