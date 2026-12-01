import { fireEvent, screen, waitFor } from '@testing-library/react';
import { expect, vi } from 'vitest';
import type {
  CompoundReport,
  JobFailure,
  LibraryResponse,
  ScreeningJobRequest,
  ScreeningReport,
  ValidationSummary,
} from '../types';

export const SYNTHETIC_ENDPOINT_ALPHA = 'SYNTHETIC_ENDPOINT_ALPHA';
export const SYNTHETIC_ENDPOINT_BETA = 'SYNTHETIC_ENDPOINT_BETA';
export const SYNTHETIC_RISK_AT_HALF = 3.5;
export const SYNTHETIC_RISK_AT_FULL = 7;
export const SYNTHETIC_RESEARCH_BANNER = 'SYNTHETIC API BANNER A: research-screening statement';
export const SYNTHETIC_BENCHMARK_BANNER = 'SYNTHETIC API BANNER B: not-yet-benchmarked statement';
export const SYNTHETIC_CSV = 'smiles\nSYNTHETIC-0\nSYNTHETIC-1\nSYNTHETIC-2\nSYNTHETIC-3';

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

export function urlOf(input: RequestInfo | URL): string {
  if (typeof input === 'string') {
    return input;
  }
  if (input instanceof URL) {
    return input.toString();
  }
  return input.url;
}

export function bodyOf(init: RequestInit | undefined): unknown {
  return JSON.parse(String(init?.body ?? '{}')) as unknown;
}

interface ReportOptions {
  nCompounds?: number;
  oodIndex?: number | null;
  nRejected?: number;
  itemOrder?: 'natural' | 'reversed';
}

export function createSyntheticReport(options: ReportOptions = {}): ScreeningReport {
  const n = options.nCompounds ?? 4;
  const oodIndex = options.oodIndex === undefined ? null : options.oodIndex;
  const names = [SYNTHETIC_ENDPOINT_ALPHA, SYNTHETIC_ENDPOINT_BETA];
  const compounds: CompoundReport[] = Array.from({ length: n }, (_, index) => ({
    compound_id: `synthetic-row-${index}`,
    smiles: `SYNTHETIC-${index}`,
    predictions: names.map((endpoint, endpointIndex) => {
      const value = index / 10 + endpointIndex / 10;
      return {
        endpoint,
        model_version: 'synthetic-model-v0',
        value,
        uncertainty: index / 100,
        conformal: {
          target_coverage: 0.9,
          conformal_interval: [value - 0.25, value + 0.25] as [number, number],
          conformal_set: null,
        },
        in_domain: !(index === oodIndex && endpointIndex === 0),
      };
    }),
  }));
  const flags = compounds.flatMap((compound) =>
    compound.predictions
      .filter((prediction) => !prediction.in_domain)
      .map((prediction) => ({
        compound_id: compound.compound_id,
        endpoint: prediction.endpoint,
        predicted_value: prediction.value,
        uncertainty: prediction.uncertainty,
        conformal: prediction.conformal,
        in_domain: prediction.in_domain,
        model_version: prediction.model_version,
        reasons: ['synthetic_out_of_domain_reason'],
      })),
  );
  const items = [...compounds]
    .sort((a, b) => (options.itemOrder === 'reversed' ? -1 : 1) * a.compound_id.localeCompare(b.compound_id))
    .map((compound, rank) => ({
      compound_id: compound.compound_id,
      smiles: compound.smiles,
      score: 1000 - rank,
      rank: rank + 1,
      out_of_domain: compound.predictions.some((prediction) => !prediction.in_domain),
      flags: flags.filter((flag) => flag.compound_id === compound.compound_id),
    }));
  const nRejected = options.nRejected ?? 0;
  const validation_summary: ValidationSummary = {
    dataset_digest: { algorithm: 'sha256', hexdigest: 'synthetic-library-digest', n_rows: n + nRejected },
    n_input_rows: n + nRejected,
    n_accepted: n,
    n_rejected: nRejected,
    rejections_by_reason: nRejected === 0 ? {} : { synthetic_rejection: nRejected },
    rejections: Array.from({ length: nRejected }, (_, index) => ({
      row_index: n + index,
      smiles: `SYNTHETIC-REJECTED-${index}`,
      reason: 'synthetic_rejection',
      message: 'Synthetic rejection reason from the API',
    })),
    duplicate_full_structure_keys: 0,
    duplicate_skeleton_structure_keys: 0,
  };
  const risk_coverage = {
    scope: 'labelled calibration split of the pinned training corpus; NOT the unlabelled uploaded library and NOT a benchmark result',
    coverages: [0, 0.5, 1],
    risks: [0, SYNTHETIC_RISK_AT_HALF, SYNTHETIC_RISK_AT_FULL],
    n_rows: 3,
    target_coverage: 0.9,
  };
  return {
    schema_version: 'screening-report-1.0',
    status: 'synthetic_harness_output',
    banners: [SYNTHETIC_RESEARCH_BANNER, SYNTHETIC_BENCHMARK_BANNER],
    provenance: {
      api_version: 'synthetic-api-version',
      library_digest: 'synthetic-library-digest',
      seed: 0,
      target_coverage: 0.9,
      weights: [[SYNTHETIC_ENDPOINT_ALPHA, 1], [SYNTHETIC_ENDPOINT_BETA, -1]],
      model_versions: [],
      model_version_label: 'synthetic-model-label',
      fingerprint_bits: 128,
      n_members: 2,
      job_id: 'synthetic-job',
    },
    validation_summary,
    endpoints: names.map((name) => ({
      name,
      task_type: 'regression',
      branch: 'branch_b',
      training_digest: 'sha256:synthetic-training-digest',
      model_version: 'synthetic-model-v0',
      gated_model_version: 'synthetic-gated-model-v0',
      target_coverage: 0.9,
      risk_coverage,
      model_card_markdown: 'Synthetic model card text from the API.',
    })),
    compounds,
    liability_flags: flags,
    shortlist: {
      weights: [[SYNTHETIC_ENDPOINT_ALPHA, 1], [SYNTHETIC_ENDPOINT_BETA, -1]],
      penalty_rule: 'synthetic penalty rule from the API: sign encodes direction; zero weights are refused',
      items,
    },
    unavailable_branches: [],
    refusals: [],
  };
}

interface ApiStubOptions {
  reports?: ScreeningReport[];
  failure?: JobFailure | null;
  library?: LibraryResponse;
}

export function stubSuccessfulApi(report: ScreeningReport, options: ApiStubOptions = {}) {
  const jobBodies: ScreeningJobRequest[] = [];
  let submissions = 0;
  const library: LibraryResponse = options.library ?? {
    library_digest: 'synthetic-library-digest',
    validation_summary: report.validation_summary,
    provenance: {},
  };
  const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
    const url = urlOf(input);
    if (url === '/curated-endpoints') {
      return jsonResponse([
        {
          name: SYNTHETIC_ENDPOINT_ALPHA,
          task_type: 'regression',
          training_csv: 'synthetic-curated.csv',
          expected_digest: 'synthetic-training-digest',
          date_column: 'date',
          lgbm_params: {
            n_estimators: 1200,
            num_leaves: 63,
            learning_rate: 0.02,
          },
        },
      ]);
    }
    if (url === '/libraries' && init?.method === 'POST') {
      return jsonResponse(library);
    }
    if (url === '/jobs' && init?.method === 'POST') {
      jobBodies.push(bodyOf(init) as ScreeningJobRequest);
      submissions += 1;
      return jsonResponse({ job_id: 'synthetic-job', state: 'queued', provenance: {} }, 202);
    }
    if (url === '/jobs/synthetic-job') {
      if (options.failure !== undefined && options.failure !== null) {
        return jsonResponse({
          job_id: 'synthetic-job',
          state: 'failed',
          failure: options.failure,
          provenance: {},
          result_available: false,
        });
      }
      return jsonResponse({
        job_id: 'synthetic-job',
        state: 'succeeded',
        failure: null,
        provenance: {},
        result_available: true,
      });
    }
    if (url === '/jobs/synthetic-job/report.json') {
      const reports = options.reports ?? [report];
      const current = reports[Math.max(0, submissions - 1)] ?? reports[reports.length - 1] ?? report;
      return jsonResponse({ job_id: 'synthetic-job', provenance: {}, report: current });
    }
    throw new Error(`unexpected fetch: ${url}`);
  });
  vi.stubGlobal('fetch', fetchMock);
  return { fetchMock, jobBodies };
}

export async function runScreeningFromUi() {
  fireEvent.change(screen.getByLabelText('SMILES CSV text'), {
    target: { value: SYNTHETIC_CSV },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Load library' }));
  await waitFor(() => {
    expect(screen.getByText(/Library digest:/)).toBeTruthy();
  });
  fireEvent.change(screen.getByLabelText('Endpoint 1 name'), {
    target: { value: SYNTHETIC_ENDPOINT_ALPHA },
  });
  fireEvent.change(screen.getByLabelText('Endpoint 1 training CSV path'), {
    target: { value: 'synthetic-local-corpus.csv' },
  });
  fireEvent.change(screen.getByLabelText('Endpoint 1 expected digest'), {
    target: { value: 'synthetic-training-digest' },
  });
  fireEvent.change(screen.getByLabelText('LightGBM estimators'), {
    target: { value: '1200' },
  });
  fireEvent.change(screen.getByLabelText('LightGBM leaves'), {
    target: { value: '63' },
  });
  fireEvent.change(screen.getByLabelText('LightGBM learning rate'), {
    target: { value: '0.02' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Submit screening job' }));
}
