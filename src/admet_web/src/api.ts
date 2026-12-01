import type {
  JobStatusResponse,
  JobSubmitResponse,
  CuratedEndpoint,
  LibraryResponse,
  ReportJsonResponse,
  ScreeningJobRequest,
} from './types';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function detailText(body: unknown): string {
  if (typeof body === 'string') {
    return body;
  }
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail: unknown = (body as { detail: unknown }).detail;
    if (typeof detail === 'string') {
      return detail;
    }
    return JSON.stringify(detail);
  }
  return JSON.stringify(body) ?? 'unknown API error';
}

async function request<T>(path: string, init: RequestInit, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { ...init, signal });
  } catch (error: unknown) {
    if (signal?.aborted === true) {
      throw error;
    }
    throw new ApiError(0, 'Could not reach the local screening API');
  }
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    throw new ApiError(response.status, detailText(body));
  }
  return (await response.json()) as T;
}

function jsonPost(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

export function uploadLibrary(
  csvText: string,
  signal?: AbortSignal,
): Promise<LibraryResponse> {
  return request<LibraryResponse>('/libraries', jsonPost({ csv_text: csvText }), signal);
}

export function getCuratedEndpoints(signal?: AbortSignal): Promise<CuratedEndpoint[]> {
  return request<CuratedEndpoint[]>('/curated-endpoints', { method: 'GET' }, signal);
}

export function submitJob(
  payload: ScreeningJobRequest,
  signal?: AbortSignal,
): Promise<JobSubmitResponse> {
  return request<JobSubmitResponse>('/jobs', jsonPost(payload), signal);
}

export function getJobStatus(
  jobId: string,
  signal?: AbortSignal,
): Promise<JobStatusResponse> {
  return request<JobStatusResponse>(`/jobs/${encodeURIComponent(jobId)}`, { method: 'GET' }, signal);
}

export function getReportJson(
  jobId: string,
  signal?: AbortSignal,
): Promise<ReportJsonResponse> {
  return request<ReportJsonResponse>(
    `/jobs/${encodeURIComponent(jobId)}/report.json`,
    { method: 'GET' },
    signal,
  );
}

export function reportLinks(jobId: string): { json: string; html: string; pdf: string } {
  const base = `/jobs/${encodeURIComponent(jobId)}`;
  return {
    json: `${base}/report.json`,
    html: `${base}/report.html`,
    pdf: `${base}/report.pdf`,
  };
}
