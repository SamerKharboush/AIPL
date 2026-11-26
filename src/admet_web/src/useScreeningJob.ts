import { useCallback, useEffect, useRef, useState } from 'react';
import { getJobStatus, getReportJson, submitJob } from './api';
import type { JobFailure, ScreeningJobRequest, ScreeningReport } from './types';

const POLL_MS = 300;

export type JobOutcome =
  | { kind: 'idle' }
  | { kind: 'pending'; jobId: string | null; state: string; message: string }
  | { kind: 'succeeded'; jobId: string; report: ScreeningReport }
  | { kind: 'failed'; jobId: string; failure: JobFailure };

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Polling aborted', 'AbortError'));
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

function clientFailure(message: string): JobFailure {
  return {
    code: 'client_error',
    message,
    exception_type: null,
    endpoint: null,
    leakage_report: null,
  };
}

export function useScreeningJob() {
  const [outcome, setOutcome] = useState<JobOutcome>({ kind: 'idle' });
  const generation = useRef(0);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      generation.current += 1;
      controller.current?.abort();
    };
  }, []);

  const reset = useCallback(() => {
    generation.current += 1;
    controller.current?.abort();
    setOutcome({ kind: 'idle' });
  }, []);

  const run = useCallback(async (request: ScreeningJobRequest) => {
    const mine = generation.current + 1;
    generation.current = mine;
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    const stale = () => generation.current !== mine || abort.signal.aborted;

    setOutcome({ kind: 'pending', jobId: null, state: 'submitting', message: 'Submitting screening job' });
    try {
      const submitted = await submitJob(request, abort.signal);
      if (stale()) {
        return;
      }
      setOutcome({
        kind: 'pending',
        jobId: submitted.job_id,
        state: submitted.state,
        message: 'Waiting for screening result',
      });

      for (;;) {
        const status = await getJobStatus(submitted.job_id, abort.signal);
        if (stale()) {
          return;
        }
        if (status.state === 'failed') {
          setOutcome({
            kind: 'failed',
            jobId: submitted.job_id,
            failure: status.failure ?? clientFailure('Job failed without a stated reason'),
          });
          return;
        }
        if (status.state === 'succeeded' && status.result_available) {
          const payload = await getReportJson(submitted.job_id, abort.signal);
          if (stale()) {
            return;
          }
          setOutcome({ kind: 'succeeded', jobId: submitted.job_id, report: payload.report });
          return;
        }
        setOutcome({
          kind: 'pending',
          jobId: submitted.job_id,
          state: status.state,
          message: `Job ${status.state}`,
        });
        await wait(POLL_MS, abort.signal);
      }
    } catch (error: unknown) {
      if (stale()) {
        return;
      }
      const message = error instanceof Error ? error.message : 'Local screening request failed';
      setOutcome({ kind: 'failed', jobId: '', failure: clientFailure(message) });
    }
  }, []);

  return { outcome, run, reset };
}
