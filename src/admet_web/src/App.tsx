import { useEffect, useMemo, useState } from 'react';
import type { ChangeEvent } from 'react';
import { getCuratedEndpoints, reportLinks, uploadLibrary } from './api';
import { ApiError } from './api';
import {
  CompoundDetail,
  FailurePanel,
  LibraryTable,
  ShortlistPanel,
  StatusBanners,
  ValidationPanel,
} from './components/Dashboard';
import { CoverageDial } from './components/CoverageDial';
import type {
  BranchName,
  CuratedEndpoint,
  EndpointRequest,
  LibraryResponse,
  ScreeningJobRequest,
  SplitKind,
  TaskType,
} from './types';
import { useScreeningJob } from './useScreeningJob';
import { curvePoints, measuredPointForTarget, retainedCompoundIds } from './view';

interface EndpointDraft {
  name: string;
  task_type: TaskType;
  branch: BranchName;
  training_csv: string;
  expected_digest: string;
  date_column: string;
  curated_name: string;
  direction: 'higher' | 'lower';
  magnitude: number;
}

function blankEndpoint(): EndpointDraft {
  return {
    name: '',
    task_type: 'regression',
    branch: 'branch_b',
    training_csv: '',
    expected_digest: '',
    date_column: '',
    curated_name: '',
    direction: 'higher',
    magnitude: 1,
  };
}

function draftWeights(drafts: EndpointDraft[]): Record<string, number> {
  return Object.fromEntries(
    drafts.map((draft) => [
      draft.name.trim(),
      (draft.direction === 'lower' ? -1 : 1) * draft.magnitude,
    ]),
  );
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError || error instanceof Error) {
    return error.message;
  }
  return 'Local screening request failed';
}

export default function App() {
  const [csvText, setCsvText] = useState('');
  const [library, setLibrary] = useState<LibraryResponse | null>(null);
  const [drafts, setDrafts] = useState<EndpointDraft[]>([blankEndpoint()]);
  const [seed, setSeed] = useState('0');
  const [splitKind, setSplitKind] = useState<SplitKind>('scaffold');
  const [targetCoverage, setTargetCoverage] = useState('0.9');
  const [modelVersion, setModelVersion] = useState('local-harness');
  const [nMembers, setNMembers] = useState('2');
  const [nBootstrap, setNBootstrap] = useState('40');
  const [nEstimators, setNEstimators] = useState('');
  const [numLeaves, setNumLeaves] = useState('');
  const [learningRate, setLearningRate] = useState('');
  const [curatedEndpoints, setCuratedEndpoints] = useState<CuratedEndpoint[]>([]);
  const [curatedEndpointError, setCuratedEndpointError] = useState('');
  const [formError, setFormError] = useState('');
  const [activeEndpoint, setActiveEndpoint] = useState('');
  const [pointIndex, setPointIndex] = useState<number | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const { outcome, run, reset } = useScreeningJob();

  const report = outcome.kind === 'succeeded' ? outcome.report : null;

  useEffect(() => {
    const controller = new AbortController();
    void getCuratedEndpoints(controller.signal)
      .then(setCuratedEndpoints)
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setCuratedEndpointError(messageOf(error));
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (report === null) {
      return;
    }
    setSelectedId(null);
    setActiveEndpoint(report.endpoints[0]?.name ?? '');
    setPointIndex(null);
  }, [report]);

  const curve = useMemo(() => {
    if (report === null) {
      return null;
    }
    const endpoint = report.endpoints.find((item) => item.name === activeEndpoint);
    return endpoint?.risk_coverage ?? report.endpoints[0]?.risk_coverage ?? null;
  }, [report, activeEndpoint]);
  const points = useMemo(() => (curve === null ? [] : curvePoints(curve)), [curve]);
  const point = useMemo(() => {
    if (points.length === 0) {
      return undefined;
    }
    if (pointIndex === null) {
      return measuredPointForTarget(points, curve?.target_coverage ?? 1);
    }
    return points.find((item) => item.index === pointIndex) ?? points[0];
  }, [points, pointIndex, curve]);
  const curveEndpoint = useMemo(() => {
    if (report === null) {
      return '';
    }
    const named = report.endpoints.find((item) => item.name === activeEndpoint);
    return named?.name ?? report.endpoints[0]?.name ?? '';
  }, [report, activeEndpoint]);
  const retainedIds = useMemo(
    () =>
      report === null
        ? new Set<string>()
        : retainedCompoundIds(report.compounds, point?.coverage ?? 1, curveEndpoint),
    [report, point?.coverage, curveEndpoint],
  );
  const selectedCompound =
    report?.compounds.find((compound) => compound.compound_id === selectedId) ?? null;
  const flags = report?.liability_flags.filter((flag) => flag.compound_id === selectedId) ?? [];
  const links = outcome.kind === 'succeeded' ? reportLinks(outcome.jobId) : null;

  function updateDraft(index: number, patch: Partial<EndpointDraft>) {
    setDrafts((current) =>
      current.map((draft, i) => (i === index ? { ...draft, ...patch } : draft)),
    );
  }

  async function loadLibrary() {
    setFormError('');
    try {
      const response = await uploadLibrary(csvText);
      setLibrary(response);
      setSelectedId(null);
      reset();
    } catch (error: unknown) {
      setFormError(messageOf(error));
    }
  }

  function chooseCuratedEndpoint(index: number, name: string) {
    const curated = curatedEndpoints.find((item) => item.name === name);
    if (curated === undefined) {
      updateDraft(index, { curated_name: '' });
      return;
    }
    updateDraft(index, {
      curated_name: curated.name,
      name: curated.name,
      task_type: curated.task_type,
      training_csv: curated.training_csv,
      expected_digest: curated.expected_digest,
      date_column: curated.date_column ?? '',
    });
  }

  function useNestedCvCapacity(name: string) {
    const curated = curatedEndpoints.find((item) => item.name === name);
    if (curated?.lgbm_params === null || curated?.lgbm_params === undefined) {
      return;
    }
    setNEstimators(String(curated.lgbm_params.n_estimators));
    setNumLeaves(String(curated.lgbm_params.num_leaves));
    setLearningRate(String(curated.lgbm_params.learning_rate));
  }

  function buildRequest(weights: Record<string, number>): ScreeningJobRequest | null {
    if (library === null) {
      setFormError('Load a library before submitting a screening job.');
      return null;
    }
    const endpoints: EndpointRequest[] = drafts.map((draft) => ({
      name: draft.name.trim(),
      task_type: draft.task_type,
      branch: draft.branch,
      training_csv: draft.training_csv.trim(),
      expected_digest: draft.expected_digest.trim(),
      date_column: draft.date_column.trim() === '' ? null : draft.date_column.trim(),
    }));
    if (endpoints.length === 0 || endpoints.some((endpoint) => endpoint.name === '' || endpoint.training_csv === '' || endpoint.expected_digest === '')) {
      setFormError('Every endpoint needs a name, a training CSV path and an expected digest.');
      return null;
    }
    if (Object.values(weights).some((weight) => !Number.isFinite(weight) || weight === 0)) {
      setFormError('Every endpoint weight must be finite and non-zero.');
      return null;
    }
    const lgbmParams = {
      n_estimators: Number(nEstimators),
      num_leaves: Number(numLeaves),
      learning_rate: Number(learningRate),
    };
    if (
      !Number.isInteger(lgbmParams.n_estimators) ||
      lgbmParams.n_estimators < 1 ||
      !Number.isInteger(lgbmParams.num_leaves) ||
      lgbmParams.num_leaves < 2 ||
      !Number.isFinite(lgbmParams.learning_rate) ||
      lgbmParams.learning_rate <= 0
    ) {
      setFormError('Enter valid LightGBM capacity values or apply a curated nested-CV preset.');
      return null;
    }
    setFormError('');
    return {
      library_digest: library.library_digest,
      seed: Number(seed),
      split_kind: splitKind,
      target_coverage: Number(targetCoverage),
      endpoints,
      weights,
      model_version: modelVersion,
      lgbm_params: lgbmParams,
      n_members: Number(nMembers),
      n_bootstrap: Number(nBootstrap),
    };
  }

  function submitScreening() {
    const request = buildRequest(draftWeights(drafts));
    if (request !== null) {
      void run(request);
    }
  }

  function applyWeight(endpoint: string, weight: number) {
    if (report === null) {
      return;
    }
    const weights = Object.fromEntries(
      report.shortlist.weights.map(([name, current]) => [name, name === endpoint ? weight : current]),
    );
    const request = buildRequest(weights);
    if (request !== null) {
      void run(request);
    }
  }

  async function readFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0];
    if (file !== undefined) {
      setCsvText(await file.text());
    }
  }

  return (
    <main className="app">
      <header className="app__header">
        <div>
          <p className="eyebrow">ADMET Intelligence Platform</p>
          <h1>Research screening dashboard</h1>
        </div>
        <p className="app__header-note">
          Coverage is the primary control. Every prediction is shown with its uncertainty and
          conformal target coverage.
        </p>
      </header>

      <div className="app__layout">
        <aside className="setup" aria-label="Screening setup">
          <section className="panel">
            <h2>1. Compound library</h2>
            <input type="file" accept=".csv,text/csv" onChange={(event) => void readFile(event)} />
            <label htmlFor="csv-text">SMILES CSV text</label>
            <textarea
              id="csv-text"
              rows={5}
              value={csvText}
              onChange={(event) => setCsvText(event.currentTarget.value)}
              placeholder={'smiles\nSYNTHETIC-0\nSYNTHETIC-1'}
            />
            <button type="button" onClick={() => void loadLibrary()}>
              Load library
            </button>
            {library === null ? null : (
              <p className="digest">Library digest: <code>{library.library_digest}</code></p>
            )}
          </section>

          <section className="panel">
            <h2>2. Screening setup</h2>
            <label htmlFor="seed">Seed</label>
            <input id="seed" type="number" value={seed} onChange={(event) => setSeed(event.currentTarget.value)} />
            <label htmlFor="split-kind">Split kind</label>
            <select
              id="split-kind"
              value={splitKind}
              onChange={(event) => setSplitKind(event.currentTarget.value as SplitKind)}
            >
              <option value="random">random</option>
              <option value="scaffold">scaffold</option>
              <option value="temporal">temporal</option>
            </select>
            <label htmlFor="target-coverage">Conformal target coverage</label>
            <input
              id="target-coverage"
              type="number"
              min="0.01"
              max="0.99"
              step="0.05"
              value={targetCoverage}
              onChange={(event) => setTargetCoverage(event.currentTarget.value)}
            />
            <label htmlFor="model-version">Model version label</label>
            <input
              id="model-version"
              value={modelVersion}
              onChange={(event) => setModelVersion(event.currentTarget.value)}
            />
            <label htmlFor="n-members">Ensemble members</label>
            <input id="n-members" type="number" value={nMembers} onChange={(event) => setNMembers(event.currentTarget.value)} />
            <label htmlFor="n-bootstrap">Bootstrap resamples</label>
            <input id="n-bootstrap" type="number" value={nBootstrap} onChange={(event) => setNBootstrap(event.currentTarget.value)} />
            <label htmlFor="lgbm-estimators">LightGBM estimators</label>
            <input id="lgbm-estimators" type="number" min="1" value={nEstimators} onChange={(event) => setNEstimators(event.currentTarget.value)} />
            <label htmlFor="lgbm-leaves">LightGBM leaves</label>
            <input id="lgbm-leaves" type="number" min="2" value={numLeaves} onChange={(event) => setNumLeaves(event.currentTarget.value)} />
            <label htmlFor="lgbm-learning-rate">LightGBM learning rate</label>
            <input id="lgbm-learning-rate" type="number" min="0.000001" step="any" value={learningRate} onChange={(event) => setLearningRate(event.currentTarget.value)} />
            {curatedEndpointError === '' ? null : (
              <p className="form-error" role="alert">
                Curated endpoints unavailable: {curatedEndpointError}
              </p>
            )}

            {drafts.map((draft, index) => (
              <fieldset key={index} className="endpoint-draft">
                <legend>Endpoint {index + 1}</legend>
                <label htmlFor={`endpoint-curated-${index}`}>Endpoint {index + 1} curated preset</label>
                <select
                  id={`endpoint-curated-${index}`}
                  value={draft.curated_name}
                  onChange={(event) => chooseCuratedEndpoint(index, event.currentTarget.value)}
                >
                  <option value="">Custom endpoint</option>
                  {curatedEndpoints.map((endpoint) => (
                    <option value={endpoint.name} key={endpoint.name}>
                      {endpoint.name}
                    </option>
                  ))}
                </select>
                {draft.curated_name === '' ? null : (
                  <button
                    type="button"
                    disabled={
                      curatedEndpoints.find((item) => item.name === draft.curated_name)
                        ?.lgbm_params === null
                    }
                    onClick={() => useNestedCvCapacity(draft.curated_name)}
                  >
                    Use {draft.curated_name} nested-CV capacity
                  </button>
                )}
                <label htmlFor={`endpoint-name-${index}`}>Endpoint {index + 1} name</label>
                <input
                  id={`endpoint-name-${index}`}
                  value={draft.name}
                  onChange={(event) => updateDraft(index, { name: event.currentTarget.value })}
                />
                <label htmlFor={`endpoint-task-${index}`}>Endpoint {index + 1} task type</label>
                <select
                  id={`endpoint-task-${index}`}
                  value={draft.task_type}
                  onChange={(event) =>
                    updateDraft(index, { task_type: event.currentTarget.value as TaskType })
                  }
                >
                  <option value="regression">regression</option>
                  <option value="binary">binary</option>
                </select>
                <label htmlFor={`endpoint-branch-${index}`}>Endpoint {index + 1} branch</label>
                <select
                  id={`endpoint-branch-${index}`}
                  value={draft.branch}
                  onChange={(event) =>
                    updateDraft(index, { branch: event.currentTarget.value as BranchName })
                  }
                >
                  <option value="branch_b">branch_b</option>
                  <option value="branch_a">branch_a</option>
                  <option value="branch_c">branch_c</option>
                </select>
                <label htmlFor={`endpoint-csv-${index}`}>Endpoint {index + 1} training CSV path</label>
                <input
                  id={`endpoint-csv-${index}`}
                  value={draft.training_csv}
                  onChange={(event) => updateDraft(index, { training_csv: event.currentTarget.value })}
                />
                <label htmlFor={`endpoint-digest-${index}`}>Endpoint {index + 1} expected digest</label>
                <input
                  id={`endpoint-digest-${index}`}
                  value={draft.expected_digest}
                  onChange={(event) => updateDraft(index, { expected_digest: event.currentTarget.value })}
                />
                <label htmlFor={`endpoint-date-column-${index}`}>Endpoint {index + 1} date column</label>
                <input
                  id={`endpoint-date-column-${index}`}
                  value={draft.date_column}
                  onChange={(event) => updateDraft(index, { date_column: event.currentTarget.value })}
                  placeholder="Optional CSV date column"
                />
                <label htmlFor={`endpoint-direction-${index}`}>Endpoint {index + 1} weight direction</label>
                <select
                  id={`endpoint-direction-${index}`}
                  value={draft.direction}
                  onChange={(event) =>
                    updateDraft(index, {
                      direction: event.currentTarget.value === 'lower' ? 'lower' : 'higher',
                    })
                  }
                >
                  <option value="higher">higher is better (+)</option>
                  <option value="lower">lower is better (−)</option>
                </select>
                <label htmlFor={`endpoint-magnitude-${index}`}>Endpoint {index + 1} weight magnitude</label>
                <input
                  id={`endpoint-magnitude-${index}`}
                  type="number"
                  min="0.001"
                  step="0.1"
                  value={draft.magnitude}
                  onChange={(event) => updateDraft(index, { magnitude: Number(event.currentTarget.value) })}
                />
                {drafts.length === 1 ? null : (
                  <button
                    type="button"
                    onClick={() => setDrafts((current) => current.filter((_, i) => i !== index))}
                  >
                    Remove endpoint
                  </button>
                )}
              </fieldset>
            ))}
            <button type="button" onClick={() => setDrafts((current) => [...current, blankEndpoint()])}>
              Add endpoint
            </button>
            <button type="button" onClick={submitScreening}>
              Submit screening job
            </button>
            {formError === '' ? null : <p className="form-error">{formError}</p>}
          </section>
        </aside>

        <div className="workspace">
          {library !== null && <ValidationPanel summary={library.validation_summary} />}

          {outcome.kind === 'pending' && (
            <section className="panel pending-panel" role="status">
              <h2>Screening job {outcome.state}</h2>
              <p>{outcome.message}</p>
              {outcome.jobId === null ? null : <p>Job: <code>{outcome.jobId}</code></p>}
            </section>
          )}
          {outcome.kind === 'failed' && <FailurePanel failure={outcome.failure} />}

          {report === null || point === undefined || curve === null ? (
            <section className="panel empty-state">
              <h2>No Screening Report yet</h2>
              <p>
                Upload a SMILES CSV, pin at least one labelled local corpus, then submit a job.
                Predictions, conformal intervals, applicability-domain status, the coverage dial
                and the prioritized shortlist appear here from the API. No results are shown before
                a run.
              </p>
            </section>
          ) : (
            <>
              <StatusBanners banners={report.banners} />
              <section className="panel report-head">
                <div>
                  <h2>Screening Report</h2>
                  <p className="muted">Status: {report.status}</p>
                </div>
                <div className="report-head__actions">
                  {links === null ? null : (
                    <>
                      <a href={links.json} download="screening-report.json">Export JSON</a>
                      <a href={links.html} download="screening-report.html">Export HTML</a>
                      <a href={links.pdf} download="screening-report.pdf">Export PDF</a>
                    </>
                  )}
                  <label htmlFor="curve-endpoint">Curve endpoint</label>
                  <select
                    id="curve-endpoint"
                    value={activeEndpoint}
                    onChange={(event) => {
                      const name = event.currentTarget.value;
                      setActiveEndpoint(name);
                      setPointIndex(null);
                    }}
                  >
                    {report.endpoints.map((endpoint) => (
                      <option value={endpoint.name} key={endpoint.name}>
                        {endpoint.name}
                      </option>
                    ))}
                  </select>
                </div>
              </section>

              <CoverageDial
                endpointName={curveEndpoint}
                curve={curve}
                points={points}
                point={point}
                retainedCount={retainedIds.size}
                setAsideCount={report.compounds.length - retainedIds.size}
                onPointChange={(next) => setPointIndex(next.index)}
              />

              <div className="workspace__grid">
                <LibraryTable
                  compounds={report.compounds}
                  endpointNames={report.endpoints.map((endpoint) => endpoint.name)}
                  retainedIds={retainedIds}
                  selectedId={selectedId}
                  onSelect={setSelectedId}
                />
                <CompoundDetail compound={selectedCompound} flags={flags} />
              </div>
              <ShortlistPanel
                shortlist={report.shortlist}
                retainedIds={retainedIds}
                onWeightChange={applyWeight}
                onSelect={setSelectedId}
              />
            </>
          )}
        </div>
      </div>
    </main>
  );
}
