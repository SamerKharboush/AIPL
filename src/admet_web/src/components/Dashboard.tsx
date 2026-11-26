import { useState } from 'react';
import type { UIEvent } from 'react';
import type {
  CompoundReport,
  JobFailure,
  LiabilityFlag,
  Prediction,
  Shortlist,
  ValidationSummary,
} from '../types';
import { confidenceLabel, formatNumber } from '../view';
import { PredictionCell } from './PredictionCell';

const ROW_HEIGHT = 92;
const VIEWPORT_HEIGHT = 520;
const OVERSCAN = 3;

export function StatusBanners({ banners }: { banners: string[] }) {
  return (
    <section className="banners" aria-label="Report statements" data-testid="report-statements">
      {banners.map((statement) => (
        <p className="banner" key={statement}>
          {statement}
        </p>
      ))}
    </section>
  );
}

export function ValidationPanel({ summary }: { summary: ValidationSummary }) {
  return (
    <section className="panel" aria-labelledby="validation-title">
      <h2 id="validation-title">Library validation</h2>
      <p>
        {summary.n_input_rows} input rows · {summary.n_accepted} accepted ·{' '}
        <strong data-testid="rejected-count">{summary.n_rejected} rejected</strong> ·{' '}
        {summary.duplicate_full_structure_keys} duplicate full Structure Keys
      </p>
      <details>
        <summary>Rejected rows and reasons</summary>
        {summary.rejections.length === 0 ? (
          <p>No rejected rows.</p>
        ) : (
          <div className="rejections-scroll">
            <table>
              <thead>
                <tr>
                  <th>Row</th>
                  <th>SMILES</th>
                  <th>Reason</th>
                  <th>Message</th>
                </tr>
              </thead>
              <tbody>
                {summary.rejections.map((rejection) => (
                  <tr key={rejection.row_index}>
                    <td>{rejection.row_index}</td>
                    <td>
                      <code>{rejection.smiles}</code>
                    </td>
                    <td>{rejection.reason}</td>
                    <td>{rejection.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </section>
  );
}

interface LibraryTableProps {
  compounds: CompoundReport[];
  endpointNames: string[];
  retainedIds: Set<string>;
  selectedId: string | null;
  onSelect: (compoundId: string) => void;
}

export function LibraryTable({
  compounds,
  endpointNames,
  retainedIds,
  selectedId,
  onSelect,
}: LibraryTableProps) {
  const [scrollTop, setScrollTop] = useState(0);
  const rows = compounds.filter((compound) => retainedIds.has(compound.compound_id));
  const start = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN);
  const end = Math.min(
    rows.length,
    Math.ceil((scrollTop + VIEWPORT_HEIGHT) / ROW_HEIGHT) + OVERSCAN,
  );
  const visible = rows.slice(start, end);
  const columns = `minmax(110px, 0.7fr) minmax(150px, 1fr) ${endpointNames
    .map(() => 'minmax(280px, 1.6fr)')
    .join(' ')} minmax(150px, 0.8fr)`;

  function handleScroll(event: UIEvent<HTMLDivElement>) {
    setScrollTop(event.currentTarget.scrollTop);
  }

  return (
    <section className="panel" aria-labelledby="library-title">
      <div className="panel__heading">
        <h2 id="library-title">Compound library</h2>
        <span>
          {rows.length} of {compounds.length} rows shown
        </span>
      </div>
      {rows.length === 0 ? (
        <p>No compounds retained at this coverage.</p>
      ) : (
        <div className="table-viewport" data-testid="library-viewport" onScroll={handleScroll}>
          <div role="table" aria-label="Compound library" aria-rowcount={rows.length}>
            <div role="rowgroup">
              <div role="row" className="table-head" style={{ gridTemplateColumns: columns }}>
                <span role="columnheader">Compound</span>
                <span role="columnheader">SMILES</span>
                {endpointNames.map((name) => (
                  <span role="columnheader" key={name}>
                    {name}
                  </span>
                ))}
                <span role="columnheader">Applicability domain</span>
              </div>
            </div>
            <div
              role="rowgroup"
              className="table-body"
              style={{ height: rows.length * ROW_HEIGHT }}
            >
              {visible.map((compound, offset) => {
                const outOfDomain = compound.predictions.some((prediction) => !prediction.in_domain);
                const index = start + offset;
                return (
                  <div
                    role="row"
                    className={`table-row${selectedId === compound.compound_id ? ' table-row--selected' : ''}`}
                    data-testid="library-row"
                    aria-rowindex={index + 1}
                    key={compound.compound_id}
                    style={{
                      gridTemplateColumns: columns,
                      transform: `translateY(${index * ROW_HEIGHT}px)`,
                    }}
                  >
                    <span role="cell">
                      <button type="button" className="link-button" onClick={() => onSelect(compound.compound_id)}>
                        {compound.compound_id}
                      </button>
                    </span>
                    <span role="cell">
                      <code>{compound.smiles}</code>
                    </span>
                    {endpointNames.map((name) => {
                      const prediction = compound.predictions.find((item) => item.endpoint === name);
                      return (
                        <span role="cell" key={name}>
                          {prediction === undefined ? (
                            <span className="muted">no prediction</span>
                          ) : (
                            <PredictionCell prediction={prediction} />
                          )}
                        </span>
                      );
                    })}
                    <span role="cell">
                      {outOfDomain ? (
                        <span className="ood-badge" data-testid="ood-marker">
                          ! OUT OF DOMAIN
                        </span>
                      ) : (
                        <span className="domain-ok">in domain</span>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

function LiabilityFlagCard({ flag }: { flag: LiabilityFlag }) {
  const prediction: Prediction = {
    endpoint: flag.endpoint,
    model_version: flag.model_version,
    value: flag.predicted_value,
    uncertainty: flag.uncertainty,
    conformal: flag.conformal,
    in_domain: flag.in_domain,
  };
  return (
    <li className="flag-card" data-testid="liability-flag">
      <h4>{flag.endpoint}</h4>
      <PredictionCell prediction={prediction} />
      <dl>
        <dt>AD status</dt>
        <dd>{flag.in_domain ? 'in domain' : 'OUT OF DOMAIN'}</dd>
        <dt>Model version</dt>
        <dd>{flag.model_version}</dd>
        <dt>Conformal evidence</dt>
        <dd>{confidenceLabel(flag.conformal)}</dd>
        <dt>Why raised</dt>
        <dd>{flag.reasons.join(', ')}</dd>
      </dl>
    </li>
  );
}

interface CompoundDetailProps {
  compound: CompoundReport | null;
  flags: LiabilityFlag[];
}

export function CompoundDetail({ compound, flags }: CompoundDetailProps) {
  return (
    <section className="panel" aria-labelledby="detail-title">
      <h2 id="detail-title">Compound detail</h2>
      {compound === null ? (
        <p className="muted">Select a compound row to inspect every endpoint and its flags.</p>
      ) : (
        <>
          <h3>
            {compound.compound_id} · <code>{compound.smiles}</code>
          </h3>
          <ul className="prediction-list">
            {compound.predictions.map((prediction) => (
              <li key={prediction.endpoint}>
                <strong>{prediction.endpoint}</strong>
                <PredictionCell prediction={prediction} />
                <span className="muted">
                  {prediction.in_domain ? 'in domain' : 'OUT OF DOMAIN'} · {prediction.model_version}
                </span>
              </li>
            ))}
          </ul>
          <h3>Liability Flags</h3>
          {flags.length === 0 ? (
            <p className="muted">None raised for this compound.</p>
          ) : (
            <ul className="flag-list">
              {flags.map((flag, index) => (
                <LiabilityFlagCard flag={flag} key={`${flag.endpoint}-${index}`} />
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}

interface ShortlistPanelProps {
  shortlist: Shortlist;
  retainedIds: Set<string>;
  onWeightChange: (endpoint: string, weight: number) => void;
  onSelect: (compoundId: string) => void;
}

export function ShortlistPanel({
  shortlist,
  retainedIds,
  onWeightChange,
  onSelect,
}: ShortlistPanelProps) {
  const items = shortlist.items.filter((item) => retainedIds.has(item.compound_id));
  return (
    <section className="panel" aria-labelledby="shortlist-title">
      <div className="panel__heading">
        <h2 id="shortlist-title">Prioritized shortlist</h2>
        <span>order computed by the API</span>
      </div>
      <p className="muted">Ranking is returned by the API; coverage filtering hides rows without re-ranking them.</p>
      <h3>Endpoint weights</h3>
      <p className="muted">Positive = higher is better. Negative = lower is better. Magnitude = importance.</p>
      <ul className="weight-list">
        {shortlist.weights.map(([endpoint, weight]) => (
          <li key={endpoint}>
            <span>{endpoint}</span>
            <select
              aria-label={`${endpoint} direction`}
              value={weight < 0 ? 'lower' : 'higher'}
              onChange={(event) => {
                const magnitude = Math.abs(weight);
                const signed = event.currentTarget.value === 'lower' ? -magnitude : magnitude;
                onWeightChange(endpoint, signed);
              }}
            >
              <option value="higher">higher is better (+)</option>
              <option value="lower">lower is better (−)</option>
            </select>
            <input
              aria-label={`${endpoint} importance`}
              type="number"
              min="0.001"
              step="0.1"
              value={Math.abs(weight)}
              onChange={(event) => {
                const magnitude = Number(event.currentTarget.value);
                if (magnitude > 0) {
                  onWeightChange(endpoint, weight < 0 ? -magnitude : magnitude);
                }
              }}
            />
            <output>current: {weight > 0 ? '+' : ''}{weight}</output>
          </li>
        ))}
      </ul>
      <p className="penalty-rule" data-testid="penalty-rule">
        {shortlist.penalty_rule}
      </p>
      {items.length === 0 ? (
        <p>No compounds retained at this coverage.</p>
      ) : (
        <table className="plain-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Compound</th>
              <th>SMILES</th>
              <th>Score</th>
              <th>AD status</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => (
              <tr key={item.compound_id} data-testid="shortlist-row">
                <td>{item.rank}</td>
                <td>
                  <button type="button" className="link-button" onClick={() => onSelect(item.compound_id)}>
                    {item.compound_id}
                  </button>
                </td>
                <td>
                  <code>{item.smiles}</code>
                </td>
                <td>{formatNumber(item.score)}</td>
                <td>
                  {item.out_of_domain ? (
                    <span className="ood-badge" data-testid="shortlist-ood-marker">
                      ! OUT OF DOMAIN
                    </span>
                  ) : (
                    'in domain'
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

export function FailurePanel({ failure }: { failure: JobFailure }) {
  const title =
    failure.code === 'leakage_refusal'
      ? 'Screening refused by the leakage audit'
      : failure.code === 'unavailable_endpoint'
        ? 'Endpoint unavailable'
        : 'Screening did not produce a report';
  return (
    <section className="panel failure-panel" data-testid="failure-panel">
      <h2>{title}</h2>
      <p>
        Outcome code <code>{failure.code}</code>
        {failure.endpoint === null ? null : ` · endpoint ${failure.endpoint}`}
      </p>
      <p>{failure.message}</p>
      {failure.leakage_report === null ? null : (
        <>
          <h3>Leakage findings</h3>
          <p>Checks run: {failure.leakage_report.checks_run.join(', ')}</p>
          <table className="plain-table">
            <thead>
              <tr>
                <th>Kind</th>
                <th>Severity</th>
                <th>Count</th>
                <th>Finding</th>
                <th>Examples</th>
              </tr>
            </thead>
            <tbody>
              {failure.leakage_report.findings.map((finding, index) => (
                <tr key={`${finding.kind}-${index}`}>
                  <td>{finding.kind}</td>
                  <td>{finding.severity}</td>
                  <td>{finding.count}</td>
                  <td>{finding.message}</td>
                  <td>{finding.examples.join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </section>
  );
}
