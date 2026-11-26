import type { CurvePoint } from '../view';
import { formatNumber, formatPercent } from '../view';
import type { RiskCoverage } from '../types';

interface CoverageDialProps {
  endpointName: string;
  curve: RiskCoverage;
  points: CurvePoint[];
  point: CurvePoint;
  retainedCount: number;
  setAsideCount: number;
  onPointChange: (point: CurvePoint) => void;
}

const WIDTH = 720;
const HEIGHT = 200;
const PAD = 32;

export function CoverageDial({
  endpointName,
  curve,
  points,
  point,
  retainedCount,
  setAsideCount,
  onPointChange,
}: CoverageDialProps) {
  const maxRisk = Math.max(...curve.risks, Number.EPSILON);
  const x = (coverage: number) => PAD + coverage * (WIDTH - 2 * PAD);
  const y = (risk: number) => HEIGHT - PAD - (risk / maxRisk) * (HEIGHT - 2 * PAD);
  const polyline = points.map((item) => `${x(item.coverage)},${y(item.risk)}`).join(' ');
  const last = points[points.length - 1];
  const maxIndex = Math.max(0, points.length - 1);

  return (
    <section className="coverage-dial" aria-labelledby="coverage-dial-title">
      <div className="coverage-dial__heading">
        <div>
          <p className="eyebrow">Primary control</p>
          <h2 id="coverage-dial-title">Coverage dial</h2>
          <p className="coverage-dial__endpoint">Curve: {endpointName}</p>
        </div>
        <output className="coverage-dial__readout" data-testid="error-at-coverage" aria-live="polite">
          <span>{formatPercent(point.coverage)} coverage</span>
          <strong>error is {formatNumber(point.risk)}</strong>
          <span>{retainedCount} retained · {setAsideCount} set aside</span>
        </output>
      </div>

      <label className="coverage-dial__label" htmlFor="coverage-range">
        Retain the most-confident compounds up to the selected coverage
      </label>
      <input
        id="coverage-range"
        className="coverage-dial__range"
        type="range"
        min={0}
        max={maxIndex}
        step={1}
        value={point.index}
        onChange={(event) => {
          const next = points[Number(event.currentTarget.value)];
          if (next !== undefined) {
            onPointChange(next);
          }
        }}
        aria-valuetext={`${formatPercent(point.coverage)} coverage, error is ${formatNumber(point.risk)}`}
      />
      <div className="coverage-dial__ticks" aria-hidden="true">
        <span>0%</span>
        <span>{formatPercent(last?.coverage ?? 1)}</span>
      </div>

      <svg
        className="coverage-dial__chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`Risk-coverage curve for ${endpointName}; ${points.length} measured points`}
        data-testid="risk-coverage-chart"
      >
        <line x1={PAD} y1={HEIGHT - PAD} x2={WIDTH - PAD} y2={HEIGHT - PAD} className="chart-axis" />
        <line x1={PAD} y1={PAD} x2={PAD} y2={HEIGHT - PAD} className="chart-axis" />
        <polyline points={polyline} className="chart-line" data-testid="risk-coverage-line" />
        <line
          x1={x(point.coverage)}
          y1={PAD}
          x2={x(point.coverage)}
          y2={HEIGHT - PAD}
          className="chart-marker-line"
        />
        <circle cx={x(point.coverage)} cy={y(point.risk)} r={7} className="chart-marker" />
      </svg>
      <p className="coverage-dial__scope">
        Error values are the API&apos;s measured points on the labelled calibration split. {curve.scope}
      </p>
    </section>
  );
}
