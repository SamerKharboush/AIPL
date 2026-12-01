export type TaskType = 'binary' | 'regression';
export type BranchName = 'branch_a' | 'branch_b' | 'branch_c';
export type SplitKind = 'random' | 'scaffold' | 'temporal';
export type JobState = 'queued' | 'running' | 'succeeded' | 'failed';

export interface EndpointRequest {
  name: string;
  task_type: TaskType;
  branch: BranchName;
  training_csv: string;
  expected_digest: string;
  date_column?: string | null;
}

export interface ScreeningJobRequest {
  library_digest: string;
  seed: number;
  split_kind: SplitKind;
  target_coverage: number;
  endpoints: EndpointRequest[];
  weights: Record<string, number>;
  model_version: string;
  lgbm_params: {
    n_estimators: number;
    num_leaves: number;
    learning_rate: number;
  };
  n_members: number;
  n_bootstrap: number;
}

export interface CuratedEndpoint {
  name: string;
  task_type: TaskType;
  training_csv: string;
  expected_digest: string;
  date_column: string | null;
  lgbm_params: ScreeningJobRequest['lgbm_params'] | null;
}

export interface Rejection {
  row_index: number;
  smiles: string;
  reason: string;
  message: string;
}

export interface ValidationSummary {
  dataset_digest: {
    algorithm: string;
    hexdigest: string;
    n_rows: number;
  };
  n_input_rows: number;
  n_accepted: number;
  n_rejected: number;
  rejections_by_reason: Record<string, number>;
  rejections: Rejection[];
  duplicate_full_structure_keys: number;
  duplicate_skeleton_structure_keys: number;
}

export interface LibraryResponse {
  library_digest: string;
  validation_summary: ValidationSummary;
  provenance: Record<string, unknown>;
}

export interface JobSubmitResponse {
  job_id: string;
  state: string;
  provenance: Record<string, unknown>;
}

export interface LeakageFinding {
  kind: string;
  severity: string;
  message: string;
  count: number;
  examples: string[];
}

export interface JobFailure {
  code: string;
  message: string;
  exception_type: string | null;
  endpoint: string | null;
  leakage_report: {
    findings: LeakageFinding[];
    checks_run: string[];
  } | null;
}

export interface JobStatusResponse {
  job_id: string;
  state: string;
  failure: JobFailure | null;
  provenance: Record<string, unknown>;
  result_available: boolean;
}

export type ConformalEvidence =
  | {
      target_coverage: number;
      conformal_interval: [number, number];
      conformal_set: null;
    }
  | {
      target_coverage: number;
      conformal_set: number[];
      conformal_interval: null;
    };

export interface Prediction {
  endpoint: string;
  model_version: string;
  value: number;
  uncertainty: number;
  conformal: ConformalEvidence;
  in_domain: boolean;
}

export interface RiskCoverage {
  scope: string;
  coverages: number[];
  risks: number[];
  n_rows: number;
  target_coverage: number;
}

export interface EndpointReport {
  name: string;
  task_type: TaskType;
  branch: string;
  training_digest: string;
  model_version: string;
  gated_model_version: string;
  target_coverage: number;
  risk_coverage: RiskCoverage;
  model_card_markdown: string;
}

export interface CompoundReport {
  compound_id: string;
  smiles: string;
  predictions: Prediction[];
}

export interface LiabilityFlag {
  compound_id: string;
  endpoint: string;
  predicted_value: number;
  uncertainty: number;
  conformal: ConformalEvidence;
  in_domain: boolean;
  model_version: string;
  reasons: string[];
}

export interface RankedCompound {
  compound_id: string;
  smiles: string;
  score: number;
  rank: number;
  out_of_domain: boolean;
  flags: LiabilityFlag[];
}

export interface Shortlist {
  weights: Array<[string, number]>;
  penalty_rule: string;
  items: RankedCompound[];
}

export interface ScreeningReport {
  schema_version: string;
  status: string;
  banners: string[];
  provenance: Record<string, unknown>;
  validation_summary: ValidationSummary;
  endpoints: EndpointReport[];
  compounds: CompoundReport[];
  liability_flags: LiabilityFlag[];
  shortlist: Shortlist;
  unavailable_branches: Array<{ name: string; reason: string }>;
  refusals: unknown[];
}

export interface ReportJsonResponse {
  job_id: string;
  provenance: Record<string, unknown>;
  report: ScreeningReport;
}
