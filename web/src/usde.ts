// Client for the USDE discovery routes (src/usde/api.py), mounted at /api/usde.
import { get, post } from "./api";

export const CANDIDATE_LABEL = "candidate (not a verified UNDE model)";

export interface Variable { name: string; dtype: string; unit: string | null; role: string | null }
export interface DataSchema { kind: string; variables: Variable[]; time_column: string | null; n_rows: number | null; n_nodes: number | null; n_edges: number | null; notes: string[] }
export interface DatasetVersion { version: string; created: string; filename: string; format: string; size_bytes: number; data_schema: DataSchema }
export interface Dataset { id: string; name: string; description: string; created: string; versions: DatasetVersion[] }
export interface Finding { code: string; severity: string; message: string; columns: string[] }
export interface Recommendation { text: string; engine_id: string | null; available: boolean }
export interface ColumnProfile { name: string; min: number | null; max: number | null; median: number | null }
export interface Profile { columns: ColumnProfile[]; findings: Finding[]; recommendations: Recommendation[]; cannot_assess: string[]; not_run: string[]; markdown: string }
export interface EngineSpec { id: string; name: string; package: string; status: string; summary: string; data_kinds: string[]; backends: string[]; status_reason: string }
export interface Metrics { rmse_validation: number | null; rmse_test: number | null; r2_validation: number | null }
export interface Candidate { id: string; infix: string; latex: string; lhs: string | null; complexity: number; metrics: Metrics; backend: string; on_pareto_front: boolean; recommended: boolean; selection_rate: number | null; evidence_status: string }
export interface Warning { code: string; message: string; severity: string }
export interface BackendRun { backend: string; status: string; seconds: number; n_candidates: number; message: string }
export interface DiscoveryResult { engine_id: string; candidates: Candidate[]; recommended_id: string | null; ranking_rule: string; warnings: Warning[]; backends: BackendRun[]; details?: Record<string, unknown> }
export interface Experiment { id: string; name: string; status: string; error: string | null; configuration: Configuration }
export interface Configuration {
  engine_id: string;
  dataset: { dataset_id: string; version: string };
  objective: { task: string; target?: string | null; inputs?: string[]; time_column?: string | null; states?: string[] };
  backends: string[];
  split: string;
  seed: number;
  time_limit_s: number;
  options: Record<string, unknown>;
}
export interface JobStatus { id: string; status: string; progress: { fraction: number; message: string }; error: string | null }

export const U = "/api/usde";

export async function upload(file: File): Promise<{ dataset: Dataset; version: DatasetVersion }> {
  const r = await fetch(`${U}/datasets?filename=${encodeURIComponent(file.name)}&name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `${r.status} ${r.statusText}`);
  return body;
}

export const listDatasets = () => get<Dataset[]>(`${U}/datasets`);
export const profileOf = (id: string) => get<Profile>(`${U}/datasets/${id}/profile`);
export const engines = () => get<EngineSpec[]>(`${U}/discovery/engines`);
export const submitJob = (configuration: Configuration, name = "") => post<{ id: string; status: string }>(`${U}/discovery/jobs`, { configuration, name });
export const jobStatus = (id: string) => get<JobStatus>(`${U}/discovery/jobs/${id}`);
export const cancelJob = (id: string) => post<JobStatus>(`${U}/discovery/jobs/${id}/cancel`, {});
export const experiment = (id: string) => get<{ experiment: Experiment; result: DiscoveryResult | null }>(`${U}/experiments/${id}`);

export interface CandidateModel { id: string; name: string; kind: string; states: string[]; inputs: string[]; label: string; equations_text: Record<string, string> }
export interface Simulation { candidate: string; label: string; kind: string; t: number[]; series: Record<string, (number | null)[]>; success: boolean; message: string }
export const saveCandidate = (experiment_id: string, candidate_id: string) => post<CandidateModel>(`${U}/candidates`, { experiment_id, candidate_id });
export const simulateCandidate = (id: string, body: Record<string, unknown>) => post<Simulation>(`${U}/candidates/${id}/simulate`, body);
export interface Preview { columns?: string[]; time_column?: string | null; rows?: unknown[][] }
export const previewOf = (id: string, n = 1) => get<Preview>(`${U}/datasets/${id}/preview?n=${n}`);
export interface ArenaRow { contestant: string; status: string; rank?: number; model?: string; rmse_held_out?: number | null; rmse_fit?: number | null; n_params?: number; warnings?: string[]; error?: string; note?: string; tied_with_best?: boolean; t?: number[]; predicted?: (number | null)[] }
export interface Arena { target: string; time_column: string; metric: string; t_split: number; tie: number; rows: ArenaRow[]; observed: { t: number[]; y: (number | null)[] }; winner: string | null }
export const submitArena = (configuration: Configuration, name = "") => post<{ id: string; status: string }>(`${U}/model-selection/jobs`, { configuration, name });
