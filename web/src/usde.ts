// Client for the USDE discovery routes (src/usde/api.py), mounted at /api/usde.
import { get, post } from "./api";

export const CANDIDATE_LABEL = "candidate (not a verified UNDE model)";

export interface Variable { name: string; dtype: string; unit: string | null; role: string | null }
export interface DataSchema { kind: string; variables: Variable[]; time_column: string | null; n_rows: number | null; n_nodes: number | null; n_edges: number | null; directed?: boolean; notes: string[] }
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
export interface DiscoveryResult { engine_id: string; configuration?: { seed: number }; candidates: Candidate[]; recommended_id: string | null; ranking_rule: string; warnings: Warning[]; backends: BackendRun[]; details?: Record<string, unknown> }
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

// ---- network structure (D16 structure model selection, WP-S1 to WP-S3) ----
export interface DegreeTail { n: number; mean: number | null; max: number | null; alpha: number | null; xmin: number | null; p_value: number | null; verdict: string }
export interface Fingerprint {
  n_nodes: number; n_edges: number; directed: boolean; weighted: boolean;
  degree: DegreeTail | null; average_clustering: number | null; transitivity: number | null; degree_assortativity: number | null;
  mean_shortest_path: number | null; diameter_lower_bound: number | null; modularity: number | null; n_communities: number;
  largest_component: number; n_components: number; max_core: number; cannot_assess: string[];
}
export const fingerprintOf = (id: string, nNull = 0) => get<Fingerprint>(`${U}/datasets/${id}/fingerprint?n_null=${nNull}`);

export interface FailedPattern { pattern: string; observed: number; low: number; high: number; inside: boolean }
export interface AcceptanceRow { generator: string; accepted: boolean; distance: number | null; n_params: number; n_patterns: number; n_failed: number; threshold: number; miss_rate: number; failed_patterns: FailedPattern[] }
export interface FittedParam { name: string; kind: string; value: unknown; se: number | null; ci_low: number | null; ci_high: number | null }
export interface GeneratorFitOut { generator: string; status: string; reason: string; params: FittedParam[] }
export interface AbcOpinion { status: string; reason?: string; choice?: string; votes?: Record<string, number>; posterior_probability?: number; prior_error_rate?: number; n_per_model?: number; features?: string[] }
export interface StructureDetails {
  observed: { n_nodes: number; n_edges: number; directed: boolean; patterns: Record<string, number> };
  acceptance: AcceptanceRow[];
  selection: { recommended: string | null; best_distance: number | null; within_tolerance: string[]; ranking: string[]; tolerance: number };
  abc: AbcOpinion;
  fits: GeneratorFitOut[];
  not_contested: Record<string, string>;
  options: Record<string, unknown>;
  seconds: number;
}

// ---- growth rules (D16 task growth-rule-discovery, WP-S5) ----
export interface GrowthClassification { tv_constant: number; tv_degree: number; linear_offset: number; tv_linear: number; power_exponent: number; tv_power: number; form: string | null; form_rule: string | null; tolerance: number }
export interface GrowthRow extends AcceptanceRow { process: string; rule: string; fitness: number; classification: GrowthClassification }
export interface GrowthProcess { best: { rule: string; fitness: number; size: number }; generations: number; converged: boolean; n_simulations: number; seconds: number; alternatives: { rule: string; tv: number }[] }
export interface LrgPlateau { tau_from: number; tau_to: number; decades: number; c1: number; gamma: number; scale_invariant: boolean }
export interface LrgScale {
  step: number; n_nodes: number; n_edges: number; mean_degree: number; degree_cv: number | null; max_degree_ratio: number | null;
  average_clustering: number | null; degree_assortativity: number | null;
  curve?: { taus: number[]; specific_heat: number[]; entropy_norm: number[] };
  plateau: LrgPlateau | null; peaks: number[];
  next?: { tau: number; rule: string; n_blocks: number; largest_block: number; mean_block: number; reached_target: boolean };
}
export interface LrgDetails {
  task: "laplacian-rg";
  observed: { n_nodes: number; n_edges: number; components: number; analysed_nodes: number };
  scales: LrgScale[];
  stopped: string;
  specific_heat: { plateau: LrgPlateau | null; c1: number | null; spectral_exponent: number | null };
  invariance: { label: "invariant under LRG" | "not invariant" | "mixed"; degree_invariant: boolean | null; spectral_invariant: boolean;
    comparisons: { step: number; log_mean_degree_ratio: number | null; degree_shape_w1: number }[]; reasons: string[]; rule: string };
  fingerprint_drift: Record<string, { distance: number | null; largest: { pattern: string; z: number }[] }>;
  options: Record<string, unknown>;
  seconds: number;
}
export interface GrowthDetails {
  task: "growth-rule-discovery";
  observed: { n_nodes: number; n_edges: number };
  processes: Record<string, GrowthProcess>;
  acceptance: GrowthRow[];
  selection: { recommended: string | null; recommended_rule: string | null; ranking: string[] };
  options: Record<string, unknown>;
  seconds: number;
}
export interface GraphSimulation { candidate: string; label: string; kind: string; n_nodes: number; n_edges: number; graph_hash: string; patterns: Record<string, number> }

// ---- documents to network (WP-S6) ----
export interface ExtractedLink { source: string; target: string; weight: number; provenance: { file: string; where: string; sentences: number[]; text: string }[] }
export interface ExtractionSummary {
  evidence_status: "extracted"; method: string; settings: Record<string, unknown>;
  files: { name: string; kind: string; sentences: number; pages: number | null }[];
  warnings: Warning[]; isolated_entities: string[]; assumptions: string[];
  n_entities: number; n_links: number; top_links: ExtractedLink[];
}

const toBase64 = (f: File) => new Promise<string>((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve(String(r.result).split(",", 2)[1] ?? "");
  r.onerror = () => reject(r.error ?? new Error(`cannot read ${f.name}`));
  r.readAsDataURL(f);
});

export async function fromDocuments(files: File[], opts: { method: string; terms: string[]; window: number; name: string }):
  Promise<{ dataset: Dataset; version: DatasetVersion; extraction: ExtractionSummary }> {
  const body = { files: await Promise.all(files.map(async (f) => ({ name: f.name, content_base64: await toBase64(f) }))), ...opts };
  const r = await fetch(`${U}/datasets/from-documents`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof out.detail === "string" ? out.detail : `${r.status} ${r.statusText}`);
  return out;
}
