// Client for the UNDE service. Types mirror src/unde/api/app.py.

export type ModelState =
  | "implemented-and-verified"
  | "implemented-unverified"
  | "blocked"
  | "not started";

export interface ModelRow {
  id: string;
  name: string;
  family: string;
  engine: string;
  mechanism: string;
  domains: string[];
  substrates: string[];
  state: ModelState;
  time: string;
  randomness: string;
  state_type: string;
}

export interface ParamSpec {
  name: string;
  symbol: string;
  meaning: string;
  unit: string;
  kind: "scalar" | "scalar-or-node-vector" | "vector" | "choice";
  lower: number | null;
  upper: number | null;
  choices: string[];
  default: ParamValue | null;
  default_origin: "source" | "chosen" | "none";
  default_reason: string;
}

export type ParamValue = number | string | number[];

export interface RuleInfo {
  kind: string;
  mode: string | null;
  needs_max_time: boolean;
  single_start: boolean;
  init_modes: string[];
  states: string[];
  time_label: string;
}

export interface Spec {
  id: string;
  name: string;
  engine: string;
  summary: string;
  notes: string;
  states: string[];
  /** kinds of substrate the model runs on: "static", "multilayer" or "none" (no network) */
  substrates: string[];
  rule: RuleInfo;
  variants: Record<string, RuleInfo>;
  params: ParamSpec[];
  source: {
    registry_source: string;
    implemented_from: string;
    url: string;
    read: string;
    locations: string;
    substitute: boolean;
    notes: string;
  };
  verification: { test: string; file: string; outcome: string }[];
}

export interface ModelDetail {
  row: Record<string, unknown> & { id: string; name: string; family: string; engine: string; mechanism: string; source: string };
  state: ModelState;
  state_note: string;
  blocked_reason: string | null;
  spec: Spec | null;
  relations: { from: string; to: string; relation: string; note: string; other: string; other_name: string }[];
  aliases: Record<string, string>[];
  concepts: Record<string, string>[];
}

export interface Meta {
  version: string;
  n_models: number;
  state_counts: Record<string, number>;
  engines: { code: string; name: string; method: string; models: number; implemented: boolean }[];
  families: string[];
  domains: string[];
  substrates: string[];
  limits: { max_draw_nodes: number; max_nodes: number; max_ensemble: number };
}

export interface GeneratorField {
  name: string;
  label: string;
  kind: "int" | "float" | "bool" | "json";
  default: unknown;
  help: string;
  min?: number;
  max?: number;
}
export interface GeneratorInfo {
  name: string;
  label: string;
  summary: string;
  seeded: boolean;
  fields: GeneratorField[];
}

export interface NetworkInfo {
  id: string;
  name: string;
  spec: { generator: string; args: Record<string, unknown>; seed: number | null } | null;
  reproducible: boolean;
  n_nodes: number;
  n_edges: number;
  directed: boolean;
  weighted: boolean;
  mean_degree: number;
  max_degree: number;
  n_components?: number;
  largest_component?: number;
  spectral_radius?: number;
  isolated_nodes: number;
  degree_distribution: { k: number[]; p: number[] };
  drawable: boolean;
  fingerprint: string;
  kind: "static" | "multilayer" | "adaptive" | "higher-order";
  layers?: { name: string; n_edges: number; mean_degree: number }[];
  /** higher-order networks: the groups the nodes sit in */
  groups?: { n_groups: number; sizes: number[]; counts: number[]; partition: boolean };
  /** adaptive (activity-driven) networks */
  activity?: { mean: number; min: number; max: number; contacts_per_activation: number };
}

export interface B64 {
  dtype: "int32" | "int8" | "float32";
  n: number;
  b64: string;
}
export interface Layout {
  n: number;
  x: B64;
  y: B64;
  degree: B64;
  edges: B64;
  edges_total: number;
  edges_shown: number;
}

export interface ExperimentRequest {
  network_id: string | null;
  model: string;
  variant: string | null;
  params: Record<string, ParamValue>;
  initial: { mode: string; count: number; nodes: number[] };
  seed: number;
  max_time: number | null;
  max_steps: number | null;
  kind: "single" | "ensemble";
  n: number;
}

export interface CheckResult {
  ok: boolean;
  errors: string[];
  hints: { level: "info" | "warn"; text: string }[];
}

export interface Job {
  id: string;
  kind: "single" | "ensemble";
  network_id: string | null;
  model: { id: string; name: string };
  config: Record<string, unknown>;
  finished: boolean;
  frame_kind?: "states" | "values" | "walker" | "series";
  states?: string[];
  series_labels?: string[];
  time_label?: string;
  event_driven?: boolean;
  n?: number;
  done?: number;
  result_id?: string | null;
}

export type Summary = Record<string, { mean: number; sem: number | null; min: number; median: number; max: number }>;

export type StreamMessage =
  | { type: "init"; kind: "states" | "values" | "walker" | "series"; states: string[]; history_t: number[]; history: number[][]; node: B64 }
  | { type: "init"; kind: "ensemble"; n: number; done: number }
  | { type: "frame"; kind: string; index: number; t: number; counts?: number[]; nodes?: B64; codes?: B64; values?: B64; stats?: Record<string, number> }
  | { type: "batch"; done: number; n: number; scalars: Record<string, number[]> }
  | { type: "done"; finished: boolean; stopped: boolean; result_id?: string | null; stop_reason?: string | null; scalars?: Record<string, number | string | string[] | null>; summary?: Summary; stop_reasons?: Record<string, number>; wall_seconds?: number; threads?: number; done?: number; n?: number }
  | { type: "error"; message: string };

export class ApiError extends Error {}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail))
        msg = body.detail.map((d: { loc?: string[]; msg: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
    } catch {
      /* keep the status text */
    }
    throw new ApiError(msg);
  }
  return (await r.json()) as T;
}

export const get = <T,>(url: string, signal?: AbortSignal): Promise<T> => fetch(url, { signal }).then((r) => handle<T>(r));

export const post = <T,>(url: string, body: unknown, signal?: AbortSignal): Promise<T> =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal }).then((r) => handle<T>(r));

export const getText = (url: string): Promise<string> =>
  fetch(url).then((r) => {
    if (!r.ok) throw new ApiError(`${r.status} ${r.statusText}`);
    return r.text();
  });

export function decode(a: B64): Int32Array | Int8Array | Float32Array {
  const bin = atob(a.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (a.dtype === "int32") return new Int32Array(bytes.buffer);
  if (a.dtype === "float32") return new Float32Array(bytes.buffer);
  return new Int8Array(bytes.buffer);
}

export function streamUrl(runId: string): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/api/runs/${runId}/stream`;
}

export const STATE_LABEL: Record<ModelState, string> = {
  "implemented-and-verified": "Verified",
  "implemented-unverified": "Unverified",
  blocked: "Blocked",
  "not started": "Not implemented",
};

export function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (Number.isInteger(v)) return v.toLocaleString("en-US");
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e7)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toLocaleString("en-US", { maximumFractionDigits: 6 });
}

// ---- stored results, extremes, explain (Phase 3) ----
export interface ResultMeta {
  id: string;
  name: string;
  created: string;
  kind: "single" | "ensemble";
  model: string;
  model_name: string;
  variant: string | null;
  network: string;
  n_nodes: number | null;
  params: Record<string, unknown>;
  seed: number;
  n_realisations: number;
}
export interface ResultDetail extends ResultMeta {
  config: Record<string, unknown> & { init: { mode: string; count: number }; stop: { max_time: number | null; max_steps: number | null }; graph: { generator: string; args: Record<string, unknown>; seed: number | null } | null };
  provenance: Record<string, unknown>;
  // single
  stop_reason?: string;
  t?: number[];
  series?: Record<string, number[]>;
  time_label?: string;
  // ensemble: scalars are arrays; single: numbers
  scalars: Record<string, number[] | number | string | string[] | null>;
  summary?: Summary;
  stop_reasons?: Record<string, number>;
}
export interface TailFit {
  error?: string;
  alpha: number;
  xmin: number;
  n_tail: number;
  n: number;
  discrete: boolean;
  alpha_se: number;
  alpha_ci: [number, number] | null;
  xmin_ci: [number, number] | null;
  p_value: number | null;
  n_boot: number;
  line: { x: number[]; p: number[] };
  comparisons: { alternative: string; loglik_ratio: number; p_value: number; favours: string }[];
}
export interface Extremes {
  scalar: string;
  n: number;
  min: number;
  max: number;
  ccdf: { x: number[]; p: number[] };
  tail: TailFit;
  empirical_levels: { m: number; value: number }[];
  gpd: { error?: string; threshold: number; xi: number; xi_se: number | null; sigma: number; n_exceed: number; rate: number; levels: { m: number; estimate: number; low: number | null; high: number | null; extrapolated: boolean }[] };
  exceed?: { threshold: number; estimate: number; n_hits: number; n: number; interval: [number, number] };
}
export interface EarlyWarning {
  window: number;
  t: number[];
  x: number[];
  t_indicator: number[];
  indicators: Record<string, (number | null)[]>;
  tau: Record<string, number | null>;
  p_value: Record<string, number | null>;
  n_surrogates: number;
}
export interface Explanation {
  id: string;
  name: string;
  summary: string;
  family: string;
  engine: string;
  mechanism: string;
  steps: string[];
  parameters: { name: string; symbol: string; meaning: string; default: ParamValue | null; origin: string; reason: string }[];
  watch: string[];
  source: Spec["source"];
  thresholds: string[];
  notes: string;
}
export interface Concept {
  Concept: string;
  Type: string;
  Definition: string;
  "Related registry entries": string | null;
  Source: string | null;
}
export const send = <T,>(method: "PATCH" | "DELETE", url: string, body?: unknown): Promise<T> =>
  fetch(url, { method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) }).then((r) => handle<T>(r));

export function resultTitle(m: ResultMeta): string {
  if (m.name) return m.name;
  const p = Object.entries(m.params).filter(([, v]) => typeof v === "number").map(([k, v]) => `${k} ${v}`).join(", ");
  return `${m.model_name || m.model}${p ? ` · ${p}` : ""}`;
}
export function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
