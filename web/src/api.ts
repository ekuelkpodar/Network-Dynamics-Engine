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
  kind: "scalar" | "scalar-or-node-vector" | "choice";
  lower: number | null;
  upper: number | null;
  choices: string[];
  default: number | string | null;
  default_origin: "source" | "chosen" | "none";
  default_reason: string;
}

export interface RuleInfo {
  kind: string;
  mode: string | null;
  needs_max_time: boolean;
  single_start: boolean;
  init_modes: string[];
}

export interface Spec {
  id: string;
  name: string;
  engine: string;
  summary: string;
  notes: string;
  states: string[];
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
  network_id: string;
  model: string;
  variant: string | null;
  params: Record<string, number | string>;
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
  network_id: string;
  model: { id: string; name: string };
  config: Record<string, unknown>;
  finished: boolean;
  frame_kind?: "states" | "values" | "walker";
  states?: string[];
  series_labels?: string[];
  time_label?: string;
  event_driven?: boolean;
  n?: number;
  done?: number;
}

export type Summary = Record<string, { mean: number; sem: number | null; min: number; median: number; max: number }>;

export type StreamMessage =
  | { type: "init"; kind: "states" | "values" | "walker"; states: string[]; history_t: number[]; history: number[][]; node: B64 }
  | { type: "init"; kind: "ensemble"; n: number; done: number }
  | { type: "frame"; kind: string; index: number; t: number; counts?: number[]; nodes?: B64; codes?: B64; values?: B64; stats?: Record<string, number> }
  | { type: "batch"; done: number; n: number; scalars: Record<string, number[]> }
  | { type: "done"; finished: boolean; stopped: boolean; stop_reason?: string | null; scalars?: Record<string, number | string | string[] | null>; summary?: Summary; stop_reasons?: Record<string, number>; wall_seconds?: number; threads?: number; done?: number; n?: number }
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
