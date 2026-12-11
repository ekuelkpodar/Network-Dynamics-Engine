import { createContext, useContext } from "react";
import type { ExperimentRequest, Job, NetworkInfo } from "./api";

export type Theme = "light" | "dark";
export type Page = "models" | "network" | "experiment" | "run" | "results" | "compare";
export interface ExplainFor {
  model: string;
  params?: Record<string, unknown>;
  variant?: string | null;
  networkId?: string | null;
}

export interface AppState {
  theme: Theme;
  page: Page;
  go: (page: Page) => void;
  /** model highlighted in the Explorer */
  viewModel: string | null;
  setViewModel: (id: string | null) => void;
  /** model chosen for the experiment (always a runnable one) */
  model: string | null;
  setModel: (id: string | null) => void;
  network: NetworkInfo | null;
  setNetwork: (n: NetworkInfo | null) => void;
  request: ExperimentRequest | null;
  job: Job | null;
  startRun: (req: ExperimentRequest, job: Job) => void;
  /** saved result shown on the Results page */
  resultId: string | null;
  openResult: (id: string | null) => void;
  /** four fixed slots, so a result keeps its colour while others come and go */
  compare: (string | null)[];
  toggleCompare: (id: string) => void;
  explain: (what: ExplainFor | null) => void;
}

/** Colour and line style of each Compare slot. */
export const SLOT_VARS = ["--series-orange", "--series-blue", "--series-aqua", "--series-magenta"];
export const SLOT_DASH: ("solid" | "dashed" | "dotted" | [number, number, number, number])[] = ["solid", "dashed", "dotted", [10, 3, 2, 3]];
export const SLOT_LETTER = ["A", "B", "C", "D"];

export const Ctx = createContext<AppState | null>(null);

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("no app context");
  return v;
}

/** Read a CSS custom property of the current theme. */
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

const STATE_VAR: Record<string, string> = {
  S: "--series-neutral",
  inactive: "--series-neutral",
  unvisited: "--series-neutral",
  I: "--series-orange",
  active: "--series-orange",
  visited: "--series-orange",
  R: "--series-blue",
  E: "--series-aqua",
};
const FALLBACK = ["--series-neutral", "--series-orange", "--series-blue", "--series-aqua"];

/** Colour of a state: fixed by the state's name, so it never changes between charts. */
export function stateColor(name: string, index: number, forNode = false): string {
  const v = STATE_VAR[name] ?? FALLBACK[index % FALLBACK.length]!;
  if (forNode && v === "--series-neutral") return cssVar("--node-neutral");
  return cssVar(v);
}

const STATE_NAME: Record<string, string> = {
  S: "Susceptible",
  I: "Infected",
  R: "Removed",
  E: "Exposed",
  inactive: "Inactive",
  active: "Active",
  unvisited: "Not yet visited",
  visited: "Visited",
};
export const stateName = (s: string): string => STATE_NAME[s] ?? s;
