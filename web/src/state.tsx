import { createContext, useContext } from "react";
import type { ExperimentRequest, Job, NetworkInfo } from "./api";
import type { Preset } from "./guides";

export type Theme = "light" | "dark";
export type Page = "models" | "network" | "experiment" | "run" | "results" | "compare" | "discover" | "lab";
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
  /** settings a guide wants the Experiment page to show; `key` changes with every request */
  preset: (Preset & { key: number }) | null;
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
  // structural and load models: gone, set aside, still standing
  vacant: "--series-neutral",
  removed: "--series-neutral",
  "removed at start": "--series-neutral",
  occupied: "--series-aqua",
  "outside giant": "--series-aqua",
  "small cluster": "--series-aqua",
  pruned: "--series-orange",
  overloaded: "--series-orange",
  "giant component": "--series-blue",
  "largest cluster": "--series-blue",
  remaining: "--series-blue",
  working: "--series-blue",
  "largest component": "--series-magenta",
  // opinions, payments, flows
  against: "--series-neutral",
  "in favour": "--series-orange",
  negative: "--series-blue",
  neutral: "--series-neutral",
  positive: "--series-orange",
  solvent: "--series-neutral",
  "in default": "--series-orange",
  undistressed: "--series-neutral",
  distressed: "--series-orange",
  unassigned: "--series-neutral",
  assigned: "--series-blue",
  demand: "--series-orange",
  neither: "--series-neutral",
  supply: "--series-blue",
  "positive bar": "--series-orange",
  "negative bar": "--series-blue",
  "carrying current": "--series-aqua",
  "no current": "--series-neutral",
};
const FALLBACK = ["--series-neutral", "--series-orange", "--series-blue", "--series-aqua"];

/** Colour of a state: fixed by the state's name, so it never changes between charts. */
export function stateColor(name: string, index: number, forNode = false): string {
  // "inactive" is the resting state of activation models (first state) and, in DebtRank, the
  // state of a node that has already passed its distress on (third state)
  const v = name === "inactive" && index === 2 ? "--series-blue" : STATE_VAR[name] ?? FALLBACK[index % FALLBACK.length]!;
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
  vacant: "Vacant",
  occupied: "Occupied, outside giant",
  "outside giant": "Outside giant",
  "giant component": "Giant component",
  removed: "Removed at start",
  "removed at start": "Removed at start",
  pruned: "Pruned",
  remaining: "In the core",
  "small cluster": "Failed (cut off)",
  "largest cluster": "Largest mutual cluster",
  overloaded: "Failed by overload",
  working: "Working",
  "largest component": "Largest component",
  F: "Fraction that has adopted",
  adopters: "Adopters so far",
  sales: "Sales rate",
  events: "Events so far",
  intensity: "Event rate",
  population: "Individuals in this generation",
  "total so far": "Individuals so far",
  against: "Against",
  "in favour": "In favour",
  negative: "Negative opinion",
  neutral: "Neutral",
  positive: "Positive opinion",
  "mean opinion": "Average opinion",
  "mean conviction": "Average strength of opinion",
  "order parameter": "Order parameter (1 = all moving the same way)",
  "opinion groups": "Separate opinion groups",
  "opinion range": "Distance between the lowest and highest opinion",
  r: "Order parameter r (1 = all in step)",
  "customers per server": "Customers per server",
  "busy share": "Share of servers that are busy",
  "share with 2 or more": "Share of servers with 2 or more customers",
  "share with 3 or more": "Share of servers with 3 or more customers",
  "longest queue": "Longest queue",
  "mean priority on list": "Average priority of the tasks on the list",
  "oldest task on list": "Age of the oldest task on the list",
  "longest wait so far": "Longest wait so far",
  solvent: "Paying in full",
  "in default": "In default",
  "total payments": "Total payments",
  shortfall: "Shortfall (owed but not paid)",
  undistressed: "Not in distress",
  distressed: "In distress",
  "induced distress": "DebtRank so far",
  unassigned: "Without an object",
  assigned: "Holding an object",
  "assigned persons": "Persons holding an object",
  bids: "Bids so far",
  "highest price": "Highest price",
  demand: "Draws power",
  neither: "Neither",
  supply: "Feeds power in",
  "largest line flow": "Largest flow on a line",
  "positive bar": "Positive bar",
  "negative bar": "Negative bar",
  "carrying current": "Carrying current",
  "no current": "No current",
  "burnt fuses": "Burnt fuses",
  conductance: "Conductance between the bars",
  "breaking voltage": "Voltage needed to burn the next fuse",
};
export const stateName = (s: string): string => STATE_NAME[s] ?? s;
