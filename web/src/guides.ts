// Guided walkthroughs: short tours that set up a real experiment step by step.
// Every statement in a guide is either a setting, a description of what the screen
// shows, or a known result that the model's verification tests check.
import type { Page } from "./state";

export interface Preset {
  model: string;
  params?: Record<string, number | string | number[]>;
  count?: number;
  maxTime?: number;
  kind?: "single" | "ensemble";
  n?: number;
  seed?: number;
}

export interface GuideAction {
  /** what the button says */
  label: string;
  network?: { generator: string; args: Record<string, unknown>; seed: number };
  preset?: Preset;
  /** start the run as well as filling in the settings */
  run?: boolean;
  page?: Page;
}

export interface GuideStep {
  title: string;
  text: string;
  action?: GuideAction;
}

export interface Guide {
  id: string;
  title: string;
  summary: string;
  minutes: number;
  steps: GuideStep[];
}

const ER = (n: number, k: number) => ({ generator: "erdos_renyi", args: { n, mean_degree: k }, seed: 1 });

export const GUIDES: Guide[] = [
  {
    id: "epidemic-threshold",
    title: "When does an outbreak take off?",
    summary: "Run the same epidemic below and above its threshold and see why the average outcome hides what happens.",
    minutes: 5,
    steps: [
      {
        title: "A network to spread on",
        text: "We start with a random network of 10,000 people, each linked to 8 others on average. The Network page shows its size, how many links each node has, and a picture.",
        action: { label: "Build this network", network: ER(10000, 8), page: "network" },
      },
      {
        title: "One outbreak, watched live",
        text: "SIR: an infected node infects each susceptible neighbour at rate beta and recovers at rate 1. With beta = 0.3 we are well above the threshold that the \"What to expect\" card on the Experiment page works out for this network. Watch orange (infected) sweep through and blue (removed) take over.",
        action: { label: "Run one outbreak", preset: { model: "PM-003", params: { beta: 0.3 }, count: 5, kind: "single", seed: 1 }, run: true },
      },
      {
        title: "Many outbreaks above the threshold",
        text: "One run is one possible history. Run 500 with the same settings and look at \"Spread of outcomes\": the runs split into two groups, those that died out almost at once and those that reached most of the network. Almost nothing lies in between.",
        action: { label: "Run 500 outbreaks", preset: { model: "PM-003", params: { beta: 0.3 }, count: 1, kind: "ensemble", n: 500, seed: 1 }, run: true },
      },
      {
        title: "The same below the threshold",
        text: "Now beta = 0.1, below the threshold. Every outbreak stays small: there is no second group. The threshold is where the large group first appears, not where the average starts to rise.",
        action: { label: "Run 500 small outbreaks", preset: { model: "PM-003", params: { beta: 0.1 }, count: 1, kind: "ensemble", n: 500, seed: 1 }, run: true },
      },
      {
        title: "Compare the two",
        text: "Both ensembles were saved. Open Results, tick \"Compare\" on each, and the Compare page overlays their distributions and lists the one setting that differs. Use \"Change settings\" on any run to try your own values of beta.",
        action: { label: "Open Results", page: "results" },
      },
    ],
  },
  {
    id: "all-or-nothing",
    title: "Cascades that fizzle or take over",
    summary: "A threshold model where one early adopter usually changes nothing and occasionally changes everything.",
    minutes: 4,
    steps: [
      {
        title: "A sparse network",
        text: "Watts' cascade model needs a sparse network: 10,000 nodes with 3 links each on average.",
        action: { label: "Build this network", network: ER(10000, 3), page: "network" },
      },
      {
        title: "The rule",
        text: "Each node switches on, for good, once at least a fraction phi of its neighbours are on. With phi = 0.18 a node with five or fewer links needs only one active neighbour. Press \"? Explain\" at the top right at any time for the rule in full and where it comes from.",
        action: { label: "Set up the model", preset: { model: "PM-020", count: 1, kind: "single", seed: 3 }, page: "experiment" },
      },
      {
        title: "One seed, many tries",
        text: "Start 500 cascades, each from a single random node. Some stop after a handful of nodes; the others take over nearly the whole network. The histogram has two humps and nothing in between.",
        action: { label: "Run 500 cascades", preset: { model: "PM-020", count: 1, kind: "ensemble", n: 500, seed: 3 }, run: true },
      },
      {
        title: "How likely is the big one?",
        text: "Press \"Tails and rare outcomes in Results\" under the summary. \"Share of runs at least this large\" reads off how often a cascade reaches a given size, with its uncertainty.",
      },
    ],
  },
  {
    id: "robustness",
    title: "How much damage can a network take?",
    summary: "Remove nodes at random from one network, then from two networks that depend on each other, and compare a gradual decline with a sudden collapse.",
    minutes: 6,
    steps: [
      {
        title: "A single network",
        text: "A random network of 10,000 nodes with 4 links each on average.",
        action: { label: "Build this network", network: ER(10000, 4), page: "network" },
      },
      {
        title: "Keep half of the nodes",
        text: "Site percolation keeps each node with a fixed probability and asks how large the biggest connected piece is. Keeping half leaves a giant component: blue nodes are in it, teal ones are kept but cut off, grey ones were removed.",
        action: { label: "Keep 50 %", preset: { model: "PM-073", params: { occupation: 0.5 }, kind: "single", seed: 1 }, run: true },
      },
      {
        title: "Keep one in five",
        text: "The \"What to expect\" card puts the threshold for this network at one quarter. Keeping 20 % is below it: the network falls into small pieces and the largest holds well under 1 % of the nodes. Between these two runs the giant component shrinks smoothly to nothing.",
        action: { label: "Keep 20 %", preset: { model: "PM-073", params: { occupation: 0.2 }, kind: "single", seed: 1 }, run: true },
      },
      {
        title: "Two networks that need each other",
        text: "Now two networks on the same nodes, for example power stations and the computers that control them. A node works only if it is connected in both. The Network page says which of the two it draws.",
        action: { label: "Build two interdependent networks", network: { generator: "interdependent", args: { n: 10000, mean_degree_a: 4, mean_degree_b: 4 }, seed: 1 }, page: "network" },
      },
      {
        title: "Keep 70 %",
        text: "Failures bounce between the two networks stage by stage until nothing more is cut off. With 70 % of nodes kept, a large mutually connected cluster survives.",
        action: { label: "Run with 70 % kept", preset: { model: "PM-080", params: { p: 0.7 }, kind: "single", seed: 1 }, run: true },
      },
      {
        title: "Keep 58 %",
        text: "The single network above was still largely connected with half its nodes. This pair is not: below about 61 % kept (the threshold on the \"What to expect\" card) the cascade of failures does not stop until almost nothing is left. The collapse is abrupt, not gradual.",
        action: { label: "Run with 58 % kept", preset: { model: "PM-080", params: { p: 0.58 }, kind: "single", seed: 1 }, run: true },
      },
    ],
  },
  {
    id: "adoption",
    title: "A product catching on",
    summary: "A model with no network at all: the classic curve of first purchases of a new product.",
    minutes: 3,
    steps: [
      {
        title: "No network needed",
        text: "The Bass model follows one number, the share of eventual buyers who have bought. Some buy on their own (p), others imitate earlier buyers (q). The default values are the ones Bass fitted to black-and-white television sets; time is in years.",
        action: { label: "Set up the model", preset: { model: "PM-024", maxTime: 20, kind: "single" }, page: "experiment" },
      },
      {
        title: "Twenty years of sales",
        text: "Run it. Adoption follows an S-shaped curve and sales rise to a peak and fall away. There is no randomness, so one run is the whole answer. The result tiles give the size and the time of the sales peak.",
        action: { label: "Run", preset: { model: "PM-024", maxTime: 20, kind: "single" }, run: true },
      },
      {
        title: "Without imitation",
        text: "Set q to 0: nobody imitates. Sales are highest on the first day and only decline. The peak in the previous run was produced by imitation.",
        action: { label: "Run with q = 0", preset: { model: "PM-024", params: { q: 0 }, maxTime: 20, kind: "single" }, run: true },
      },
    ],
  },
];
