# Benchmarks

Measured, not estimated. Reproduce with `uv run unde bench`.

## Reference workload: SIR, 10^5 nodes, 100 realisations

- Date: 2026-12-11. Machine: cloud container, 4 cores, Intel Xeon 2.10 GHz,
  Linux. Python 3.13, NumPy 2.5.5, Numba 0.68.1.
- Graph: Erdős–Rényi G(n, m), 100,000 nodes, 500,000 edges (mean degree 10),
  built in 0.35 s.
- Model: SIR (PM-003), exact continuous time, beta = 0.3, gamma = 1, one
  random seed node per realisation, run to absorption. Mean attack rate 0.596
  (about 69 % of runs become large outbreaks of about 86 % of nodes).
- Three repeats with different seeds, after JIT compilation.

| Threads | Minimum | Median | Events per second |
|---|---|---|---|
| 4 | 2.08 s | 2.30 s | 5.7 million |
| 1 | 7.25 s | 8.48 s | 1.6 million |

First call in a fresh process with a warm Numba cache: 0.3 s extra. With a
cold cache (first run after installation) JIT compilation takes about 13 s
once.

## Notes

- The target was "in seconds"; it is met (about 2 s on 4 cores, about 8 s on
  one).
- A throwaway SIR-only kernel written before the engine ran the same workload
  in 0.72 s on 4 threads. The generic E1 kernel is about 3 times slower
  because it supports arbitrary compartmental rules through an event heap.
  A specialised fast path for models without recurrence (SI, SIR, SEIR) could
  recover most of that; not done.
- Each realisation costs O(nodes) to set up (about 0.35 ms of wall time per realisation on 4 threads at 50,000 nodes),
  so ensembles of very small cascades on very large graphs are dominated by
  set-up. Reusing per-thread buffers would remove this; not done.
- Other measured timings from the test suite: 20,000 subcritical SIR runs on
  50,000 nodes in about 7 s; 2,000 Independent Cascade runs on 50,000 nodes
  above threshold in under 2 s.

## Web interface (Phase 2)

Measured 2026-12-11 with headless Chromium in the same 4-core container (no
GPU), against `unde serve` on the same machine.

| Step | Time |
|---|---|
| Build a 10,000-node, 40,000-link random network, with statistics | 0.2 s |
| Layout and first drawing of that network | 0.4 s from pressing Build |
| Live SIR run on it (beta 0.3, gamma 1; 14,721 events in about 75 frames) at Normal speed | 5 s, of which about 4.5 s is the deliberate pause between frames |
| Ensemble of 200 SIR runs on it, streamed with progress | 0.35 s of compute |

The earlier WebGL (Sigma) view took 36 s for the second row in this
environment; see DECISIONS D-026.

## Extreme-event toolkit (Phase 3)

Measured 2026-12-11, same 4-core container.

| What | Time | Note |
|---|---|---|
| SIR benchmark after adding the level check to the E1 kernel (10^5 nodes, 100 realisations) | 1.88 s min, 2.12 s median on 4 threads; 6.46 s min on 1 thread | no slowdown against Phase 1 (2.08 s min) |
| Power-law fit with 100 bootstrap refits and the goodness-of-fit test, 20,000 outbreak sizes | 14 s | the fit alone is well under 1 s |
| Return level with a 200-sample bootstrap interval | under 0.5 s | |
| Multilevel splitting, SIS on a 30-node complete graph, target probability 1e-5 | 2 s | 12 repeats of 500 trajectories per stage; within 4 standard errors of the exact value |
| Multilevel splitting, SIR below threshold on 10^4 nodes, probability 1.2e-9 (9 % standard error) | 37 s | 120,000 trajectory segments; brute force would need about 10^11 runs |
| The same, probability 1.5e-15 (9 % standard error) | 74 s | 200,000 segments |
| Basin stability, 500 Watts cascades on 10^4 nodes | 1.4 s | |
| Browser: tail analysis of a 5,000-run ensemble appears | under 1 s | plus about 3 s for the optional fit test |

Splitting on a large graph costs about 0.3 ms per trajectory segment, most of
it the O(nodes) restart of a cloned state; restarting only the active part
would remove that. Not done.

## Phase 4 engines

Measured 2026-12-11, same 4-core container, after a warm-up call (so JIT
compilation is excluded); minimum of three repeats unless noted.

| What | Time | Note |
|---|---|---|
| SIR reference benchmark (regression check) | 2.00 s min, 2.14 s median on 4 threads; 6.83 s min on 1 thread | unchanged against Phase 3 (1.88 s / 6.46 s) within run-to-run variation |
| Site percolation, 10^5 nodes (mean degree 4), 100 realisations | 0.44 s | |
| Bond percolation, same | 0.54 s | |
| k-core (k = 3, 10 % initial damage), same | 0.87 s | |
| Interdependent failure, two layers of 10^5 nodes, p = 0.7, 100 realisations | 3.1 s | several rounds of component finding per realisation |
| Motter–Lai, scale-free network of 4,980 nodes, highest-load node removed, α = 0.2 | 0.56 s | one cascade, 3 rounds; every round is an all-pairs shortest-path computation |
| Motter–Lai, random network of 2,000 nodes, 100 random single-node failures | 10.3 s (one run) | about 0.1 s per realisation; the load computation is parallel inside one realisation, so realisations run one after another |
| Galton–Watson, 100,000 lines (mean offspring 0.75) | 2.5 s | about 25 µs per line, dominated by per-realisation Python overhead |
| HawkesN, population 100, 10,000 realisations | 1.5 s | |
| HawkesN, population 100,000, one realisation | 0.16 s | exact event-by-event sampling |
| Bass, one run to time 20 | 0.035 s | |

The cost of a load cascade grows as nodes × links per round, so Motter–Lai is
practical up to roughly 10^4 nodes here; 10^5 nodes would take minutes per
round. Not optimised further in this phase.


## Phase 5 engines and problems

Measured 2026-12-12, same 4-core container, after a warm-up call (so JIT
compilation is excluded); minimum of three repeats unless noted. Single runs
unless the row says otherwise.

| What | Time | Note |
|---|---|---|
| SIR reference benchmark (regression check) | 1.77 s min, 2.16 s median on 4 threads; 6.47 s min on 1 thread | unchanged against Phase 4 (2.00 s / 6.83 s) within run-to-run variation |
| Vicsek (PM-064), 1,000 particles at density 4, 1,000 steps | 1.06 s | |
| Hegselmann–Krause (PM-049), 100,000 agents, ε = 0.2, to the end | 1.3 s | |
| Kuramoto (PM-058), random network of 1,000 nodes, to time 50 | 0.52 s | |
| Hawkes (PM-094), one stream, source defaults, to time 50,000 (about 67,000 events) | 0.31 s | |
| Supermarket (PM-283), 100 servers, arrival rate 0.9, 2 choices, 100,000 time units (9 million customers) | 0.69 s | |
| Priority list (PM-214), 100 tasks, 10^6 steps | 0.10 s | |
| DC power flow (PM-149), scale-free network of 200,000 nodes and 600,000 lines | 0.52 s | min of two; one sparse solve |
| Random fuse (PM-188), 41 × 41 lattice, p = 0.8 | 0.13 s | one breakdown run |
| Auction (PM-296), 300 persons × 300 objects, ε = 1/301 | 0.33 s | |
| Eisenberg–Noe (PM-088), 20,000 nodes, 200,000 debts | 0.063 s | min of two |
| Rogers–Veraart (PM-134), same network | 0.13 s | min of two |
| DebtRank (PM-089), same network, one starting node | 0.015 s | min of two |
| Majority rule (PM-107), 10^6 nodes, from 70 % support | 0.42 s | min of two |
| Echo chambers (PM-112), 1,000 nodes, to time 10 (1,000 steps) | 1.02 s | min of two |
| Sandpile (PM-086), 50 × 50, 200 prepared arrays, 50,000 probes | 2.76 s | min of two; an ensemble |
| Influence maximization, 10,000 nodes, 30 seeds, independent cascade p = 0.01, 1,000 + 1,000 realisations | 0.45 s | one run |
| Acquaintance immunization and component sizes, 10^6 nodes | 0.13 s | min of two |

Not measured on a quiet machine in this phase: the three clearing models at
10^5 nodes and 10^6 debts, influence maximization under the linear threshold
model, and rumor centrality on a 10^6-node tree. Figures taken while other work
was running on the same machine were 0.2 to 1.2 s for clearing with
single-threaded linear algebra (but 1.4 to 35 s with the default threading,
which is slower here), 33 s for linear-threshold influence maximization at
10,000 nodes and 30 seeds, and 0.3 s for rumor centrality. Treat those as rough.


## Models added after Phase 5 (batches 6 and 7)

Measured 2026-12-12, same 4-core container with nothing else running, after
a warm-up call (so JIT compilation is excluded); minimum of three repeats
(two for the slower rows, one for PM-125). Single runs unless the row says
otherwise. Run lengths are the settings given, not a statement about where
each run ended.

| What | Time |
|---|---|
| PM-117 swing equation, 100 × 100 lattice (10,000 machines), to time 50 | 1.56 s |
| PM-053 replicator, the source's game, to time 100 | 0.074 s |
| PM-243 core percolation, 100,000 nodes, mean degree 6 | 0.012 s |
| PM-075 directed percolation, lattice 1,000 wide and 1,000 steps long, p = 0.6447, one seed | 0.026 s |
| PM-077 invasion percolation, 100 × 200 lattice, to breakthrough | 0.016 s |
| PM-048 Deffuant–Weisbuch, 100,000 agents, ε = 0.2, 100 steps | 0.34 s |
| PM-111 naming game, 10,000 agents | 0.079 s |
| PM-106 Sznajd, chain of 1,000, half and half at the start | 0.14 s |
| PM-105 q-voter, 100 × 100 lattice, q = 4, ε = 0.2, 200 time units | 0.071 s |
| PM-109 noisy voter, 100,000 nodes, noise 0.01, 100 time units | 0.96 s |
| PM-174 zealot voter, 100 × 100 lattice, rate 2, 200 time units | 0.087 s |
| PM-012 competitive SIR, 100,000 nodes | 0.027 s |
| PM-013 cooperative epidemic, 10,000 nodes, β = 0.3, C = 4 | 0.032 s |
| PM-122 Kinouchi–Copelli, 100,000 nodes, σ = 1.2, r = 0.01, 1,000 steps | 1.39 s |
| PM-079 fiber bundle, local sharing, 100,000 nodes, stress 0.15 | 0.10 s |
| PM-125 Crucitti–Latora–Marchiori, scale-free network of 2,000 nodes, α = 1.05, load-based removal | 4.1 s |
| PM-090 Gai–Kapadia, 10,000 banks, average degree 3 | 0.006 s |
| PM-090 Gai–Kapadia, 1,000 banks, ensemble of 1,000 | 0.016 s |
| PM-169 communicability, scale-free network of 5,000 nodes | 0.13 s |
| PM-166 maximal entropy walk, scale-free network of 5,000 nodes, 100,000 steps | 0.036 s |
| PM-030 Lévy walk, scale-free network of 2,000 nodes, α = 1, 10,000 steps | 0.54 s |
| PM-181 random-field Ising, 60³ lattice, R = 2.3, upward sweep | 0.23 s |
| PM-120 Hopfield, 100 units, 10 memories, ensemble of 100 | 0.042 s |
| PM-040 TASEP, 61 sites, open ends, to time 10,000 | 0.017 s |
| PM-039 zero-range process, ring of 1,000, defaults, to time 2,000 | 0.25 s |
| PM-282 loss network, scale-free network of 200 nodes (19,900 routes), to time 1,000 | 0.050 s |
| PM-116 minority game, 1,001 players, M = 8, 1,000 rounds | 0.052 s |
| PM-173 CODA, 50 × 50 lattice, 800 steps (2,000,000 updates) | 0.044 s |
| PM-176 kinetic exchange, 4,096 agents, p = 0.1, 400 steps | 0.042 s |
| PM-072 Wilson–Cowan, to 400 msec | 0.15 s |
| PM-187 Morris–Lecar, to 600 msec | 0.19 s |
| PM-069 Hodgkin–Huxley, to 25 msec | 0.26 s |

The efficiency cascade (PM-125) recomputes all shortest paths every step, so
it is practical up to a few thousand nodes. The Lévy walk (PM-030) stores a
weight for every pair of nodes and refuses networks above 5,000 nodes.

## Models added in batch 8

Measured 2026-12-12, same 4-core container with nothing else running, after
a warm-up call (so JIT compilation is excluded); minimum of three repeats
(two for the rows above one second and a few others). Single runs. Run
lengths are the settings given, not a statement about where each run ended.

| What | Time |
|---|---|
| PM-026 Gompertz, defaults, 45 years | 0.036 s |
| PM-256 Bouchaud–Mézard, random network of 10,000 nodes, defaults, to time 100 | 0.53 s |
| PM-193 Cont–Bouchaud, 10,000 agents, 1,000 periods | 0.37 s |
| PM-277 limited path percolation, 100,000 nodes, mean degree 6, defaults | 1.61 s |
| PM-162 food-web co-extinction, 1,000 species, most-connected first | 0.010 s |
| PM-091 Elliott–Golub–Jackson, 5,000 organisations, expected degree 3 | 1.08 s |
| PM-135 fire-sale clearing, 200 banks | 0.016 s |
| PM-137 vulnerable banks, 90 banks × 42 assets, one round | 0.006 s |
| PM-212 Polya urn contagion, scale-free network of 10,000 nodes, 1,000 steps | 0.55 s |
| PM-257 kinetic wealth exchange, 100,000 agents, 800 steps (8 × 10^7 trades) | 1.44 s |
| PM-154 Nagel–Schreckenberg, road of 10,000 cells, 2,000 steps | 0.072 s |
| PM-246 Biham–Middleton–Levine, 256 × 256, density 0.25, 20,000 steps | 2.26 s |
| PM-199 intelligent driver model, ring of 100 vehicles, 600 s of traffic | 0.49 s |
| PM-052 information cascade, 100,000 individuals | 0.009 s |
| PM-104 meme competition, 10,000 agents, mean degree 30, 100 time units | 0.43 s |

## Models added in batch 9

Measured 2026-12-12, same 4-core container with nothing else running, after
a warm-up call (so JIT compilation is excluded); minimum of three repeats
(two for the slower rows, one for PM-189). Single runs. Run lengths are the
settings given, not a statement about where each run ended.

| What | Time |
|---|---|
| PM-014 awareness–epidemic, two layers of 10,000 nodes, β = 0.5, 1,000 steps | 0.71 s |
| PM-191 spontaneous recovery, 10,000 nodes, mean degree 10, 6,000 steps | 2.0 s |
| PM-204 extreme events of walkers, scale-free network of 5,000 nodes, 1,000 steps | 0.53 s |
| PM-033 fractional diffusion, scale-free network of 1,000 nodes, γ = 0.5, to time 5 | 5.5 s |
| PM-168 self-avoiding walk, 100,000 nodes, one walk | 0.22 s |
| PM-313 attraction–repulsion, 100 agents, 10,000 steps (10^6 turns) | 0.19 s |
| PM-314 weighted median, 100 × 100 lattice, to equilibrium | 0.11 s |
| PM-236 argument exchange, 100 agents, 1,000 steps | 0.093 s |
| PM-163 Ross–Macdonald, defaults, 5 years | 0.051 s |
| PM-265 vaccination game, defaults, 20,000 infectious periods | 0.067 s |
| PM-312 kinase cascade, defaults, 100,000 time units | 0.87 s |
| PM-206 tipping elements, directed random network of 100 nodes, one cascade | 0.15 s |
| PM-185 quadratic integrate-and-fire network, 10,000 neurons, to time 90 | 7.0 s |
| PM-184 swarmalators, 800 units, 1,000 steps | 3.8 s |
| PM-124 explosive percolation, 512,000 nodes, product rule | 0.29 s |
| PM-189 overload breakdown, defaults, 7,000 links | 4.6 s |
| PM-156 congestion-aware routing, scale-free network of 5,000 nodes, p = 13, h = 0.85, 2,000 steps | 0.82 s |

PM-033 costs a full eigendecomposition (order N³) and is limited to 5,000
nodes. PM-185 takes 900,000 Euler steps for this run, as its source's
scheme prescribes.

## Models added in batch 10

Measured 2026-12-12, same 4-core container with nothing else running, after
a warm-up call (so JIT compilation is excluded); minimum of three repeats
(two for PM-211, PM-316 and PM-291). Single runs. Run lengths are the
settings given, not a statement about where each run ended.

| What | Time |
|---|---|
| PM-010 non-Markovian contagion, 22 × 22 lattice, β = 0.6, α = 0.5, to time 1,500 | 0.46 s |
| PM-101 traffic-driven epidemic, scale-free network of 1,000 nodes, defaults, 1,000 steps | 0.35 s |
| PM-266 multi-strain cross-immunity, 100 strains, defaults, 5 years | 0.59 s |
| PM-241 fire-diffuse-fire, 40 sites, defaults, to time 8 | 0.34 s |
| PM-195 novelty decay, defaults, 1,000 steps | 0.008 s |
| PM-228 cascading Poisson, defaults, 52 weeks | 0.011 s |
| PM-242 Galves–Löcherbach, 1,000 neurons, 10,000 steps | 0.55 s |
| PM-270 cultural market, defaults (8 worlds, 2,500 listens) | 0.010 s |
| PM-250 exploration and preferential return, defaults, 10⁶ moves (289 steps) | 0.079 s |
| PM-255 payment system, scale-free network of 200 banks, defaults, to time 6,000 | 0.84 s |
| PM-211 adaptive threshold network, 1,024 nodes, 2,000 rewiring steps | 3.1 s |
| PM-316 attention competition, 300 topics, to time 600 | 1.2 s |
| PM-278 flux cascade, 600 metabolites and 900 reactions, one removal | 0.021 s |
| PM-291 self-organized bistability, 64 × 64, defaults, 2,000 avalanches | 0.47 s |

PM-250 records at move numbers that grow by 5% per step, so the step limit
is not the number of moves; a run ends at 10⁷ moves whatever the step limit
(an engineering limit added after a timing call with a step limit of 10⁶ ran
out of memory).

## Models added in batch 11

Measured 2026-12-12, same 4-core container with nothing else running, after
a warm-up call (so JIT compilation is excluded); minimum of three repeats
(two for PM-320, PM-209, PM-210, PM-159 and PM-311). Single runs. Run
lengths are the settings given, not a statement about where each run ended.
PM-226 was not timed here (it needs a weighted network; its package measured
0.02 s on a complete weighted network of 775 nodes).

| What | Time |
|---|---|
| PM-148 continuous-time quantum walk, scale-free network of 1,000 nodes, to time 10 | 0.16 s |
| PM-167 non-backtracking walk, 30 × 30 torus, 10,000 steps | 0.005 s |
| PM-321 rotor-router walk, 30 × 30 torus, to the Euler circuit | 0.030 s |
| PM-320 q-model, defaults (128 × 128 sites, depth 1,024) | 0.75 s |
| PM-164 renewal-equation epidemic, defaults, to 100,000 infections | 0.34 s |
| PM-144 SEISMIC, defaults, one cascade | 0.005 s |
| PM-196 citation impact, defaults, one paper | 0.005 s |
| PM-209 Tangled Nature, defaults, 2,000 generations | 1.2 s |
| PM-210 Jain–Krishna, defaults, 3,000 updates | 1.6 s |
| PM-286 trap model, defaults, to time 10,000 | 0.007 s |
| PM-136 overlapping portfolios, 10,000 banks and 10,000 assets, mean 5 holdings | 0.018 s |
| PM-192 log-periodic power law, defaults, 2.2 years | 0.037 s |
| PM-159 metapopulation, scale-free network of 10,000 nodes, defaults, 1,000 steps | 1.0 s |
| PM-311 lateral inhibition, ring of 2,500 cells, to time 60 | 0.33 s |
| PM-315 edit conflicts, 3,000 agents, defaults, 1,000 steps | 0.11 s |

## Models added in batch 12

Same machine (4 cores, shared), machine otherwise idle, best of three runs
(two for PM-221, PM-323, PM-245 and PM-249). Single runs. Run lengths are
the settings given, not a statement about where each run ended.

| What | Time |
|---|---|
| PM-102 signed cascade, scale-free network of 10,000 nodes, 10 seeds, defaults | 0.006 s |
| PM-305 local public goods, scale-free network of 10,000 nodes, defaults | 0.007 s |
| PM-273 tag-based cooperation, defaults (100 agents), 1,000 generations | 0.076 s |
| PM-114 logit response, scale-free network of 1,000 nodes, to time 20 | 0.006 s |
| PM-272 learning from neighbours, scale-free network of 1,000 nodes, 5 seeds | 0.019 s |
| PM-303 regret matching, scale-free network of 1,000 nodes, 1,000 steps | 0.043 s |
| PM-221 Epileptor, defaults, to time 1,000 | 0.20 s |
| PM-323 integrodifference invasion, defaults | 2.1 s |
| PM-143 reinforced Poisson process, defaults, one paper | 0.005 s |
| PM-145 Hawkes intensity process, defaults | 0.041 s |
| PM-254 Allen–Gale contagion, ring of 1,000 banks, defaults | 0.33 s |
| PM-252 leverage cycle, defaults | 0.016 s |
| PM-245 KPZ interface growth, defaults (256 sites), to time 100 | 0.23 s |
| PM-249 adaptive flow network, 30 × 30 torus, one source and one sink, to time 50 | 1.6 s |

## Models added in batch 13

Same machine (4 cores, shared), machine otherwise idle, best of three runs
(two for PM-234). Single runs. Run lengths are the settings given, not a
statement about where each run ended.

| What | Time |
|---|---|
| PM-301 attraction learning, scale-free network of 1,000 nodes, defaults (200 periods) | 0.015 s |
| PM-304 complements game, scale-free network of 1,000 nodes, decay 0.02 | 0.12 s |
| PM-234 social learning, scale-free network of 1,000 nodes, defaults (3,000 periods) | 0.54 s |
| PM-262 knowledge barter, small world of 500 nodes, defaults (50,000 meetings) | 0.017 s |
| PM-253 Diamond–Dybvig, defaults (1,000 depositors) | 0.005 s |
| PM-150 AC power flow, 50 × 50 periodic grid, all voltages held, lossless | 0.022 s |
| PM-081 OPA cascade, the source's 382-node tree, level 1.5, outage probability 0.1 | 0.11 s |
| PM-322 reinforced walk, scale-free network of 10,000 nodes, 100,000 steps | 0.37 s |
| PM-041 wave equation, scale-free network of 1,000 nodes, to time 20 | 0.18 s |
| PM-043 Eikonal, 100 × 100 periodic lattice, defaults | 0.048 s |

## Models added in batch 14

Same machine (4 cores, shared), machine otherwise idle, best of three runs
(two for PM-275). Single runs. Run lengths are the settings given, not a
statement about where each run ended.

| What | Time |
|---|---|
| PM-235 gossip averaging, scale-free network of 1,000 nodes, to agreement | 0.11 s |
| PM-290 distributed subgradient, scale-free network of 1,000 nodes, 1,000 rounds | 0.028 s |
| PM-268 expressed-private opinion, scale-free network of 1,000 nodes, defaults | 0.007 s |
| PM-140 production network, scale-free network of 1,000 nodes, defaults | 0.041 s |
| PM-223 order book, defaults, to time 2,000 | 0.016 s |
| PM-275 Lorenz-96, defaults (40 sites, with twin), to time 30 | 0.62 s |
| PM-292 Stommel, defaults, to time 30 | 0.029 s |
| PM-129 influence graph, scale-free network of 10,000 nodes, one initial outage, defaults | 0.006 s |
| PM-016 continuous-time cascade, scale-free network of 10,000 nodes, one seed, defaults | 0.14 s |
| PM-264 household epidemic, ring of 4,000 (great-circle model), 20 initial cases | 0.009 s |
| PM-096 spatiotemporal Hawkes, defaults, to time 5 | 0.007 s |
| PM-103 topic-aware cascade, scale-free network of 10,000 nodes, 5 seeds, defaults | 0.011 s |

## Models added in batch 15

Same machine (4 cores, shared), machine otherwise idle, best of three runs.
Single runs. Run
lengths are the settings given, not a statement about where each run ended.

| What | Time |
|---|---|
| PM-017 general threshold, scale-free network of 10,000 nodes, 5 seeds, defaults | 0.005 s |
| PM-018 triggering model, scale-free network of 10,000 nodes, 5 seeds, defaults | 0.005 s |
| PM-057 selection on a graph, scale-free network of 1,000 nodes, one mutant, defaults | 0.005 s |
| PM-274 image scoring, defaults, 30,000 generations | 0.38 s |
| PM-054 replicator-mutator, defaults, to time 200 | 0.088 s |
| PM-294 push-sum, scale-free network of 10,000 nodes, defaults, to agreement | 0.077 s |
| PM-295 block propagation, scale-free network of 1,000 nodes, defaults, to time 600,000 | 4.0 s |
| PM-299 path-vector routing, the BAD GADGET example, 100,000 messages | 0.47 s |
| PM-118 Cucker-Smale flocking, 100 birds, 1,000 steps | 0.64 s |
| PM-261 burglary hotspots, 128 x 128 periodic lattice, defaults, 100 days | 1.4 s |
| PM-271 connections model, random network of 100 players, defaults | 0.10 s |
| PM-317 job contacts, scale-free network of 1,000 nodes, 100,000 periods | 1.5 s |
| PM-200 rate control, the source's example on a ring of 8, to time 600,000 | 0.17 s |
| PM-121 Izhikevich network, defaults (1,000 neurons), 1,000 ms | 0.074 s |
| PM-165 SEIZ, defaults, to time 40 | 0.040 s |

## Models added in batch 16

Same machine (4 cores, shared), machine otherwise idle, best of three runs.
Single runs. Run lengths are the settings given, not a statement about
where each run ended.

| What | Time |
|---|---|
| PM-300 distributed Bellman-Ford, scale-free network of 10,000 nodes, defaults | 0.011 s |
| PM-050 Axelrod, 10 x 10 grid, defaults, to stability | 0.012 s |
| PM-021 absolute threshold, 100 x 100 lattice, defaults | 0.005 s |
| PM-113 Schelling, defaults (13 x 16 board) | 0.005 s |
| PM-115 public goods, scale-free network of 1,000 nodes, defaults (the run ended early: no one could gain by copying) | 0.015 s |
| PM-201 mutualistic network, ring of 40 species, to time 200 | 0.20 s |
| PM-267 SIWR, defaults, to time 56 | 0.052 s |
| PM-175 language competition, defaults, to time 60 | 0.032 s |
| PM-068 repressilator, defaults, to time 350 | 0.41 s |
| PM-240 synfire chain, defaults (10 x 100 neurons), 90 ms | 0.19 s |
| PM-158 greedy navigation, 300 x 300 torus, defaults | 0.20 s |
| PM-279 bus bunching, defaults | 0.010 s |
| PM-147 insulated heat diffusion, scale-free network of 10,000 nodes, one source, defaults | 0.42 s |

A PM-115 run that does not end early was measured by its package at 10.4 s
for 1,000 nodes and 102,000 generations (one measurement, machine shared).

## Models added in batch 17

Same machine (4 cores, shared), machine otherwise idle, best of three runs
(two for PM-219, one for PM-071). Single runs. Run lengths are the settings
given, not a statement about where each run ended.

| What | Time |
|---|---|
| PM-011 competitive SIS, random network of 400 nodes, both strengths above threshold, to time 80 | 0.043 s |
| PM-087 Olami-Feder-Christensen, 35 x 35, defaults (10,000 earthquakes) | 0.063 s |
| PM-056 coordination game, scale-free network of 10,000 nodes, defaults | 0.006 s |
| PM-138 liquidity hoarding, scale-free network of 10,000 nodes, defaults | 0.008 s |
| PM-237 self-organizing hierarchy, defaults (500 individuals, 100,000 steps) | 1.5 s |
| PM-066 Ant System, defaults (4 x 4 towns) | 0.089 s |
| PM-157 backpressure, 60 nodes, defaults, 2,000 slots | 1.9 s |
| PM-281 ALOHA, defaults, 34,000 s | 0.009 s |
| PM-289 belief propagation, tree of 1,000 nodes, one evidence node | 0.12 s |
| PM-062 pulse-coupled oscillators, defaults, 20 cycles | 0.007 s |
| PM-219 balanced network, defaults (10,000 units), 120 time units | 0.57 s |
| PM-071 integrate-and-fire network, defaults (12,500 neurons), 200 ms | 3.7 s |

## Models added in batch 18

Same machine (4 cores, shared), machine otherwise idle, best of three runs.
Single runs. Run lengths are the settings given, not a statement about
where each run ended.

| What | Time |
|---|---|
| PM-108 majority-vote with noise, 80 x 80 periodic lattice, q = 0.075, 1,000 steps | 0.12 s |
| PM-180 elementary automaton, rule 110, ring of 100,000 sites, 1,000 steps | 0.33 s |
| PM-161 random community, directed random network of 200 nodes, defaults, to time 40 | 0.061 s |
| PM-280 Aw-Rascle, defaults (400 cells, 200 steps) | 0.044 s |
| PM-171 Frenkel-Kontorova, defaults (400 atoms), 200 time units | 0.47 s |
| PM-061 Stuart-Landau oscillators, defaults (800), 100 time units | 0.15 s |

## Models added in batch 19

Same machine (4 cores, shared), machine otherwise idle, best of three runs.
Single runs, each ended at the time limit given.

| What | Time |
|---|---|
| PM-032 Turing reaction-diffusion, ring of 20 cells, defaults, 400 time units | 0.53 s |
| PM-032 Turing reaction-diffusion, 30 x 30 periodic lattice, defaults, 400 time units | 11.1 s |

## Models added in batch 20

Same machine (4 cores, shared), machine otherwise idle, best of three runs.
Single runs. Run lengths are the settings given, not a statement about
where each run ended.

| What | Time |
|---|---|
| PM-034 advection, directed random network of 2,000 nodes, to time 10 | 0.026 s |
| PM-100 two-factor worm, defaults, to time 80 | 0.097 s |
| PM-259 Yule-Simon, defaults (100,000 steps) | 0.18 s |
| PM-160 Levins patch occupancy, defaults, to time 300 | 0.055 s |
| PM-309 macroparasite, defaults, to time 15 | 0.057 s |
| PM-141 bullwhip, defaults (1,000 periods) | 0.0076 s |
| PM-207 adaptive walk, defaults (N = 10) | 0.0065 s |
| PM-098 ETAS, defaults, 35,064 days | 0.019 s |
| PM-293 log-Gaussian Cox, defaults (65 x 65 grid) | 0.0085 s |

