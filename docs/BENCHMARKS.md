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

