# Expansion toolkit

Status: **built and tested** on 2027-01-01 for work packages A1–A5, B1–B5, C1–C6 and the
two-hub freight experiment of the expansion roadmap. D1–D3 are research records only.

This page is the quick start, the package-to-test matrix and the progress ledger. The
roadmap and the implementation brief it follows were supplied as review documents; the
Wolfram Example Repository entries they cite are *references*. No notebook was downloaded or
run, nothing depends on Wolfram at runtime, and no example is claimed as an exact match:
every benchmark here is independently specified and synthetic.

## What it is and what it is not

* `unde.toolkit` (UNDE side) and `usde.evaluation` (USDE side) are **capabilities and
  benchmarks, not registered models**. Nothing here adds a `PM-` ID, changes a registry row
  or touches a blocked entry. The registry counts are unchanged: the `STATUS.md` generated on
  2026-12-29 lists 579 rows, 368 implemented and verified, 208 blocked and 3 not started.
* Discovered equations stay candidates. The A5 benchmark checks that D11 returns
  `evidence_status == "candidate"` for the recovered law.
* Every toolkit result is a `ToolResult` (`unde/toolkit/result.py`): input digest, method,
  parameters, units, seed, solver controls, errors, warnings, runtime, termination reason and
  the library provenance of `unde.run.results.provenance`, written as plain JSON.
* Randomness follows the repository convention, PCG64 on `SeedSequence([seed, stream])`;
  ensembles use spawned child streams so realisation *i* is reproducible alone.

## Quick start

```bash
uv sync --extra usde
uv run unde lab list                                  # the packages and where they live
uv run unde lab compare --capacity2 90                # freight policies on identical inputs
uv run unde lab freight --policy transfers-6h --staffing -o run.json
uv run unde lab rerun run.json                        # replays and checks bit-identity
uv run python scripts/expansion_example.py out.json   # the end-to-end example
uv run pytest tests/toolkit tests/usde/test_usde_evaluation.py
uv run pytest tests/usde/test_usde_evaluation.py -m slow   # A1 with D16, about 2.5 min
```

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` for the D16 (A1) run, as for the structure
benchmark.

## Package-to-test matrix

| Package | Module | Acceptance check and where it is tested |
|---|---|---|
| A1 Graph generators | `usde.evaluation.generators` | Giant-component fraction, clustering and D16 outcome on held-out seeds 101–102; D16 recommends ER for ER truth and `random_geometric` for the random geometric graph; with the spatial family left out it rejects every candidate for that graph (rejection rate 1.0). `test_usde_evaluation.py::test_d16_recognises_random_and_spatial_graphs_on_held_out_seeds`, `test_without_the_spatial_family_d16_rejects_spatial_graphs` (marker `slow`), `test_graph_measures_separate_random_from_spatial` |
| A2 Topology fixtures | `unde.toolkit.topology` | JSON round trip of an undirected graph with an isolate keeps labels, order, components and digest; weak and strong components of a directed fixture; self-loops, missing endpoints, duplicate edges and non-finite adjacency are refused. `tests/toolkit/test_tk_topology.py` |
| A3 Lattice walks | `unde.toolkit.walks` | E\|X_t\|² = t for t ≤ 40 with the boundary farther than the horizon (max \|z\| < 4.5 over 6,000 walkers); absorbed walkers excluded after contact; track fit recovers slope 1 and noise σ = 0.7 separately. `test_tk_walks_coverage.py` |
| A4 Spatial coverage | `unde.toolkit.coverage` (reuses `unde.analytic_coverage` of PM-464) | One site on the unit square converges to (0.5, 0.5) with cost 1/6; Lloyd cost never increases and matches the continuous PM-464 flow; coverage fraction reported separately from cost. `test_tk_walks_coverage.py` |
| A5 Recovery | `usde.evaluation.recovery` | Log-log slope 1.5 exact without noise and within 4 SE with 2 % noise; on unseen radii 2.5–6 the power law's RMSE is < 0.2 of the linear baseline's; D11 (templates, sparse) returns `1.00467*r**1.5` as a candidate. `test_usde_evaluation.py` |
| B1 Markov chains | `unde.toolkit.markov` | Invalid rows refused; fair ruin i/N and duration i(N − i) for three (N, i); N = 10, i = 4, p = 0.4 closed form; unreachable targets give 0 and ∞; period 2 chain; simulated taxi frequencies match the stationary law. `test_tk_markov_reliability.py` |
| B2 Reliability | `unde.toolkit.reliability` | Series 0.72, parallel 0.98, shared 0.95 inverter 0.931 (the naive two-copy answer differs by > 0.02); lifetime MC samples the gate once per run and matches the exact survival; circular 3-of-6:F wrap-around failure and its six minimal cuts. `test_tk_markov_reliability.py` |
| B3 Arrivals | `unde.toolkit.arrivals` | Rate additivity of three streams within 4 analytic SE, variance = mean; finite queue ledger arrivals = served + lost + waiting + in service with loss and censoring; M/M/c/c loss against Erlang B. `test_tk_arrivals_stockflow.py` |
| B4 Uncertainty | `usde.evaluation.uncertainty` | Percentile bootstrap covers 95 % ± 4 SE on 300 independent trials; block bootstrap covers an AR(1) mean (> 0.85) where the naive bootstrap fails (< 0.7); Clopper–Pearson and the exact birthday probability. `test_usde_evaluation.py` |
| B5 Temporal evaluation | `usde.evaluation.temporal` | Default single split equals D27's rule (ceil(0.75 n)); expanding windows are contiguous and end on D27's split; grouped timestamps split together; unordered data refused; changing future values leaves earlier windows' predictions unchanged; AR beats persistence per window; missing targets counted. `test_usde_evaluation.py` |
| C1 Stock and flow | `unde.toolkit.stockflow` | A closed transfer chain conserves total stock to 1e-9 and matches 100 e^(−0.3t); incompatible units refused; negative stock raises (no clipping); halving the step changes RK4 by < 1e-3 and Euler by more; oscillator returns after one period. `test_tk_arrivals_stockflow.py` |
| C2 Feedback and events | `unde.toolkit.events` | Thermostat switching times equal the closed form to 1e-7 and repeat with the analytic period (hysteresis, no chattering); bouncing-ball contact times analytic, Zeno run stops at the event limit; stable PI controller has a bounded step response. `test_tk_arrivals_stockflow.py` |
| C3 Graph transport | `unde.toolkit.transport` | Pure diffusion on a closed undirected graph conserves mass to 1e-10, keeps a constant state and matches exp(−DLt); a reaction term is budgeted separately from transport. `test_tk_arrivals_stockflow.py` |
| C4 Observation | `usde.evaluation.observation` | Frequency 1.7 recovered within one periodogram bin under noise and 5 % missing samples (counted); causal low-pass halves held-out error and ignores later samples; its phase lag is measured as a bias. `test_usde_evaluation.py` |
| C5 Spatial events | `usde.evaluation.spatial_events` | With one region and one time block held out, independent events never prefer the clustered model, clustered events do (margin 2 nats, fixed in advance). `test_usde_evaluation.py` |
| C6 Network decisions | `unde.toolkit.decisions` | A 4-stop route against exhaustive enumeration; the heuristic never beats the oracle; time-window and capacity violations are rejected by name with no objective value. `test_tk_arrivals_stockflow.py` |
| Freight experiment | `unde.toolkit.freight` | Hub 2 empties at hour 3 and outstanding work at hour 48 is 1,020 loads for three step sizes; with capacity 90 every policy ends with ≥ 600 loads including transit; the supplied lab table is reproduced; fixed delay differs from exponential residence; staffing sweep states its forecast and conserves; export and bit-identical replay. `test_tk_freight.py`, `test_tk_cli.py` |
| Crosswalk | `data/expansion/wolfram_crosswalk.csv` | 397 unique W IDs and URLs, phase counts 13/30/46/3/305, every implemented row imports its module and names an existing test; review entries stay blocked. `test_tk_crosswalk.py` |

## The freight experiment

Units are hours and loads. Each hub serves locally first, transfers only the work local
service leaves over, and every step checks the ledger
`sum(queues) + transit = initial + arrivals − completions`; a violation raises. Results always
show in-transit stock and total outstanding work beside the local queues, because moving
loads into transit lowers a local queue without completing anything.

Policy comparison, capacities 100 and 90, dt = 0.125 h (`unde lab compare --capacity2 90`):

| Policy | Outstanding at 48 h | In transit | Load-hours |
|---|---:|---:|---:|
| no transfers | 1,020.000 | 0 | 26,043.750 |
| transfers, exponential residence, mean 2 h | 600.000 | 40.000 | 17,250.000 |
| transfers, exponential residence, mean 6 h | 600.000 | 119.956 | 17,250.000 |
| transfers, fixed 6 h delay | 603.524 | 120.000 | 17,397.001 |

Every row respects the 600-load bound. The 2 h and 6 h exponential policies finish with the
same total work, but the 6 h policy holds three times as much in transit. The numbers match
the supplied `Two_Hub_Lab.py` for every step size it checks. The staffing scenario
(`FreightConfig(staffing=Staffing(enabled=True, T=..., L=...))`, `staffing_sweep`) states
whether forecasts include transfers and reports peak queues, queue and transit load-hours,
staffing effort (sum of |ΔC| over steps) and completions.

A sample exported run is in [`data/expansion/sample_freight_run.json`](../data/expansion/sample_freight_run.json);
`unde lab rerun` on it reproduces it exactly.

## HTTP API and web page

`unde serve` exposes the freight experiment under `/api/lab` (synchronous, at most 200,000
steps per request):

* `GET /api/lab/freight/policies` - the four transfer policies;
* `GET /api/lab/freight/compare?capacity2=90&dt=0.125` - the policy table;
* `POST /api/lab/freight` with `{"policy": "transfers-2h", "config": {...}, "keep_series": false}` -
  one run as a `ToolResult`; invalid configurations and conservation violations answer 422;
* `POST /api/lab/freight/replay` with `{"result": <a saved ToolResult>}` - reruns and reports
  whether the values are identical.

The web app's **Freight lab** step shows the policy table for a chosen hub-2 capacity and
the outstanding work (queues plus transit) over time for every policy.

## Limitations

* The freight model is a deterministic fluid model integrated by explicit Euler with the
  lab's step rule; it is not a stochastic queue (B3 covers that).
* C3 is a graph discretisation. A graph Laplacian stands in for a spatial PDE only after a
  discretisation argument, which is not made here; no mesh solver was added.
* C2's plants are generic toys and make no claim about any aircraft, drone or vehicle.
* A1 uses D16's quick settings (12 members, 2 bootstrap refits, 40 ABC references) and two
  held-out seeds per family. It shows what D16 picks on those seeds, not how often; the
  existing D16 baseline (28 of 30 noise-free cases) is for its own suite only, and its
  six truth generators do not include the random geometric family.
* B5's standalone evaluator and the D27 arena's `windows` option use the same window rule.
  In the arena the ranking is still made on the single split (the last window); earlier
  windows are reported per window and never combined into a score.
* Intervals in B4 are checked for coverage only on the synthetic generators in the tests.

## Source questions (D1–D3: research records only)

Nothing was implemented for these, and the registry rows stay blocked.

* **D1, W153 and PM-092 (Leontief).** The registry cites the 1936 publication, which has not
  been read. Before any code: confirm the orientation of the coefficient matrix (whether
  a_ij is the input from sector i per unit output of sector j) and the assumptions, then verify x = Ax + d and a hand-solved two-sector
  instance.
* **D2, W035 and PM-131 (forest fire).** Compare ignition, growth, update order and the
  separation of timescales against the Drossel–Schwabl source. A generic probabilistic
  automaton must not stand in for the cited rule.
* **D3, W283 and PM-042 (telegraph equation).** The example is title-only. Check domain,
  coefficients, boundary data and initial velocity against the blocked model's source before
  claiming equivalence; then compare one analytic mode with time and space refinement.
* **W278 and PM-411.** A single thermostat (C2) does not verify the collective
  synchronisation mechanism of blocked PM-411.
* **Every W correspondence is `unresolved`** in the crosswalk: the Wolfram pages were not
  reviewed, and 47 entries (9 of them among the 89 leads) are title-only.

## Progress ledger

| Item | State |
|---|---|
| A1–A5, B1–B5, C1–C6, freight experiment | implemented and tested |
| Crosswalk CSV and its build script (`scripts/build_wolfram_crosswalk.py`) | implemented and tested |
| `unde lab` CLI (list, freight, compare, rerun) | implemented and tested |
| Stale 221-model counts in `ARCHITECTURE.md` and `USDE_STATUS.md` | updated from the generated report |
| D1–D3 | blocked pending source review |
| `/api/lab` endpoints (freight run, policy comparison, replay) | implemented and tested (`tests/toolkit/test_tk_api.py`) |
| Freight lab page in the web app (step 8) | implemented; browser check `web/e2e/flow-lab.cjs` passed in Chromium |
| API or web views for the other packages | deferred: they are library benchmarks with no interactive use yet |
| D27 arena option `windows` (expanding windows; default 1 = the single split) | implemented and tested (`test_usde_arena.py`) |
| A spatial generator family in D16 (`random_geometric`, alias `rgg`) | implemented and tested on its own branch (`test_usde_rgg_family.py`); it is a D16 candidate, so it can change D16's benchmark results. Quick structure bench before and after: all seven recommendations and ABC choices unchanged; the full 2.5 h bench was not rerun |
| Cancellation hooks for long toolkit runs | deferred: inputs are bounded instead (`max_steps`, `MAX_EXACT`, `MAX_EXHAUSTIVE`) |
| Review of the Wolfram source pages | not done; all correspondences unresolved |
