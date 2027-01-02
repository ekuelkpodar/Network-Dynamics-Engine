# UNDE architecture

Status: **built**. The design below was approved and implemented; what is built
and verified is listed in `STATUS.md` (579 registry rows; the report generated on 2026-12-29
lists 368 implemented and verified, 208 blocked and 3 not started).
Written 2026-12-11 after reading all eleven tabs of the registry workbook and the
literature survey. Library versions are the ones checked on that date
(see `DECISIONS.md`).

## 1. The design idea

A registered model = a **dynamic** × a **substrate** × an **engine**.

- A *dynamic* is data: a `ModelSpec` (states, update rule, parameters, defaults,
  valid substrates, source). It contains no simulation loop.
- A *substrate* is the structure the dynamic runs on. It exposes one or more
  *views* (CSR adjacency, contact sequence, layer stack, incidence matrix).
- An *engine* is the only place a simulation loop lives. It declares which
  rule types and which substrate views it can execute.

Adding a model should mean adding a spec and a verification test.

## 2. Package layout

```
pyproject.toml            uv-managed; extras: [api], [docs], [jax], [dev]
src/unde/
  registry/               read-only view of the workbook
    loader.py             xlsx -> typed tables (never writes the workbook)
    schema.py             RegistryRow, EngineRow, Relation, Alias, Method, Problem, Concept
  spec/
    model.py              ModelSpec, ParamSpec, SourceRef, Verification
    rules_e1.py           rule payloads executed by E1   (one module per engine)
    rules_e2.py
    rules_e3.py
  models/                 the specs themselves, one module per family (a_compartmental.py ...)
    __init__.py           catalogue: registry ID -> ModelSpec
  substrates/
    base.py               Substrate protocol, view capabilities
    static.py             StaticGraph (CSR, directed/weighted)
    generators.py         ER, BA, WS, lattice, SBM, configuration model
    io.py                 edge list, GraphML, NetworkX/igraph conversion
    metrics.py            degree distribution, components, spectral radius
    temporal.py multilayer.py higher_order.py adaptive.py     (Phase 4-5)
  engines/
    base.py               Engine protocol, Compiled, StopCondition
    e1_discrete.py  e2_monotone.py  e3_linear.py              (Phase 1)
    _kernels/             Numba kernels; no model-specific code
    rng.py                explicit-state PRNG usable inside Numba
  observables/            prevalence, cascade size/duration, order parameters,
                          first-activation time, event stream
  run/
    config.py             RunConfig, EnsembleConfig (Pydantic, JSON round-trip)
    runner.py             simulate(), ensemble()
    results.py            RunResult, EnsembleResult, provenance, save/load
    export.py             config -> JSON, config -> runnable Python snippet
  analytic/               closed-form predictions (thresholds, final sizes, stationary laws)
  extremes/               tails, EVT return levels, early warning, basin stability, splitting
  problems/               influence maximization, immunization, source detection, ...
  api/                    FastAPI app, WebSocket streaming, job manager
  cli.py                  Typer
web/                      React + TypeScript + Vite front end
tests/
  unit/  property/  verification/  benchmarks/
docs/
  ARCHITECTURE.md DECISIONS.md STATUS.md REGISTRY_ISSUES.md
```

## 3. Model spec format

Specs are Pydantic models written in Python (so they are type-checked and can
reference rule payload classes), and serialise losslessly to JSON for the API
and UI.

```python
ModelSpec(
    id="PM-003", name="SIR", engine="E1",
    substrates={"static"},                       # what is implemented AND verified, not what the registry hopes
    rule=CompartmentalRule(                      # engine-specific payload (discriminated union)
        states=("S", "I", "R"),
        transitions=(
            Contact("S", "I", by="I", rate="beta"),      # per S-I edge
            Spontaneous("I", "R", rate="gamma"),
        ),
        clock="continuous",                      # exact event-driven Markov process
    ),
    params=(
        ParamSpec("beta",  meaning="transmission rate per S-I edge", unit="1/time",
                  bounds=(0, None), default=None, default_origin="none"),
        ParamSpec("gamma", meaning="recovery rate", unit="1/time",
                  bounds=(0, None), default=1.0,
                  default_origin="chosen", default_reason="sets the time unit"),
    ),
    source=SourceRef(doi="10.1098/rspa.1927.0118", read="full|abstract|none",
                     location="section and equation numbers used", notes="..."),
    analytic=("sir_final_size_mean_field", "epidemic_threshold_spectral"),
    verification=("tests/verification/test_sir.py::test_final_size", ...),
    status="implemented-verified",
)
```

Rules that matter:

- `default_origin` is one of `source` (with the location in the paper),
  `chosen` (with a reason), or `none` (the user must supply it). There is no
  fourth option; a default cannot be silently invented.
- `source.read` records how much of the paper was actually read. A spec whose
  source could not be read in full is not written; the row goes to
  `REGISTRY_ISSUES.md` instead.
- `substrates` lists only crossings that have their own verification test.
  The registry's Yes/No substrate columns are shown in the UI as "claimed".
- `status` is derived by a script that checks the listed verification tests
  exist and pass; `STATUS.md` is generated, not hand-edited.

### Rule payloads for the Phase 1 engines

| Engine | Payload | Covers |
| --- | --- | --- |
| E1 | `CompartmentalRule`: states, spontaneous and contact transitions, clock (`continuous`, `synchronous`, `random-sequential`) | SI, SIS, SIR, SIRS, SEIR, SEIRS, competitive and cooperative epidemics, rumor models |
| E1 | `LocalUpdateRule`: a named kernel with the fixed signature `(node, state, neighbour states, params, rng) -> new state` | voter, Glauber, majority-vote, q-voter, cellular automata |
| E2 | `ActivationRule`: `edge-probability`, `weighted-threshold`, `fractional-threshold`, `count-threshold`; threshold distribution; rounds or random edge delays | Independent Cascade, Linear Threshold, Watts, bootstrap, coordination game, Gai-Kapadia |
| E3 | `LinearRule`: operator (`A`, `D^-1 A`, `L`, `I - L dt`, ...), mode (`iterate`, `expm`, `solve`, `walkers`), affine term | DeGroot, random walk, restart walk, Laplacian diffusion, Friedkin-Johnsen, Leontief |

`LocalUpdateRule` kernels are engine code, not model code: each kernel is a
generic local rule (copy-a-neighbour, majority, energy-difference flip) that
several registry rows share. I will count and report how many models needed a
new kernel, because that number is the honest measure of whether the design
idea is holding.

## 4. Substrate interface

```python
class Substrate(Protocol):
    kind: Literal["static", "temporal", "multilayer", "higher-order", "adaptive"]
    n_nodes: int
    def view(self, name: str) -> Any: ...        # "csr", "csr_in", "contacts", "layers", "incidence"
    def views(self) -> frozenset[str]: ...
    def fingerprint(self) -> str: ...            # content hash, stored with every result
```

- `StaticGraph` stores CSR out- and in-adjacency (`int32` indices, optional
  `float64` weights) as plain NumPy arrays, so Numba kernels read it directly.
  NetworkX and igraph are used for input, output and generators, never inside
  a hot loop.
- An engine declares the views it needs; `simulate()` refuses a model/substrate
  pair that is not in `ModelSpec.substrates`, with a message saying why.
- Temporal = time-ordered contact array plus snapshot iterator; multilayer =
  list of CSR layers plus an inter-layer coupling table; higher-order =
  incidence CSR (via XGI); adaptive = a mutable edge store with rewiring hooks
  that the engine calls between updates. These arrive in Phases 4 and 5.

## 5. Engine interface

```python
class Engine(Protocol):
    code: str                                             # "E1"
    def compile(self, spec, substrate, params) -> Compiled: ...     # validate, build arrays
    def initialise(self, compiled, init, seed) -> State: ...
    def advance(self, state, until: StopCondition) -> State: ...    # step or run
    def observe(self, state, observables) -> dict[str, np.ndarray]: ...
    def finished(self, state) -> bool: ...
    def run_batch(self, compiled, init, seeds, observables, stop) -> EnsembleResult: ...
```

- `StopCondition` always carries `max_steps` and `max_time`, plus optional
  `absorbing=True`. Every run has finite limits, so models with no guaranteed
  end state (path-vector routing, endemic SIS) stop and report *why* they
  stopped (`absorbed`, `step-limit`, `time-limit`).
- `initialise/advance/observe` is the interactive path (Live Run, stepping,
  scrubbing). `run_batch` is the fast path: the whole ensemble inside one Numba
  `prange` loop, recording only the requested observables.
- Both paths run the same kernel. A test asserts that realisation *k* of a
  batch equals a single run with the *k*-th derived seed.

### Reproducibility

- One integer seed per experiment. Per-realisation seeds come from
  `numpy.random.SeedSequence(seed).spawn(n)`.
- Inside Numba, kernels use an explicit-state generator (state passed as an
  array), not Numba's hidden per-thread generator. Results are therefore
  identical for any thread count and any scheduling order.
- Every result stores: full `RunConfig`, substrate fingerprint, registry file
  hash, `unde` version and git commit, Python, NumPy, SciPy and Numba versions,
  platform, wall time, and the stop reason.

## 6. Results format

```
RunResult
  config: RunConfig              # enough to re-run exactly
  provenance: Provenance
  t: float64[T]
  series: {name: float64[T] or [T, k]}       # prevalence, order parameter, ...
  node: {name: array[N]}                     # first-activation time, final state
  events: optional struct array (t, node, from_state, to_state)
  stop_reason: str

EnsembleResult
  config, provenance, seeds: uint64[R]
  scalars: {name: array[R]}                  # cascade size, duration, peak, ...
  series: {name: array[R, T]} on a common time grid (optional)
  node: {name: array[R, N]} (optional, off by default: memory)
```

On disk a result is a directory or zip with `manifest.json` (config,
provenance, array index) and `arrays.npz`. No extra dependency, readable
without `unde`.

## 7. Python API, CLI

```python
import unde
g = unde.graphs.erdos_renyi(100_000, mean_degree=10, seed=1)
run = unde.simulate("SIR", g, beta=0.3, gamma=1.0, seeds_infected=5, seed=42)
run.plot()                                   # prevalence curves
ens = unde.ensemble("SIR", g, beta=0.3, gamma=1.0, n=100, seed=42)
ens.cascade_sizes.ccdf()                     # distribution, not one trajectory
unde.models.search(family="A", engine="E1", status="implemented-verified")
unde.explain("SIR")                          # mechanism, parameters, source, threshold on g
```

CLI (Typer): `unde models list|show`, `unde run config.json`,
`unde ensemble ...`, `unde status`, `unde bench`, `unde serve`.

## 8. HTTP API (Phase 2)

FastAPI. JSON for metadata, binary frames for state.

| Route | Purpose |
| --- | --- |
| `GET /models`, `GET /models/{id}` | all 323 rows with status, spec if implemented, relations, aliases, concepts |
| `GET /glossary` | Concepts tab |
| `POST /networks` (generate or upload), `GET /networks/{id}`, `/stats`, `/layout` | Network Builder |
| `POST /experiments/check` | inline warnings (for example position relative to the epidemic threshold) |
| `POST /runs`, `GET /runs/{id}`, `GET /runs/{id}/export?format=json|py` | start, fetch, reproduce |
| `WS /runs/{id}/stream` | live frames: time, changed nodes and new states, series point; pause/step/resume messages |

Runs execute in a worker process pool so the event loop never blocks. The
server computes graph layout once per network and sends positions with it.

## 9. Web UI (Phases 2 and 3)

React 19, TypeScript, Vite; Sigma.js 4 with Graphology for the network canvas;
ECharts for charts (log-log axes); React Aria Components for accessible
controls. Screens: Model Explorer, Network Builder, Experiment Builder, Live
Run, Results and Extremes, Compare, plus an Explain side panel and a Reproduce
menu on every result.

Progressive disclosure is structural: each screen has a default view with a
few controls and an "All details" drawer that shows every spec field,
parameter origin and provenance record. Unimplemented models appear in the
Explorer with their registry data and a plain "not implemented" badge; they
cannot be selected in the Experiment Builder.

## 10. Does every model fit an engine?

Counted from the Registry tab: E1 79, E2 19, E3 30, E4 81, E5 19, E6 6, E7 11,
E8 5, E9 14, E10 13, E11 6, E12 35, E13 5.

Every row can be housed, but not all of them the way the brief hopes. Four
findings, listed in full in `REGISTRY_ISSUES.md`:

1. **E12 is not declarative.** Its 35 agent models share a scheduler and a
   spatial index, but each one needs its own rule function. For E12, "a spec
   plus a test" will not hold; expect a spec plus roughly 30 to 100 lines of
   rule code per model.
2. **Seven models need two engines in one loop.** OPA (PM-081), hidden
   failure (PM-127), Manchester (PM-128), time-domain cascade (PM-130), random
   fuse (PM-188), traffic-driven epidemic (PM-101) and Physarum (PM-249) call
   a power-flow, routing or optimisation solve inside a cascade or update
   loop. Engines must be composable; this is designed in from the start.
3. **About twenty rows only fit if an engine is defined more broadly than its
   name.** Examples: E1 "discrete-state" holds continuous-state rows (XY
   model, kinetic wealth exchange, Bak-Sneppen, q-model); E3 "linear operator"
   holds max-plus and min-plus recursions (PM-248, PM-300), a complex-valued
   quantum walk (PM-148) and a thresholded spreading activation (PM-276); E5
   "point process" holds deterministic hybrid neurons (PM-062, PM-071, PM-121)
   that need threshold-crossing detection, not thinning.
4. **A few engine assignments look wrong** and I would ask to move them rather
   than bend an engine: Diamond-Dybvig (PM-253, an equilibrium model with no
   network cascade), Yule-Simon (PM-259, an urn process, on the branching
   engine), Hawkes intensity process (PM-145, a deterministic regression of
   expected intensity), stochastic metapopulation counts on the ODE engine
   (PM-159).

None of these affects Phase 1.

## 11. Testing and verification

- `tests/unit`: spec validation, loader, substrates, seed determinism.
- `tests/property` (Hypothesis): conservation (compartments sum to N; walk
  probability sums to 1), monotonicity of E2 activation, permutation
  invariance under node relabelling, batch-equals-single.
- `tests/verification`: one or more tests per model against a known result,
  with the tolerance derived from the ensemble's standard error and stated in
  the test. A verification test is never loosened to pass; a failing one marks
  the model `implemented-unverified` and is reported.
- `tests/benchmarks`: the SIR target and one benchmark per engine, with
  numbers written to `docs/BENCHMARKS.md` together with the machine.

## 12. Phase plan

Each phase ends with a stop, a report and a commit.

| Phase | Scope | Exit criteria |
| --- | --- | --- |
| 1 | Registry loader; spec format; static substrate and generators; E1, E2, E3; ensemble runner; results; 12 models: SI, SIS, SIR, Independent Cascade, Linear Threshold, Watts, voter, DeGroot, random walk, restart walk, Laplacian diffusion, plus one of Friedkin-Johnsen or bootstrap threshold | Each model has a spec with a read source and a passing verification test, or is listed as blocked with the reason. `STATUS.md` generated for all 323 IDs. SIR benchmark measured and reported. Lint, types and tests clean. |
| 2 | FastAPI service, WebSocket streaming; UI skeleton: Model Explorer, Network Builder, Experiment Builder, Live Run | All 323 models browsable; a Phase 1 model runs end to end from the browser on a 10^4-node graph; keyboard navigation and both themes work. |
| 3 | Extremes toolkit (CCDF, tail exponent with uncertainty, return levels, early-warning indicators, basin stability, multilevel splitting); Results, Compare and Explain views; glossary; Reproduce export | Each estimator verified on synthetic data with a known answer (for example recovering a planted tail exponent; splitting against brute force on a moderately rare event). |
| 4 | E5, E4, E6, E7, E10 with their highest-priority models; temporal and multilayer substrates | Same per-model rule as Phase 1; the first engine composition (E7 calling a flow solve) working. |
| 5 | E8, E9, E11, E12, E13; higher-order and adaptive substrates; Problems modules; documentation site; guided walkthroughs | Remaining models triaged into verified, unverified, blocked; nothing left "not started" without a reason. |

## 13. As built in Phase 1 (differences from the proposal above)

- **Layout.** Specs live in one module, `unde/spec.py` (not a `spec/`
  package); the 13 specs are in `unde/models/catalogue.py`; observables and
  analytic results are single modules (`observables.py`, `analytic.py`).
  Numba kernels sit in the engine modules, not in `_kernels/`. `status.py`
  generates `docs/STATUS.md`. `extremes/`, `problems/`, `api/` and `web/` do
  not exist yet.
- **E1** executes `CompartmentalRule` (spontaneous and contact transitions) in
  exact continuous time only. The synchronous discrete clock and the general
  local-update rule (needed for voter, majority-vote and similar models) are
  not implemented.
- **E2** has three mechanisms: per-edge probability, fraction-of-neighbours
  threshold, weighted-sum threshold.
- **E3** has three modes: `iterate` (x <- gain M x + source_gain x0), `flow`
  (exp(-rate M t) x0 by `scipy.sparse.linalg.expm_multiply`) and `walker`
  (sampled particle, optional restart). Ensembles of `iterate` and `flow` runs
  loop serially; they are deterministic apart from random initial values.
- **Specs** can carry named `variants` (DECISIONS D-021).
- **Results.** As proposed: `manifest.json` plus `arrays.npz`. A single run
  keeps the full event stream (E1) or state trajectory (E3, below 5e6
  numbers); an ensemble keeps scalars per realisation and, on request, time
  series on a common grid and per-node first-activation times.
- **Substrate.** Static graphs only, as planned.

## 14. As built in Phase 2

**Service** (`unde/api/`, needs the `api` extra; `unde serve`). Routes, all
under `/api`: `meta`, `models`, `models/{id}`, `glossary`, `generators`,
`networks` (POST), `networks/upload` (POST), `networks/{id}`,
`networks/{id}/layout`, `experiments/check` (POST), `runs` (POST),
`runs/{id}`, `runs/{id}/export?format=json|python`, `runs/{id}/scalars`, and
the WebSocket `runs/{id}/stream`. Interactive API documentation is at
`/api/docs`. Differences from section 8: threads instead of a process pool
and JSON frames instead of binary ones (DECISIONS D-028); state in memory
(D-029).

**Stream protocol.** The server sends `init` (full node state and the series
so far, so a client can reconnect), then `frame` messages (time, counts per
state, and either the nodes that changed with their new states, or the full
value vector), then `done` (stop reason and summary). Ensembles send `batch`
messages with the scalars of the realisations just finished. The client may
send `pause`, `resume`, `step`, `stop` and `speed`.

**Live layer** (`unde/run/live.py`). `LiveRun` and `LiveEnsemble` drive the
same engines through `initialise`, `advance` and `observe` in slices.

**Front end** (`web/`). React 19, TypeScript 6, Vite 8, React Aria Components
for controls, ECharts for charts, and a Canvas 2D network view (D-026). Four
screens in one page: Model Explorer (all 323 models, search and filters,
detail with parameters, source, verification outcomes and the full registry
row), Network Builder (ten generators or an uploaded edge list; statistics,
degree distribution, picture), Experiment Builder (form generated from the
model spec, with the origin of every default; inline checks and threshold
hints), Live Run (network coloured by state, time series, play, pause, step,
stop, speed; ensembles with progress, histogram and summary; Reproduce as
Python or JSON).

Not built in Phase 2: saved results and the Results and Extremes view,
Compare, the Explain panel and glossary view (all Phase 3, section 15);
guided walkthroughs (Phase 5).

## 15. As built in Phase 3

**Extreme-event toolkit** (`unde/extremes/`, DECISIONS D-034, D-035).

| Module | What it gives | Checked against |
|---|---|---|
| `tails` | `ccdf`, `fit_power_law` (maximum likelihood, start of tail by KS distance, bootstrap intervals, goodness-of-fit p-value), `compare` (likelihood ratio against exponential and lognormal), `sample_power_law` | planted exponents (continuous, discrete), planted start of tail, NumPy's Zipf sampler, known generating families |
| `evt` | `fit_gpd` and `fit_gev` with return levels and intervals, `mean_excess`, `block_maxima` | exact quantiles of the generating distribution; interval coverage over 300 samples; Gumbel limit of exponential maxima |
| `early_warning` | `rolling_indicators`, `detrend`, `early_warning` (Kendall trend, AR(1) surrogate significance) | AR(1) processes with known variance and autocorrelation; a planted slowing-down; false-alarm rate on stationary series |
| `basin` | `basin_stability`, `model_basin_stability`, `proportion`, `wilson_interval` | a bistable equation with basin 2/3; threshold cascade on a complete graph with an exact tipping count |
| `splitting` | `multilevel_splitting` (any Markov simulator), `model_rare_event` (E1 models) | gambler's ruin (exact, about 5e-5); SIS on a complete graph (exact birth-death chain, about 1e-5); brute force on a sparse random graph |

Engine support: `DiscreteStateEngine.advance(..., level=(state, count))` stops
when a state's count reaches a level; `DiscreteStateEngine.clone` restarts a
state with fresh randomness.

**Explanations** (`unde/explain.py`, D-036): `unde.explain(model, graph=None,
**params)` returns the rule in plain sentences, the parameters with the origin
of each default, what to look at, the source, and threshold statements for
the given network. `unde explain MODEL` on the command line.

**Result store** (`unde/run/store.py`, D-033): `ResultStore(root)` with
`save`, `list`, `load`, `rename`, `delete`.

**Service additions** (all under `/api`): `results` (list), `results/{id}`
(GET, PATCH name, DELETE), `results/{id}/export`, `results/{id}/extremes`
(POST: distribution, tail fit, return levels, share above a level),
`results/{id}/early-warning` (POST), `explain` (POST). The `done` message of a
run's stream carries the id of the saved result.

**Front end.** Results (list of saved runs; for an ensemble the outcome
distribution, tail test and return levels; for a single run the time series
and early-warning indicators; rename, delete, Reproduce), Compare (up to four
results: what differs in their settings, overlaid distributions or time
series, summary with differences), Explain (a side sheet with the model
explanation and a searchable glossary of the registry's 155 concepts).

**Command line additions**: `unde explain`, `unde tail RESULT_DIR`, `unde rare`.

Not built: guided walkthroughs (Phase 5); basin stability with a varying
disturbance size and multilevel splitting in the browser (Python and command
line only).

## 16. As built in Phase 4

Five more engines, each with its highest-priority models that could be
implemented from a readable source (eight models; two are blocked, see
REGISTRY_ISSUES section 7).

| Engine | Module | Models | Rule payload |
|---|---|---|---|
| E4 ODE and mean-field | `engines/e4_ode.py` | Bass Diffusion (PM-024) | `OdeRule(system, variables)` |
| E5 Point processes | `engines/e5_point.py` | HawkesN (PM-146) | `PointProcessRule(process)` |
| E6 Branching and trees | `engines/e6_branching.py` | Galton–Watson (PM-082) | `BranchingRule(offspring)` |
| E7 Load and flow | `engines/e7_load.py` | Motter–Lai (PM-078) | `LoadRule(load, tolerance)` |
| E10 Structural | `engines/e10_structural.py` | Site percolation (PM-073), Bond percolation (PM-074), k-core (PM-076), Interdependent failure (PM-080) | `StructuralRule(process, occupation, k)` |

**Stepped engines** (`engines/stepped.py`). The five engines share one base
class, `SteppedEngine`. A subclass supplies `check_params` (cheap parameter
validation, also called by the service while the user types), `_check`
(precomputation), `_begin`, `_step`, `_row` (one row of the time series per
step), `series_names`, `state_names`, `scalars`, and optionally `node` and
`events`. The base class supplies `compile`, `initialise`, `advance`,
`summarise`, `run_batch` and the live-run path, so a new engine of this kind
needs no change to the runner, the service or the front end. Class attributes
say what the engine needs: `substrate_kinds`, `init_modes`, `needs_max_time`,
`time_label`, `threaded`. Randomness is one NumPy PCG64 stream per
realisation, seeded from (run seed, realisation index) (D-039).

**Structural kernels** (`engines/structural.py`, Numba): connected components
of a node-masked or edge-masked graph, optionally restricted to groups;
k-core pruning; shortest-path load (Brandes' algorithm over ordered pairs,
accumulated in 16 fixed blocks so the sum does not depend on the thread
count).

**Engine composition.** E7 is the first engine that calls another engine's
kernels: every round of a Motter–Lai cascade recomputes the load and the
largest component with the structural kernels that E10 uses. This differs
from the plan in section 12, which named "E7 calling a flow solve": no model
that needs a flow solve (power-grid DC flow, PM-079) was implemented in this
phase, so that composition is not built.

**Substrates.**

- `substrates/wellmixed.py`: `NoGraph` (kind `"none"`), for models that have
  no network. `simulate("PM-024", max_time=20)` takes no graph.
- `substrates/multilayer.py`: `MultilayerGraph(layers, names)` (kind
  `"multilayer"`), layers on a common node set; node i of one layer
  corresponds to node i of the others. Generator `interdependent`.
- `substrates/temporal.py`: `TemporalGraph` (time-stamped contacts, window
  snapshots, earliest-arrival times). **No verified model runs on it yet**; it
  is tested as a data structure only.
- New generator `power_law_configuration` (scale-free random graphs, used by
  the Motter–Lai verification).

`ModelSpec.substrates` now decides what a model accepts; the runner, the
service and the interface refuse a mismatch with a plain message.

**Results.** Ensembles of stepped engines return scalars only (no per-node
arrays). Stop reasons gained `"size-limit"` (branching population above
10^15).

**Service and front end.** `network_id` may be null; job and result JSON
carry `series_labels` and `time_label`; live frames of kind `"series"` carry
numbers only. The Experiment page works without a network for models that
need none, hides the starting condition where a model has none, and takes a
list of numbers for vector parameters. Live Run and Results draw one chart
per quantity when the quantities have different units (one axis per chart),
and node counts on one chart otherwise. The Network page builds two-layer
networks and says which layer is drawn.

Not built in Phase 4: any model on the temporal substrate; Hawkes (PM-094)
and Kuramoto (PM-058), blocked on their sources; the BTW sandpile (PM-086),
whose source is readable and whose engine is E7 (an earlier version of this line said E8,
which was wrong); degree-targeted percolation
(Callaway Eq. 13); a flow solve.


## 17. As built in Phase 5

All thirteen engine codes now have at least one implementation. Fifteen
models were added (36 implemented in total), plus two approved substitutes
that left the blocked list. The models were built as nine separate work
packages, each from its source paper with its own verification tests, and
then merged and re-tested together (D-044).

| Engine | Module | Models added | Rule payload |
|---|---|---|---|
| E1 Discrete state (group updates) | `engines/e1_group.py` | Majority rule (PM-107) | `GroupUpdateRule(update, states, tie)` |
| E4 ODE on a network | `engines/e4_ode.py` | Kuramoto (PM-058) | `OdeRule(system="kuramoto")` |
| E4 ODE on a changing network | `engines/e4_temporal.py` | Echo-chamber radicalization (PM-112) | `TemporalOdeRule(system)` |
| E5 Point processes | `engines/e5_point.py` | Hawkes process (PM-094) | `PointProcessRule(process="hawkes")` |
| E7 Load and flow | `engines/e7_sandpile.py`, `engines/sandpile.py` | BTW sandpile (PM-086) | `SandpileRule(threshold, initial_excess)` |
| E8 Flow optimization | `engines/e8_flow.py` | Auction algorithm (PM-296) | `AssignmentRule(method, increment)` |
| E9 Queueing and particle | `engines/e9_queueing.py` | Supermarket model (PM-283), Priority-queue burst model (PM-214) | `QueueRule(process)` |
| E11 Fixed-point clearing | `engines/e11_clearing.py` | Eisenberg–Noe (PM-088), Rogers–Veraart (PM-134), DebtRank (PM-089) | `ClearingRule(process, ...)` |
| E12 Agent-based | `engines/e12_agent.py`, `engines/neighbours.py` | Vicsek (PM-064), Hegselmann–Krause (PM-049) | `AgentRule(model)` |
| E13 Network solve | `engines/e13_network_solver.py` | DC power flow (PM-149), Random fuse network (PM-188) | `NetworkSolveRule(problem, occupation)` |

All are `SteppedEngine` subclasses (section 16), so the runner, the service
and the result store needed no change of design.

**One engine code, several implementations.** The registry files rules under
one code that need different machinery. Two mechanisms exist, both small:
`engines.engine_for(code, rule)` looks up `RULE_ENGINES[(code, rule.kind)]`
and falls back to `ENGINES[code]` (used for E1, whose main engine is not a
stepped engine); and `RuleDispatch` (`engines/dispatch.py`) is a stepped
engine that stands in `ENGINES` and forwards every call to the member for the
rule's kind (used for E4). Within one engine class a rule field can also
select the kernel (E5 `process`, E7 sandpile, E9 `process`, E11 `process`,
E12 `model`, E13 `problem`). Every caller goes through `engine_for`. Having
two mechanisms is a result of parallel development; folding `RuleDispatch`
into `RULE_ENGINES` is a possible clean-up and changes no behaviour.

**Composition.** The random fuse network is the first composed model: its
cascade loop (find the hottest fuse, remove it, repeat) calls the same sparse
network solve as DC power flow after every removal. The solve factorises
small systems and uses a conjugate-gradient kernel with a residual check for
large ones.

**Per-rule hooks on the stepped base.** `requires_max_time(rule)` and
`init_modes_for(rule)` let models of one engine differ (Hawkes needs an end
time, HawkesN does not; DebtRank has starting nodes, the payment models do
not). `allow_directed` lets an engine accept directed graphs (E11, where an
edge u → v of weight w means u owes v the amount w).

**New substrates.**
- `Hypergraph` (`substrates/higher_order.py`, kind "higher-order"): groups of
  nodes in two CSR layouts, with generators `gatherings`, `equal_groups` and
  `random_groups`, a fingerprint and a recorded specification. For drawing
  and for network measures the service uses its projection (links between
  nodes that share a group).
- `ActivityDrivenGraph` (`substrates/adaptive.py`, kind "adaptive"): no stored
  links; each node has an activity and the model draws that step's contacts.
  The service draws the nodes only.
- `assignment_problem` generator: a dense persons-by-objects value table as a
  weighted graph, for the auction algorithm. A convenience of this library.

**Problems** (`unde.problems`, docs/problems.md): influence maximization
(greedy on one fixed sample of live-edge graphs, with the spread reported on
an independent sample), acquaintance immunization with its analytic
threshold, and rumor centrality. Python and command line (`unde influence`,
`unde immunize`); not in the web interface.

**Triage** (`unde/triage.py`). Every registry row that is not implemented and
not blocked carries a stated reason in docs/STATUS.md: whether an open copy
of its source is listed (from OpenAlex metadata for 306 DOIs, stored in
`registry/data/source_access.json`), and any engine-fit finding from
REGISTRY_ISSUES section 4. "An open copy is listed" is metadata, not a
download: Phase 5 found listed copies that refused automated access.

**Interface.** Guided walkthroughs (`web/src/guides.ts`): four step-by-step
tours that build the network, set the parameters and start the runs. The live
and results pages put node counts on one chart and every other recorded
quantity on its own, because their units differ. A model that runs with or
without a network (Hawkes) offers the choice. The experiment form names the
kind of network a model needs. Uploaded edge lists whose node names are
exactly 0 to N−1 keep those numbers, so node lists and per-node values refer
to the file's own numbering.

**Documentation site.** `mkdocs.yml` with Material for MkDocs and
mkdocstrings: `uv run --group docs mkdocs serve`. `docs/models.md` is
generated from the catalogue by `scripts/build_model_pages.py`; a unit test
fails if it is out of date.

**Not built in Phase 5.** Models on the multilayer substrate beyond PM-080;
any model on the stored temporal substrate; dynamic network flow (PM-036,
source is a scan that was not read); AC power flow; Jackson networks
(blocked); Elliott–Golub–Jackson; Deffuant–Weisbuch; the 3-D sandpile;
collective-influence dismantling; Problems in the web interface. 284 registry
rows remain not started, each with a reason in STATUS.md.

## 18. Added after Phase 5: imitation rules on E1

`ImitationRule` (`spec.py`) is the third kind of rule filed under engine code
E1, executed by `engines/e1_imitation.py` and found through `RULE_ENGINES`
like the group update. One rule kind covers three registry rows, which differ
only in the fields they set: PM-105 q-voter (random-sequential clock, `panel`
and `flip_on_split`), PM-109 noisy voter (continuous clock, `copy_rate` and
`noise`) and PM-174 zealot voter (continuous clock, `copy_rate`,
`biased_nodes` and `bias_rate`). A node that consults its neighbours changes
opinion with probability x^q + ε(1 − x^q − (1 − x)^q), x being the share of
its neighbours that disagree; q = 1 is copying one random neighbour. The
kernel is Numba code using the explicit-state generator of `engines/rng.py`;
it keeps for every node the number of neighbours holding the second opinion,
so an update that changes nothing costs no work, and the continuous clock is
simulated exactly by merging the Poisson streams of the three kinds of event.
A run is cut into steps of one unit of time. PM-045 Voter itself stays
blocked: no spec uses the rule with only its defaults.

## 19. Batch 6: other additions after Phase 5

Seventeen models were added in six packages (D-048). What changed in the
engine layer:

- **E1** now has five implementations behind one code, chosen by rule kind
  through `RULE_ENGINES`: compartmental (default), group update, imitation
  (§18), pair influence (`e1_pair.py`, PM-106 Sznajd on a chain) and one-step
  contagion (`e1_step.py`: a node passes on what it carries for exactly one
  time step; PM-012 uses several contagions with different step lengths,
  PM-122 one contagion with a refractory cycle, an external drive and fixed
  random link probabilities). The compartmental rule gained seed states
  taken in turn and rates that are a product of two parameters (PM-013).
- **E2**: the threshold rule can take its threshold as a ratio of two
  parameters with an explicit rule for exact equality (PM-090).
- **E4**: `OdeRule` systems `swing` (PM-117) and `replicator` (PM-053). The
  ODE engine can restart integration at known jumps of the right-hand side
  and lets a system name its series and summaries.
- **E7**: fiber bundle (`e7_fiber.py`, equal and local load sharing) and the
  efficiency cascade (`e7_efficiency.py`, with shortest-path kernels in
  `efficiency.py`), both stepped engines found through `RULE_ENGINES`.
- **E10**: leaf removal as a process of the structural rule (PM-243), and
  two stepped engines in `e10_growth.py` for directed percolation (PM-075)
  and invasion percolation (PM-077). Stepped engines can declare that they
  need a directed network.
- **E12**: an agent model can declare that it also runs on a static network
  (PM-048); the naming game (PM-111) uses no network.
- **Generators**: `directed_lattice` and `directed_random`.

Not done: the web interface has no matrix or start-vector inputs (payoff
matrices and initial phases are typed as lists), and it labels the states of
PM-090 as inactive and active.

## 20. Batch 7 additions

Fourteen models were added in five packages (D-049):

- **E1**: two more implementations behind the code, both stepped engines in
  `e1_field.py`: a zero-temperature field sweep (PM-181; one step is one
  avalanche, kept as events in a single run) and threshold units examined
  one at a time (PM-120). E1 now has seven implementations chosen by rule
  kind.
- **E3**: the linear rule gained the adjacency operator, a growth flow with
  a natural end time (PM-169), and reweighted walks built in
  `walk_weights.py` (PM-166 by the leading eigenvector, PM-030 by a power of
  the distance).
- **E4**: three single-unit systems in `e4_neural.py` (PM-072, PM-187,
  PM-069) and an optional `track` hook that follows maxima along the
  solver's dense solution.
- **E9**: a transport rule and engine (`e9_transport.py`) for exact
  continuous-time jump processes: exclusion on a line (PM-040), the
  zero-range process on a network (PM-039) and the loss network (PM-282).
- **E12**: three rule sets in `e12_collective.py` (PM-116, PM-173, PM-176).

Explain text for the newer packages lives in `explain_cascade.py`,
`explain_spins.py`, `explain_transport.py` and `explain_neural.py`, hooked
into `explain.py`.

## 21. Batch 8 additions

Fifteen models were added in six packages (D-050):

- **E1**: three more stepped engines chosen by rule kind. `e1_urn.py`
  (PM-212: every node draws from its own and its neighbours' urns),
  `e1_exchange.py` (PM-257: random pairs trade, money conserved, no
  network) and `e1_traffic.py` (PM-154, PM-246: vehicles on a periodic grid
  of cells, one or two streams).
- **E3**: the linear rule gained a `holdings` operator on a two-sided
  bank-asset network and a per-spec default number of steps (PM-137).
- **E4**: `sde.py`, a fixed-step stochastic Heun integrator used when a
  system declares a `noise` amplitude (PM-256); systems in `e4_growth.py`
  (PM-026, PM-256) and `e4_traffic.py` (PM-199); an optional `events` output
  per system; parameters of no-network systems are checked before the run.
- **E10**: `e10_clusters.py` (PM-193, PM-277) and `e10_extinction.py`
  (PM-162), with their specs in `models/catalogue_structure.py`.
- **E11**: the clearing rule gained the processes `cross-holdings` (PM-091)
  and `fire-sale` (PM-135); the default-algorithm pass is now a module
  function shared with the two earlier clearing models.
- **E12**: rule sets in `e12_social.py` (PM-052, PM-104). An agent model
  can declare that it accepts directed networks; `SteppedEngine` has a
  per-rule `allows_directed` hook for this, used by the compiler and by the
  service's network checks.

Explain text for these packages lives in `explain_growth.py`,
`explain_structure.py`, `explain_finance.py`, `explain_exchange.py`,
`explain_traffic.py` and `explain_social.py`. The traffic specs are in
`models/traffic.py`.

## 22. Batch 9 additions

Seventeen models were added in six packages (D-052). Each package keeps its
specs in `models/catalogue_<package>.py` and its explain text in
`explain_<package>.py`, hooked into the shared modules by one line each.

- **E1**: `e1_awareness.py` (PM-014, three stages per step on a two-layer
  network), `e1_recovery.py` (PM-191), `e1_opinion.py` (PM-313, PM-314: one
  agent updated per turn, continuous opinions) and `e1_avoid.py` (PM-168).
- **E3**: `e3_walkers.py` (PM-204: many independent walkers and the load
  they put on each node) and a `fractional-laplacian` reweighting in
  `walk_weights.py` (PM-033).
- **E4**: `e4_tipping.py` (PM-206: a ramp-and-settle experiment with its own
  end), `e4_spiking.py` (PM-185) and `e4_biology.py` (PM-163, PM-265,
  PM-312). `OdeSystem` gained `advance` (a system that steps itself), and
  `method` and `jac` (an implicit solver for a stiff system).
- **E7**: `e7_growth.py` (PM-189: a network grown link by link with a
  betweenness load limit).
- **E9**: `e9_routing.py` (PM-156: packets with queues and a next hop that
  weighs distance against congestion).
- **E10**: `e10_choice.py` (PM-124: links chosen among candidates by cluster
  sizes, on a union-find structure).
- **E12**: `e12_swarm.py` (PM-184) and `e12_argument.py` (PM-236).

## 23. Batch 10 additions

Fourteen models were added in six packages (D-053), laid out as in batch 9.

- **E1**: `e1_renewal.py` (PM-010: exact event-driven simulation on a heap,
  with Weibull waiting times per link), `e1_packets.py` (PM-101: packets
  routed with the E9 shortest-path kernels carry the infection),
  `e1_market.py` (PM-270: several separate worlds in one run, no network),
  `e1_rewire.py` (PM-211: a threshold network that finds its attractor and
  rewires one node per step) and `e1_bistable.py` (PM-291: a split-step
  Langevin scheme on a lattice; `variates.py` holds normal, gamma and
  Poisson variates on the explicit generator state).
- **E4**: three systems for the existing ODE engine: `e4_strains.py`
  (PM-266, integrates itself through `advance` with a very small absolute
  tolerance), `e4_transients.py` (PM-241, exact heat-kernel sums with the
  next firing located by root finding) and `e4_attention.py` (PM-316, state
  in logarithms).
- **E5**: `e5_activity.py` (PM-195, PM-228 and PM-242, each its own rule
  kind and engine).
- **E8**: `e8_cascade.py` (PM-278: deletion of reactions and metabolites to
  a fixed point, with reversible reactions as mirror pairs) and a
  `reaction_network` generator.
- **E9**: `e9_mobility.py` (PM-250: one walker that builds its own set of
  locations) and `e9_payments.py` (PM-255: exact event-driven payments, with
  a binary indexed tree to pick a bank in proportion to its deposits).

## 24. Batch 11 additions

Sixteen models were added in seven packages (D-055), laid out as before.

- **E1**: `e1_rotor.py` (PM-321: a walker that turns the arrow of each node
  it leaves; ends on the Euler circuit, or runs with sinks), `e1_layers.py`
  (PM-320: loads passed down a layered lattice, one layer per step) and
  `e1_traps.py` (PM-286: hops among traps with fixed random lifetimes).
- **E2**: `e2_portfolio.py` (PM-136: banks and assets as the two sides of a
  directed network) and an `edge-weight-cutoff` mechanism of the activation
  rule (PM-226).
- **E3**: the linear engine gained `coherent` (PM-148: complex amplitudes
  under exp(-i gamma L t), reported as probabilities) and `no_return`
  (PM-167: walks and distributions on directed edges, in `e3_arcs.py`).
- **E4**: `e4_metapop.py` (PM-159: particles followed one by one, reaction
  in every node and then diffusion, behind the E4 code with its own rule
  kind), `e4_spatial.py` (PM-311) and `e4_markets.py` (PM-192) as systems
  of the ODE engine, which gained an optional `check` hook.
- **E5**: `e5_popularity.py` (PM-164 and PM-144: each event draws a Poisson
  number of successors at random delays, exact in continuous time; PM-196:
  a counting process sampled exactly on a transformed clock).
- **E12**: `e12_evolution.py` (PM-210: the attractor is computed from
  strongly connected components, not integrated; PM-209: couplings are a
  hashed function of the two genomes) and `e12_medium.py` (PM-315: agents
  and one shared medium).
- Every engine whose work per step can grow caps it and ends the run with
  "size-limit".

## 25. Batch 12 additions

Fourteen models were added in six packages (D-057), laid out as before.

- **E1**: `e1_games.py` (one `matrix-game` rule with two procedures:
  log-linear revision for PM-114, regret matching for PM-303),
  `e1_neighbour_learning.py` (PM-272: Bayesian beliefs from one's own and
  observed outcomes) and `e1_cooperation.py` (PM-305: simultaneous best
  replies with period-2 detection; PM-273: tags and tolerances, one
  generation per step, no network).
- **E2**: `e2_signed.py` (PM-102: positive and negative activation with one
  activator drawn per target).
- **E4**: `e4_seizure.py` (PM-221) and `e4_interface.py` (PM-245) as systems
  of the ODE engine; `e4_dispersal.py` (PM-323: one generation per step on
  a line, the integral summed directly because FFT rounding swamps the
  leading edge) and `e4_leverage.py` (PM-252: a map with early stops).
- **E5**: the `ageing-attachment` rule gained optional forecast fields
  (PM-143); `e5_intensity.py` (PM-145: a convolution over the whole
  history, capped at 100,000 steps).
- **E11**: `e11_deposits.py` (PM-254: buffers, liquidation values solved
  jointly, reusing the clearing solver).
- **E13**: `e13_adaptive.py` (PM-249: the pressure matrix is laid out once
  and refilled each step; very thin tubes enter at a floor so the
  factorisation stays regular).

## 26. Batch 13 additions

Ten models were added in six packages (D-059), laid out as before.

- **E1**: the `matrix-game` rule gained the procedure `attraction` (PM-301)
  in `e1_games.py`; `e1_reinforced.py` (PM-322: link weights grow with the
  walk; ceiling of 2,000,000 steps).
- **E2**: `e2_deposit.py` (PM-253: one bank, no network, at most two rounds).
- **E3**: `e3_complements.py` (PM-304: equilibrium by a sparse solve,
  refused above the eigenvalue bound; inter-centrality by a dense inverse
  up to 3,000 nodes).
- **E4**: `e4_social_learning.py` (PM-234) and `e4_wave.py` (PM-041: the
  vertex form uses the ODE engine's integrator; the edge form is exact at
  multiples of 1/c by a Chebyshev recurrence).
- **E7**: `e7_dispatch.py` (PM-081: a least-cost dispatch by linear
  programme each round, then outages of overloaded lines; reuses the E13
  flow kernel).
- **E10**: `e10_marching.py` (PM-043: fast marching on square and cubic
  lattices only).
- **E12**: `e12_barter.py` (PM-262) as a model of the agent engine.
- **E13**: `e13_power.py` (PM-150: Newton's method, one iteration per step;
  direct factorisation only while a band bound holds, otherwise GMRES, and
  "size-limit" if that fails).

## 27. Batch 14 additions

Twelve models were added in six packages (D-061), laid out as before.

- **E1**: `e1_households.py` (PM-264: contacts within groups and across the
  population, general infectious periods; groups from a hypergraph or the
  neighbours of a network; a cap on pending contacts ends with
  "size-limit").
- **E2**: `e2_delay.py` (PM-016: event by event with a heap, earliest
  arrival wins) and `e2_topics.py` (PM-103: link values mixed over topics
  before the existing activation engine runs).
- **E3**: `e3_consensus.py` (PM-235, PM-290, PM-268) and `e3_production.py`
  (PM-140: influence vector by a sparse solve; steps are orders of
  interconnection).
- **E4**: `e4_boxes.py` adds the systems `lorenz96` (PM-275, with an
  optional twin run) and `stommel` (PM-292) to the ODE engine.
- **E5**: `e5_spatial.py` (PM-096: cluster simulation on the plane; needs a
  time limit; a cap on pending events).
- **E6**: `e6_influence.py` (PM-129: the network given is the influence
  graph, not the grid; includes the estimator from cascade data).
- **E9**: `e9_orderbook.py` (PM-223: exact event simulation on a price
  window that follows the prices; needs a time limit).

## 28. Batch 15 additions

Fifteen models were added in six packages (D-063), laid out as before.

- **E1**: `e1_protocols.py` (PM-295: blocks found and relayed event by
  event, needs a time limit; PM-299: the path-vector protocol on an
  instance that is its own graph), `e1_jobs.py` (PM-317: job news passed
  to unemployed contacts, in periods), `e1_selection.py` (PM-057:
  fitness-proportional birth and death on a weighted directed graph, whole
  ensembles inside the kernel; PM-274: generations of donors and
  recipients with image scores, no network).
- **E2**: `e2_sets.py` (PM-017, PM-018: the rule kind `set-activation`,
  with a threshold function chosen per run or a triggering set drawn per
  node).
- **E3**: `e3_pushsum.py` (PM-294: sums and weights pushed in rounds).
- **E4**: `e4_bursts.py` (PM-121, filed under E5, and PM-165, filed under
  E1: `FiledOdeEngine` is the ODE engine under another code),
  `e4_ratecontrol.py` (PM-200: primal and dual systems on a two-sided
  network of resources and routes), `e4_mutation.py` (PM-054).
- **E12**: `e12_flock.py` (PM-118: all-to-all alignment in open space,
  continuous or as a map; PM-261: burglars on a regular network with a
  `prepare` hook), `e12_formation.py` (PM-271: one pair of players per
  step until pairwise stable; the final links are returned as events).


## 29. Batch 16 additions

Thirteen models were added in six packages (D-066), laid out as before.

- **E1**: `e1_culture.py` (PM-050: the rule kind `feature-copy`, a vector
  of traits per node, one step is N events), `e1_groupgame.py` (PM-115:
  `group-game-imitation`, every node and its neighbours form a group; the
  largest possible payoff difference is computed per link at compile time,
  with a ceiling on that work).
- **E2**: the activation rule gained optional per-count thresholds and
  seeding of a node with its neighbours (PM-021); earlier models are
  unchanged.
- **E3**: `e3_distance.py` (PM-300: `distributed-shortest-path`, an
  estimate per node and a buffer per link, transmit and compute events),
  `e3_pumped.py` (PM-147: `pumped-diffusion`, exact by eigenvectors up to
  1,000 nodes, iterative above; a run estimated above 1e10 operations is
  refused).
- **E4**: `e4_circuits.py` (PM-068 `repressilator`; PM-240
  `synfire-chain`, self-integrating on a 0.1 ms grid), `e4_ecology.py`
  (PM-201 `mutualistic-network` on a two-sided network, PM-267 `siwr`,
  PM-175 `language-competition`), `e4_headway.py` (PM-279: the rule kind
  `headway-control`, no network). The ODE engine gained two small general
  hooks: a self-integrating system can end its own run with a stop reason,
  and a system can name a `limit` function whose zero ends the run with
  "size-limit".
- **E10**: `e10_navigation.py` (PM-158: `greedy-navigation` on a lattice;
  long-range contacts are drawn when the message arrives).
- **E12**: `e12_relocation.py` (PM-113: the rule kind `relocation` on a
  board with vacancies, no network).

## 30. Batch 17 additions

Twelve models were added in six packages (D-068), laid out as before.

- **E1**: PM-011 is a parameterisation of the existing compartmental rule
  (two contagions, no new code in the engine). `e1_aloha.py` (PM-281: the
  rule kind `random-access`, event-driven, no network). PM-219 is the ODE
  engine under code E1 (system `balanced-binary`, self-integrating, wiring
  drawn inside).
- **E2**: `e2_markets3.py` (PM-056: `threshold-play`, synchronous best
  replies that can switch back, ends at a fixed point or a 2-cycle;
  PM-138: `funding-withdrawal`, thresholds from balance sheets, reusing the
  monotone round kernel).
- **E4**: `e4_beliefs.py` (PM-289: `belief-propagation` on trees; a
  network with a cycle or a node of two parents is refused).
- **E5**: `e4_neurons2.py` (PM-062 `pulse-coupled` and PM-071
  `lif-network`, both exact from event to event through the ODE engine's
  `advance` hook, filed under E5).
- **E7**: `e7_release.py` (PM-087: `threshold-release` on an open
  two-dimensional lattice; one step is one earthquake).
- **E9**: `e9_backpressure.py` (PM-157: `backpressure`, queues per
  destination and a heaviest allowed link set each slot; at most 400 nodes
  under the matching constraint).
- **E12**: `e12_insects.py` (PM-237 `contest-hierarchy` and PM-066
  `ant-system`, agent models on their own lattice or towns, no network).

## 31. Batch 18 additions

Six models were added in six packages (D-071), laid out as before.

- **E1**: PM-108 is the existing imitation rule with one new optional
  field, `majority_noise` (random-sequential only). `e1_automaton.py`
  (PM-180: the rule kind `neighbourhood-table`, an ordered left, self,
  right table on a ring or a chain; other networks are refused).
- **E4**: three new systems of the `ode` rule: `random-community`
  (PM-161, `e4_foodwebs.py`; the first system that takes a directed
  network, through the new `OdeSystem.directed`; state kept as a unit
  vector and a log length), `frenkel-kontorova` (PM-171, `e4_chains.py`,
  no network) and `stuart-landau` (PM-061, `e4_oscillators3.py`, no
  network, with a cap on work). `e4_roadflow.py` (PM-280: the rule kind
  `road-riemann`, a Godunov scheme on one road with the flux taken from
  the exact Riemann solution in `analytic_roadflow.py`).

## 32. Batch 19 additions

One model was added (D-074); five of the six packages contain only
blocked entries (`catalogue_spins2.py`, `catalogue_media.py`,
`catalogue_neural.py`, `catalogue_swarms2.py`, `catalogue_economy2.py`).

- **E4**: one new system of the `ode` rule, `morphogens` (PM-032,
  `e4_lattices.py`, `analytic_lattices.py`, `explain_lattices.py`): two
  concentrations per node, three reaction systems stated by the source,
  the source's floor at zero, and its ramp of the catalyst parameter. The
  system drives the integrator itself, restarts at the turns of the ramp,
  and ends with `size-limit` above a fixed amount of work or when a
  concentration passes 1e9.

## 33. Batch 20 additions

Nine models were added in six packages (D-077), laid out as before.

- **E3**: PM-034 is the existing linear flow with operator `L-left`;
  `LinearRule` gained `nonnegative_weights`.
- **E4**: three new systems of the `ode` rule: `two-factor-worm`
  (PM-100, `e4_worm.py`), `patch-occupancy` (PM-160) and `macroparasite`
  (PM-309, both `e4_ecology2.py`; the latter integrates in ln H and P/H
  and stops with `size-limit`). `e4_supply.py` (PM-141: the rule kind
  `order-up-to`, a stepped engine, no network).
- **E5**: `e5_marked.py` (PM-098: the rule kind `marked-hawkes`, thinning
  with magnitudes and a power-law response, capped at 50,000 events) and
  `e5_cox.py` (PM-293: the rule kind `log-gaussian-cox`, a Gaussian field
  by the Fourier method on an extended grid; no time, one step per
  column).
- **E6**: `e6_proportional.py` (PM-259: the rule kind
  `proportional-growth`, one unit per step, series thinned).
- **E12**: `e12_landscape.py` (PM-207: the rule kind `adaptive-walk`;
  the landscape is held in memory and capped at 2^20 sequences).

## 34. Batch 21: nothing added

The last fourteen registry rows were all blocked (D-080), so batch 21
added five reason-only modules (`catalogue_persuasion.py`,
`catalogue_routing.py`, `catalogue_mechanics.py`, `catalogue_partners.py`,
`catalogue_agents.py`) and no engine, rule or explain code. The catalogue
is complete in the sense that every row is implemented and verified (221)
or blocked with a reason (102).
