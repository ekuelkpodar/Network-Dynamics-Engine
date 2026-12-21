# USDE status

What is built in the USDE discovery layer, with the evidence for each claim. Every
equation or model USDE produces is a **candidate (not a verified UNDE model)**. The
UNDE catalogue is unchanged by USDE: 323 registry rows, 221 implemented-and-verified,
102 blocked, no new `PM-` models.

Statuses: **implemented** (built and tested here), **experimental** (built, but a part
could not be run or tested here; the reason is given), **proposed** (designed, not
built), **blocked** (needs something unavailable).

## Components

| component | status | evidence |
|---|---|---|
| records, storage, expression trees (`schemas.py`, `storage.py`, `expressions/`) | implemented | `test_usde_expressions.py` (parser refusals, limits, JSON round trip, fixed constants, snapping, units) |
| ingestion and dataset store (`ingestion/`, `datasets.py`) | implemented | `test_usde_ingest_formats.py`, `test_usde_ingest_refusals.py`, `test_usde_datasets.py` |
| profiling (`profiling/`) | implemented | `test_usde_profile.py` (profiling is a function, not a discovery engine; capability D01 in the catalogue is therefore listed as proposed) |
| D11 symbolic regression: templates, sparse, gplearn backends | implemented | `test_usde_symbolic_engine.py`, `test_usde_symbolic_backends.py`, [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md) |
| D11 PySR backend | implemented (off by default; needs Julia and `USDE_ENABLE_PYSR=1`) | `tests/usde/test_usde_pysr_integration.py` (marker `pysr`) passed here with PySR 2.7.3 and Julia 1.11.9 installed by juliaup: D11 with PySR alone recovers y = 2.5 x² − 1 |
| `Dockerfile.usde`, `.github/workflows/usde-pysr.yml` | experimental | written, not run: this sandbox has no Docker daemon, and the workflow runs on GitHub Actions after merge; the same steps (juliaup, `uv sync`, first `import pysr`, `pytest -m pysr`) were run here directly |
| validation helpers (`validation/`) | implemented | `test_usde_symbolic_validation.py` |
| experiments (`experiments.py`) | implemented | `test_usde_experiments.py` (lifecycle, tamper detection, failure, cancellation, rerun) |
| job runner (`jobs.py`) | implemented | `test_usde_jobs.py` (wall-time kill, cooperative and forced cancel, queue of two) |
| reports (`reports.py`) | implemented | `test_usde_reports.py` |
| HTTP API (`api.py`, mounted at `/api/usde`) | implemented | `test_usde_api.py`, which also checks `/api/meta` still reports 323 models |
| command line (`usde`) | implemented | `usde engines list`, `usde bench` were run to produce the benchmark file |
| web: Discover section | implemented | `web/e2e/flow-discover.cjs` run in Chromium against `unde serve`; network-structure mode with the growth-rule question and "Build one network" (WP-S6): `web/e2e/flow-structure.cjs`; documents builder: `web/e2e/flow-documents.cjs` |
| USDE reference systems (`reference/`) | implemented | `test_usde_reference.py` (exact properties; agreement with UNDE's Kuramoto) |
| UNDE-backed reference trajectories (`reference/unde_systems.py`) | implemented | `test_usde_reference.py` (Gompertz, Lorenz-96, SIR reproducible with seeds) |
| synthetic data factory (`synthetic/`, `usde synthetic generate`) | implemented | `test_usde_synthetic.py` (degradations, determinism, graph stored separately, engines never open manifests) |
| candidate models (`candidates.py`, `simulation/candidate.py`, `usde candidates`, `/api/usde/candidates`, Simulate on the Discover page) | implemented | `test_usde_candidates.py`; `web/e2e/flow-discover.cjs` (simulate step) |
| derivative estimation (`derivatives/`: fd, Savitzky–Golay, smoothing spline, total variation) | implemented | `test_usde_derivatives.py` |
| D12 system identification (`discovery/dynamics/`; backends `sindy` (PySINDy 2.1, MIT) and `builtin-stlsq`) | implemented | `test_usde_dynamics_recovery.py` (exact term sets of Lotka–Volterra and SIR at 1 % noise, seeds 0–2, default configuration, both backends; noise-free Lorenz-63), `test_usde_dynamics_engine.py` (warnings, refusals, determinism, cancellation, no access to manifests); `web/e2e/flow-dynamics.cjs`; benchmark in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md) |
| D12 weak-form option | experimental | sindy backend, polynomial library and uniform grid only; tested on Lotka–Volterra only; no ensemble or support refinement |
| D12 delay embedding (Takens) | implemented | `test_usde_dynamics_engine.py` |
| D14 network dynamics discovery (`discovery/network/dynamics.py`; known network, unknown f and g) | implemented | `test_usde_network_d14.py` (graph diffusion: only `x_j - x_i`, coefficient within 2 %; Kuramoto: only `sin(theta_j - theta_i)`, K within 2 %, per-node constants within 0.02; refusals, determinism, cancellation); benchmark in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md) |
| D14 backend `gnn-sr` (`discovery/network/gnn_sr.py`; extra `gnn`, torch; WP-S6, decision D-26) | implemented (optional) | `test_usde_network_gnn_sr.py` (graph diffusion: the proposed coupling correlates ≥ 0.99 with x_j − x_i and D14 recommends it; same result twice and torch state restored; `unavailable` without torch; several states refused). On Kuramoto the messages were not sparse and the fitted shape was not sin (warnings `messages-not-sparse`, `sr-poor-fit`); STLSQ kept sin |
| Task 4: unknown network and dynamics (`discovery/network/joint.py`, D14 task `network-and-dynamics`, `usde discover network-and-dynamics`, `usde bench --task4`; WP-S6, D-26) | implemented | `test_usde_network_joint.py` (diffusion and Kuramoto recovered, history and convergence, warnings, refusals, determinism); component check in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): diffusion 3 of 3 and Kuramoto 3 of 3 seeds with edge F1 1.000 and the exact coupling term (needed 2 of 3, F1 ≥ 0.9) |
| documents to network (`ingestion/documents.py`, `usde dataset from-documents`, `usde dataset extraction`, `POST /api/usde/datasets/from-documents`, Discover "Build a network from documents"; extras `documents`, `documents-nlp`; WP-S6, D-26) | implemented; spaCy entities `unavailable` (no pipeline installed) | `test_usde_documents.py` (co-occurrence counts by construction and window, provenance, determinism, `.txt`/`.md`/`.pdf`/`.docx`, refusals and warnings, `unavailable` without the extra, CLI and API, no synthetic imports); `web/e2e/flow-documents.cjs` |
| D15 network reconstruction (`discovery/network/reconstruction.py`; known dynamics form, unknown network) | implemented | `test_usde_network_d15.py` (diffusion: recall 1, precision ≥ 0.9; Kuramoto: PR-AUC ≥ 0.9; inferred edges carry evidence status `inferred` and never touch the observed graph dataset; a single linear trajectory is flagged `non-identifiable`) |
| observation models (`observation/`: incidence, prevalence, reporting fraction, delays; Poisson, negative binomial, Gaussian) | implemented | `test_usde_observation.py` |
| D21 compatibility (`inference/compatibility.py`; which models a dataset can be compared with; a D16 fitted graph can stand in for an observed one, option `graph_candidate`) | implemented | `test_usde_compatibility.py` |
| D22 calibration (`inference/calibration/`; km-sir, km-seir, ODE candidates, UNDE PM-003/PM-005; known network, mean-field, graph family or a D16 fitted generator (`fitted:<candidate>`); profiles and identifiability report) | implemented | `test_usde_calibration_ode.py`, `test_usde_calibration_ident.py` (early-epidemic beta/gamma confound: the growth rate is identified, beta and gamma are not), `test_usde_calibration_engine.py`, `test_usde_calibration_network.py` (PM-003 on a known Erdős–Rényi graph within the tolerances stated in the test), `test_usde_calibration_family.py` (unknown network: the report states the approach and identifiability) |
| D24 simulation-based inference (`inference/likelihood_free/`, `inference/patterns.py`, `usde discover sbi`, job task `simulation-based-inference`, `usde bench --sbi`; ABC rejection, ABC-SMC, NPE with the optional `sbi` extra; WP-S4, decision D-24) | implemented | `test_usde_patterns.py` (patterns on closed-form curves, undefined patterns, refusals), `test_usde_sbi_abc.py` (exact posterior of a conjugate normal toy for rejection and SMC, regression adjustment, determinism, cache hit and damaged, altered or pickled cache rebuilt, cancellation, priors), `test_usde_sbc.py` (uniform ranks for the exact posterior, an overconfident one flagged, binomial region), `test_usde_sbi_npe.py` (NPE on the toy, deterministic, `unavailable` without the extra, nothing written to the working directory), `test_usde_sbi_engine.py` (experiment record and cache, refusals, each named warning, diagnostics rules, reference model with SMC, fitted generator, job API and CLI, no synthetic imports); gate in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): ABC rejection **passed**, NPE **failed** for β (81 of 100 at 90 %; warning `npe-coverage-failed`) |
| Bayesian inference with a likelihood (D23) | proposed | [SIMULATION_BASED_INFERENCE.md](SIMULATION_BASED_INFERENCE.md) |
| D27 model arena (`arena.py`, `usde arena`, `POST /api/usde/model-selection/jobs`, Arena mode on the Discover page) | implemented | `test_usde_arena.py` (one blocked split for every contestant, ranking by held-out RMSE, ties within 5 %, failed contestants listed and not ranked, refusals, cancellation; D24 `sbi:` contestants and per-pattern held-out scores with predictive-band checks); `web/e2e/flow-arena.cjs` run in Chromium against `unde serve` |
| data root of engines (`RunContext.data_root`) | implemented | `test_usde_data_root.py` (an engine reads datasets only under the experiment store's root; an option pointing elsewhere is refused) |
| ND2 adapter (`discovery/network/nd2.py`) | proposed (interface only) | reports `unavailable` without a checkpoint (`USDE_ND2_CHECKPOINT`); no checkpoint was downloaded (needs the owner's approval); test checks it never downloads |
| `usde discover dynamics`, `usde bench --dynamics`, Dynamics mode on the Discover page | implemented | browser flow above; the benchmark file was produced by `usde bench --dynamics` |
| structure fingerprint (`structure/`, `usde dataset fingerprint`, `GET /api/usde/datasets/{id}/fingerprint`, fingerprint section of `usde dataset profile`, `usde bench --fingerprint`; WP-S1, decision D-21) | implemented | `test_usde_fingerprint.py` (closed forms on ring, periodic lattice, complete graph and star, to 1e-9; hand-counted triads and graphlets; sparse solvers against dense; same record for the same seed and across 1 and 4 BLAS threads; distance properties; refusals and cancellation; API cache and 422 for non-network data; CLI), `test_usde_fingerprint_tails.py`, `test_usde_netlsd.py` (closed-form heat traces; interpolation within 5 % of exact on 3,000 nodes; `netlsd` package backend agrees to 1e-10); `slow` test: 1e5 edges within 300 s; benchmark in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md). Not an engine; D16 (below) uses it |
| generator fitting and ensembles (`structure/generators.py`, `structure/sbm.py`, `structure/ensemble.py`, `usde dataset fit-generators`, `GET /api/usde/datasets/{id}/generator-fits`, `usde bench --generators`; WP-S2, decision D-22) | implemented | `test_usde_generator_fit.py` (recovery of ER, BA, WS, random regular, power-law configuration, 2- and 3-block SBM and directed random at n = 200 with seeds 0–2, and at n = 1000 under marker `slow`; the BA edge-count formula; refusals; each named warning; bootstrap summaries; same fits for the same seed and across 1 and 4 BLAS threads; ensembles; cache, API and CLI), `test_usde_sbm.py` (hand-computed likelihood, refinement, ICL, matching); benchmark in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md). Fits are candidates; D16 stores them as `graph-generator` candidates |
| D16 structure model selection (`discovery/structure/engine.py`, `structure/selection.py`, `structure/abc_rf.py`, `structure/graph_tool_nsbm.py`, `usde discover structure`, job task `structure-selection`, `usde bench --structure`; `graph-generator` candidates; WP-S3, decision D-23) | implemented | `test_usde_structure_engine.py` (band miss rate and binomial threshold; acceptance lists failed patterns; parsimony within 5 %; free parameters; ER told from BA; `no-generator-accepted`; one-block SBM not contested; refusals; cancellation and deadline; same result for the same seed; spec checks; `graph-generator` candidates; job API, stored candidate and simulation; CLI; no synthetic imports; under marker `slow` one small graph per generator), `test_usde_abc_rf.py` (deterministic reference table; cache hit; damaged, altered or pickled cache rebuilt; clear choices; posterior in [0, 1]; `unavailable` without scikit-learn); benchmark in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md) (gate: at least 27 of 30 noise-free cases). The graph-tool nested SBM is an interface only (`unavailable`; graph-tool is not installed) |
| D16 growth-rule discovery (`structure/growth.py`, `structure/growth_gp.py`, `structure/growth_select.py`, `discovery/structure/growth_engine.py`, `usde discover growth`, job task `growth-rule-discovery`, `usde bench --growth`; `growth-rule` candidates; WP-S5, decision D-25) | implemented; gate **failed** | `test_usde_growth.py` (both processes: edge counts, minimum degree, G(n, M) with w = 1, zero, negative and NaN weights, `dist` only when used, determinism, spec round trip, behavioural equivalence and known forms), `test_usde_growth_gp.py` (distribution distances, tree tools, a small w = deg graph recovered, same result for 1 and 2 jobs, variables, cancellation and refusals), `test_usde_growth_engine.py` (result and metadata, same seed, refusals and each named warning, cancellation, candidate validation and simulation, D21 refuses growth rules for time series, job API, CLI, bench helpers, no synthetic imports); gate in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): ER 5 of 5, BA 3 of 5 (needed 4 of 5 each; warning `growth-gate-failed`) |
| D16 Laplacian renormalization group (`structure/lrg.py`, `discovery/structure/lrg_engine.py`, `usde discover laplacian-rg` with `--save-scales`, job task `laplacian-rg`, `usde bench --lrg`, Discover "How does it look across scales?"; WP-S7, decision D-27) | implemented; gate **failed** (one item) | `test_usde_lrg.py` (C = -dS/dlog tau against a numerical derivative; S from 1 to 0; complete-graph closed form; ring and 2D-torus plateaus at d/2 within 10 %; supernodes partition the nodes and the contraction keeps exactly the links between blocks; vertex-transitive graphs do not coarse-grain; same blocks for 1 and 4 BLAS threads and for a permuted node order; verdicts on a grid, BA m = 1 and ER; engine result, determinism, each warning, refusals, cancellation; job API; CLI and saved scales; no synthetic imports; under marker `slow` the gate); gate in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): every invariance class 5 of 5, 2D torus C1 1.030, 3D torus C1 1.856 (needed 1.5 within 10 %; warning `lrg-gate-failed`); `web/e2e/flow-structure.cjs` |
| D17 temporal network inference (`discovery/network/temporal.py`, `usde discover temporal-network`, job engine `D17` task `temporal-network`, `usde bench --temporal`, graph switches in the synthetic factory; WP-S8, decision D-28) | implemented | `test_usde_temporal_network.py` (segment RSS from prefix sums equals a direct fit; the partition finds a known switch on linear data and none without one, and respects min_rows; on switching graph diffusion one switch at t = 0.5 and edge F1 ≥ 0.9 in both segments, none on a steady network; deterministic, same for 1 and 4 BLAS threads; windows mode; warnings, refusals (shared time axis, min_rows, options), cancellation; D15 output unchanged; synthetic switches carry the state over; CLI and job API; no synthetic imports; under marker `temporal_gate` the gate); gate in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): switches and controls 5 of 5 for graph diffusion and Kuramoto at noise 0 and 1 % (needed 4 of 5 each); passed |
| D18 higher-order interaction inference (`discovery/network/higher_order.py`, `usde discover higher-order`, job engine `D18` task `higher-order-network`, `InferredHyperedge`, `usde bench --higher-order`, three-body term `hyper_network_rhs` in the integrator, systems `higher-order-kuramoto` and `simplicial-contagion` with triangles in the synthetic factory; WP-S9, decision D-29) | implemented | `test_usde_higher_order.py` (the three-body term against a loop; the directed support of hand-made linear data recovered exactly and the order test keeps it; on 10-node higher-order Kuramoto every triangle found with edge F1 ≥ 0.9, and `pairwise-suffices` without triangles; directed mode and integral form; deterministic, same for 1 and 4 BLAS threads; warnings, refusals (asymmetric triadic term, too few rows, options), cancellation; D15 unchanged; synthetic triangles, simplicial or not; CLI and job API; no synthetic imports; under marker `higher_order_gate` the gate); gate in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): triangle cases and controls 5 of 5 for both systems at noise 0 and 1 % (needed 4 of 5 each); passed |
| D20 hidden-node inference (`discovery/network/hidden.py`, `usde discover hidden`, job engine `D20` task `hidden-node`, `InferredHiddenSource`, `usde bench --hidden [--jobs]`, extra free columns in D15's `reconstruct`, `SyntheticSpec.hide`/`HideRecipe` in the synthetic factory; WP-S10, decision D-30) | implemented; **gate not passed** | `test_usde_hidden.py` (Holm and the run-permutation orders; the state model recovers a known state; parallel analysis gives 1 source for a shared state and 0 for white residuals, and the revised null finds a second source; on 10-node diffusion with one node left out exactly its neighbours are driven, and with all nodes observed `no-hidden-evidence` and the exact graph; same for 1 and 4 BLAS threads; warnings, refusals (options, too few runs, too short runs, too few rows, other-state coupling), cancellation; D15 unchanged; the hide recipe; CLI and job API; no synthetic imports; under marker `hidden_gate` the gate, the two-hidden-node groups an expected failure); gate in [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md): one hidden node 5, 4, 4, 4 of 5 and controls 5 of 5 in every group, two hidden nodes 0, 0, 1, 2 of 5 (needed 4 of 5 each); not passed |
| capability catalogue D01–D40 | implemented as a list | D11, D12, D14, D15, D16, D17, D18, D20, D21, D22, D24, D27 have status `implemented` (D20 with a failed gate); all others are `proposed` |

## MVP checklist (brief §28, items 1–16)

The brief's §28 is not in this repository. The task text names only items 10–14
("select a compatible model, calibrate it, run an ensemble, compare with observations,
and inspect uncertainty and residuals") and says the MVP needs one licensed empirical
dataset. The wording of items 1–9, 15 and 16 is therefore **unknown**; they are listed
as unknown rather than guessed. The components above cover import, profiling,
symbolic regression, system identification, candidate models, reports and the web
interface, which are likely among them, but that mapping is not confirmed.

| item | text (from the task) | state | evidence or reason |
|---|---|---|---|
| 1–9 | unknown (brief §28 not available) | unknown | wording not available; see the components table |
| 10 | select a compatible model | done | D21 (`test_usde_compatibility.py`); `usde discover compatibility` |
| 11 | calibrate it | done | D22 (`test_usde_calibration_*.py`); known network, mean-field and graph-family approaches |
| 12 | run an ensemble | done | D22 simulates R seeded `unde.ensemble` realisations at the estimate for the predictive band (`test_usde_calibration_network.py`) |
| 13 | compare with observations | done | held-out forecast error and band coverage in every D22 result; D27 arena (`test_usde_arena.py`, `flow-arena.cjs`) |
| 14 | inspect uncertainty and residuals | done | profile intervals, identifiability report and predictive band; residual diagnostics on the fitting block (`test_usde_calibration_engine.py`) |
| 15–16 | unknown (brief §28 not available) | unknown | wording not available |
| empirical dataset (number unknown) | one appropriately licensed real dataset | done | CDC weekly COVID-19 cases, Washington State (public domain); [EMPIRICAL_DEMO.md](EMPIRICAL_DEMO.md) |

## Empirical demonstration

**A fit to one empirical dataset is not empirical validation.** `usde demo empirical`
runs D11, D12, D22 and the arena on one COVID-19 wave from CDC's weekly case counts for
Washington State (public domain; [data/empirical/README.md](https://github.com/ekuelkpodar/Network-Dynamics-Engine/blob/main/data/empirical/README.md)).
The full output is [EMPIRICAL_DEMO.md](EMPIRICAL_DEMO.md). In short, as that run reports:

* D11 and D12 refuse the wave: it has fewer weekly rows than they require. On the full
  multi-wave series they run, but the recommended equations are trivial and the engines
  warn (see the report).
* D22 fits Kermack–McKendrick SIR to incidence with a fitted reporting fraction; only the
  product N × rho is determined, and the profiles of beta and gamma are flagged flat
  (`non-identifiable`), so their values are not interpretable.
* The arena ranks the SIR model alone; D11 and D12 are listed as failed for the same
  reason.

| component | status | evidence |
|---|---|---|
| empirical demonstration (`benchmarks/empirical.py`, `usde demo empirical`) | implemented | `test_usde_empirical.py` (window, file hash check); report generated by the command |

## Benchmarks

See [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md), generated by `usde bench`.
Failures are listed there with the rest.

## Known limitations

* The names of capability IDs other than those given in the task were assigned in
  this work (USDE decision D-3) and await confirmation.
* D12 on Kermack–McKendrick SIR over the reference window (t_end 120): the validation
  block lies in the settled tail, where a constant fits within the noise; D12 raises
  `uninformative-validation` and does not recover the structure. On the epidemic phase
  (t_end 60) it does; both are rows of the benchmark.
* D12 at 1 % noise does not recover Lorenz-63 or Lorenz-96 exactly, and Van der Pol needs
  degree 3 (not the default 2); see the benchmark.
* Network reconstruction from one trajectory of a linear network (diffusion) is not
  identifiable; D15 warns `non-identifiable`, and the benchmark uses several runs from
  independent starts (see [NETWORK_DISCOVERY.md](NETWORK_DISCOVERY.md)).
* D14 with per-node constants assumes the node order of the time series; simulating
  such a candidate through the API with a graph dataset in UNDE's order can mismatch them.
* D22: profile intervals of stochastic models (PM-003, PM-005) are optimistic and need not
  contain the true values, because the mean of seeded realisations is fitted; graph-family
  fits are slow and conditional on the family; the early-epidemic identifiability demo uses
  a window up to 1 % infected (see [AUTOUNDE.md](AUTOUNDE.md)). In the D24 benchmark its
  95 % intervals covered β in 10 and γ in 15 of 100 datasets; D24 is the route to
  intervals that include the variability between realisations.
* D24: calibration was checked in one setting only (PM-003 on a known 500-node BA graph,
  Poisson prevalence, one prior). NPE failed that check for β (intervals too narrow) and
  was not re-tuned; ABC-SMC was checked on 20 datasets only and costs about 30,000
  simulations per dataset. Observation parameters are held fixed, not inferred. Posteriors
  depend on the prior and the summaries, both recorded in each result.
* D22 demos simulate with `unde.ensemble` on an Erdős–Rényi graph, because the synthetic
  factory simulates SIR only on a complete graph.
* The arena ranks on one dataset and one split; its result is a comparison on that
  dataset, not evidence that the winning model is the mechanism.
* Structure fingerprint: 4-node graphlets are skipped (not sampled) above a work budget,
  which excludes hub-dominated graphs from about 5,000 nodes (BA, m = 5). Directed 4-node
  motifs are not computed. Above 2,000 nodes the NetLSD trace is interpolated (3.1 % from
  exact on the tested graph). Weighted graphs are fingerprinted by their topology only
  (warning `weights-ignored`).
* UNDE's `power_law_configuration` generator can hang: its rejection sampler
  (`configuration_simple`) does not finish on some degree draws (n = 200, gamma = 2.5,
  k_min = 2, seed 0). It is unchanged (owner's decision); USDE fits and simulates its own
  edge-switching version, `power_law_configuration_es` (decision D-22).
* Generator fitting: SBM fits cost seconds per K, and the bootstrap refits search K only
  within 1 of the fit. Watts–Strogatz p is calibrated by simulation around a start value.
  No degree-corrected SBM; the nested SBM (graph-tool) is an interface only.
* D16 compares only the seven WP-S2 generators: a graph from any other process is matched
  to the closest of them, or to none. The binomial acceptance count treats correlated
  patterns as independent, so the true generator is sometimes rejected (2 of 30 noise-free
  cases in the benchmark). Moving 5 % of edges breaks the random-regular and power-law
  fits (a regular graph is no longer regular), and those cases end with no generator
  accepted. A run at 500 nodes takes 1–20 minutes, mostly fingerprinting ensemble members
  and the SBM fit on heavy-tailed graphs.
* D16 growth-rule discovery failed its gate on BA graphs (3 of 5): on two graphs the GP
  returned rules closer to deg^0.9 than to linear attachment, though within 0.05 total
  variation of w = deg. A static graph does not show arrival order, so rules are
  hypotheses; a run at 500 nodes takes 2–4 minutes with 4 jobs, and graphs above 5,000
  nodes are refused. Watts–Strogatz and SBM graphs end with no rule accepted.
* The ABC second opinion of D16 depends on its priors. It prefers Watts–Strogatz for
  connected Erdős–Rényi graphs, because Watts–Strogatz with p near 1 is a connected
  random graph, and its posterior probability is overconfident there (see D-23 and the
  benchmark). It never changes the recommendation.
* Documents to network: edges are co-occurrences within a window of sentences, not
  relations; entities are merged by normalised string only (no coreference); there is no
  OCR (scanned pages give `scanned-pdf`); the `capitalised` entity source is a heuristic.
  spaCy entities need a trained pipeline, which is not installed here.
* Task 4 fixes the coupling constant to 1 (warning `non-identifiable`) and was checked on
  graph diffusion and Kuramoto at n = 12–15 with several runs only.
* `gnn-sr` recovered diffusive coupling but not Kuramoto's sin; it is a proposal for the
  D14 library, never a result by itself, and is limited to one state per node.
* Laplacian RG: exact spectrum only (graphs above 5,000 nodes are refused); the block rule
  and the halving step are this implementation's choices (D-27), and vertex-transitive graphs
  (rings, tori) never coarse-grain. The specific heat of an 11^3 torus is 1.86, not d/2 = 1.5,
  so C1 is a description, not a dimension. The verdict thresholds were set on five
  calibration classes; other classes are untested.
* D17 needs the dynamics form, takes the network as piecewise constant with switches shared by
  all runs (one block of resolution), and was tested on 20-node Erdős–Rényi graphs with one or
  two switches to an independent graph; small partial changes of a network are untested. Its
  noise model is Gaussian with an AR(1) correction (D-28).
* D18 needs the dynamics form with its three-body term, represents orders 2 and 3 only, and
  was tested on 15- and 25-node Erdős–Rényi graphs with 8 random triangles; it needs many
  rows (the contagion gate used 120 short runs), and a pairwise edge inside a found triangle
  may be a shadow of it (D-29).
* D20 needs the dynamics form and hidden nodes acting through the same coupling term; it found
  single hidden nodes (4-5 of 5 seeds) without false sources on controls on 20-node
  Erdős–Rényi graphs, but **failed its gate for two hidden nodes** (0-2 of 5: merged into one
  source or driven nodes mixed); its joint refit can drop true edges into driven nodes along
  with proxies, and a `local` source may be a hidden state of a node (D-30).
* Phases 1–2 were rebuilt from the written specification because the original patch
  was not available (USDE decision D-1).

## Test runs

| after | `uv run pytest tests/usde` | `uv run pytest tests/unit -k api -m "not slow"` |
|---|---|---|
| before USDE | no `tests/usde` | 886 passed, 487 deselected |
| WP0 (Phases 1–2) | 145 passed | 886 passed, 487 deselected |
| WP1 (reference systems, synthetic data) | 164 passed | 886 passed, 487 deselected |
| WP2 (candidate models) | 172 passed | 886 passed, 487 deselected |
| WP3 (derivatives, D12) | 216 passed | 886 passed, 487 deselected |
| WP5 (PySR) | 216 passed, 2 skipped (marker `pysr`); `-m pysr`: 2 passed | not re-run (no UNDE change) |
| WP6 (D14, D15) | 242 passed, 2 skipped (`pysr`) | 886 passed, 487 deselected |
| WP4 (observation, D21, D22, D27 arena) | 289 passed, 2 skipped (`pysr`) | 886 passed, 487 deselected |
| WP8 (empirical) and WP9 (docs) | 292 passed, 2 skipped (`pysr`) (`--collect-only`: 294 tests) | 886 passed, 487 deselected |
| WP-S1 (structure fingerprint) | 340 passed, 2 skipped (`pysr`); `-m slow` fingerprint tests: 2 passed (1e5 edges under 300 s) | 886 passed, 487 deselected |
| WP-S2 (generator fitting) | 381 passed, 2 skipped (`pysr`), slow deselected; the 24 n = 1000 recovery tests ran in the full suite | 886 passed, 487 deselected |
| WP-S3 (D16 structure model selection) | 404 passed, 2 skipped (`pysr`), slow deselected; `-m slow` D16 tests: 6 passed | 886 passed, 487 deselected |
| WP-S4 (D24 simulation-based inference, D21/D27 extensions) | 441 passed, 2 skipped (`pysr`), slow deselected; the D24 gate (marker `sbi_gate`) was run as `usde bench --sbi` | 886 passed, 487 deselected |
| WP-S5 (D16 growth-rule discovery) | 463 passed, 2 skipped (`pysr`), slow deselected; the gate (marker `growth_gate`) was run as `usde bench --growth` | 886 passed, 487 deselected |
| WP-S6 (documents, Task 4, gnn-sr, Discover) | 482 passed, 2 skipped (`pysr`), 39 slow deselected; e2e gate: `flow-documents.cjs` and `flow-structure.cjs` (with the growth-rule steps) passed in Chromium against `unde serve` | 886 passed, 487 deselected |
| WP-S7 (D16 Laplacian renormalization group) | `test_usde_lrg.py`: 22 passed, slow deselected; its two slow tests ran in the full suite (3D plateau passed; the gate test is an expected failure on the 3D torus, D-27); the gate was run as `usde bench --lrg`; e2e: `flow-structure.cjs` (with the across-scales steps) passed in Chromium against `unde serve`. No separate not-slow `tests/usde` count was taken; see the full suite below | 886 passed, 487 deselected |
| WP-S8 (D17 temporal network inference) | `test_usde_temporal_network.py`: 17 passed, 1 skipped (the opt-in `temporal_gate` test); the gate was run as `usde bench --temporal` (passed, D-28). Not-slow `tests/usde` at e129b28: 520 passed, 1 failed, 2 skipped, 42 deselected; the failure was the API test's pinned engine list, which lacked D17 (fixed in bb45ae2; `test_usde_api.py` then 6 passed) | 886 passed, 487 deselected |
| WP-S9 (D18 higher-order interaction inference) | `test_usde_higher_order.py`: 15 passed, 1 skipped (the opt-in `higher_order_gate` test); the gate was run as `usde bench --higher-order` (passed, D-29). Not-slow `tests/usde` at fc8604b: 536 passed, 2 skipped, 43 deselected | 886 passed, 487 deselected |
| WP-S10 (D20 hidden-node inference) | `test_usde_hidden.py`: 15 passed, 1 skipped (the opt-in `hidden_gate` test); the gate was run as `usde bench --hidden --jobs 4` (not passed, D-30). Not-slow `tests/usde` at the documentation commit: 551 passed, 2 skipped, 44 deselected | 886 passed, 487 deselected |

WP-S1 full suite, at commit 19b01d3 (`uv run pytest`, slow tests included, OpenBLAS one thread): **3814 passed, 2 skipped (PySR), 0 failed** in 1 h 38 min.

WP-S2 full suite, at commit cc5d704 (`uv run pytest`, slow tests included, OpenBLAS one thread): **3885 passed, 2 skipped (PySR), 0 failed** in 1 h 52 min.

WP-S9 full suite, at commit 64d4489 (`uv run pytest`, slow tests included, OpenBLAS one thread): **4047 passed, 7 skipped, 1 xfailed, 0 failed** in 1 h 53 min. The xfail is the LRG gate test (D-27). The skips were not itemised in this run's quiet output; there is one more than in WP-S8, consistent with the new opt-in D18 gate test.

WP-S10 full suite, at commit 1b48a8c (`uv run pytest`, slow tests included, OpenBLAS one thread): **4062 passed, 8 skipped, 1 xfailed, 0 failed** in 2 h 8 min. The xfail is the LRG gate test (D-27); the one more skip than WP-S9 is the new opt-in D20 gate test (`hidden_gate`), whose recorded result is in D-30.

WP-S8 full suite, at commit e129b28 (`uv run pytest`, slow tests included, OpenBLAS one thread): **4031 passed, 6 skipped, 1 xfailed, 1 failed** in 1 h 34 min. The xfail is the LRG gate test (D-27). The failure was `test_usde_api_meta_still_served_and_usde_mounted`, whose pinned list of implemented engines lacked D17; the pin was updated in bb45ae2 and `test_usde_api.py` re-run on its own (6 passed), not the whole suite. The D17 gate was checked by `usde bench --temporal` at commit f2fe5eb: all 8 gated groups 5 of 5, so the gate passed.

WP-S7 full suite, at commit f6bfd60 (`uv run pytest`, slow tests included, OpenBLAS one thread): **4012 passed, 5 skipped, 1 xfailed, 2 failed** in 1 h 31 min. The xfail is the LRG gate test (3D-torus specific heat 1.86, not 1.5; D-27). The two failures were `test_usde_structure_job_api_and_candidate` and `test_usde_structure_cli`: their BA test graph came from igraph's unseeded generator, and about 1 draw in 12 gives no recommendation (not a WP-S7 change; both pass at 224ee0f and at f6bfd60 on other draws). The graph is now seeded; after the fix `test_usde_structure_engine.py` was re-run on its own (24 passed, 1 skipped: the opt-in `structure_gate` test), not the whole suite. The LRG gate was checked by `usde bench --lrg` at commit 46c51a3: every invariance class 5 of 5, 2D torus 1.030 (pass), 3D torus 1.856 (fail), so the gate failed.

WP-S6 full suite, at commit 224ee0f (`uv run pytest`, slow tests included, OpenBLAS one thread): **3992 passed, 5 skipped, 0 failed** in 1 h 29 min. The skips are the 2 PySR tests and the three opt-in benchmark-gate tests. The Task 4 check was run as `usde bench --task4` at commit 04b420c (passed). The e2e gate (`flow-documents.cjs`, `flow-structure.cjs`) passed; the other browser flows passed too, `flow-results.cjs` and `flow-catalogue.cjs` against an empty data folder as their headers require.

WP-S5 full suite, at commit deb7e96 (`uv run pytest`, slow tests included, OpenBLAS one thread): **3973 passed, 5 skipped, 0 failed** in 1 h 21 min. The skips are the 2 PySR tests and the three opt-in benchmark-gate tests (markers `structure_gate`, `sbi_gate` and `growth_gate`). The growth-rule gate was checked by `usde bench --growth` at commit a765c27 (the growth code is unchanged since, apart from the `growth-gate-failed` warning): ER 5 of 5, BA 3 of 5, gate failed.

WP-S4 full suite, at commit b9453a8 (`uv run pytest`, slow tests included, OpenBLAS one thread): **3951 passed, 4 skipped, 0 failed** in 1 h 28 min. The skips are the 2 PySR tests and the two opt-in benchmark-gate tests (markers `structure_gate` and `sbi_gate`). The D24 gate was checked by `usde bench --sbi` at commit 0697c3b (the D24 code is unchanged since, apart from the NPE warning text): ABC rejection passed, NPE failed for beta.

WP-S3 full suite, at commit 6b2b2ad (`uv run pytest`, slow tests included, OpenBLAS one thread): **3914 passed, 3 skipped, 0 failed** in 1 h 43 min. The skips are the 2 PySR tests and the D16 benchmark-gate test (marker `structure_gate`, opt-in). The gate itself was checked by `usde bench --structure` at the same commit: 28 of 30.

Full suite, run once at commit 952cabe (`pytest tests`, OpenBLAS one thread): **3766 passed, 2 skipped, 0 failed** in 1 h 49 min; the 2 skips are the PySR tests (`-m pysr`). `main` (35c52b4) collects 3474 tests, this branch 3768.

The two tests the brief lists as known UNDE failures (`test_batch11_evolution.py::test_attractor_matches_integration_of_eq_2`, `test_batch15_evolution2.py::test_grammar_coherence_appears_near_3_5_n_sentences_as_in_fig_2`) **passed** in this run, and they also pass on `main` (35c52b4) in this container. Their state is therefore unchanged by this branch, which touches neither them nor the code they exercise (outside `usde` it changes only `src/unde/api/app.py`, to mount the router, and `tests/conftest.py`, D-082). Whether they fail elsewhere probably depends on the platform; they were not fixed or hidden here.
