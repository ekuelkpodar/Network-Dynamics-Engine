# USDE decisions

Decisions of the USDE discovery layer, numbered `D-n` within USDE (independent of the
UNDE decision log in [DECISIONS.md](DECISIONS.md), which continues from D-080 and is
only extended when USDE touches UNDE). Each entry gives the alternatives considered and
the reason for the choice.

## D-1 Phases 1–2 were rebuilt from the written specification (Case B)

The patch `usde-phase0-2.patch` with the first implementation of Phases 1–2 was not
available in this environment (searched the repository, the home directories and
`/tmp`). Phases 1–2 were therefore built from the written specification (Appendix A of
the task), with the module layout it names.

* Alternatives: wait for the patch; build Phase 3 on top of nothing.
* Reason: the specification is detailed enough to build from; waiting would block
  every later work package. Differences from the lost patch cannot be known; the test
  suite in `tests/usde/` is the definition of the behaviour that exists now.

## D-2 USDE lives in the same distribution, in its own package

`src/usde` is a second package of the `unde` distribution, with its own console
script `usde`. Heavy dependencies are extras: `symbolic` (SymPy, scikit-learn,
gplearn), `pysr`, `io` (pyarrow) and `usde` (everything a USDE user normally needs);
later work packages add their own extras in the same way. The core `usde` modules import only
UNDE's own dependencies, and `unde.api.create_app` mounts `/api/usde` inside
`try/except ImportError`, so an UNDE-only installation works unchanged.

* Alternatives: a separate distribution; adding the dependencies to UNDE.
* Reason: one repository and one version; no extra weight for users who only simulate.

## D-3 Capability catalogue D01–D40: names assigned here

The task names some capability IDs (D11 symbolic regression, D12 system
identification, D14 network dynamics discovery, D15 network reconstruction, D21
compatibility, D22 calibration) but the full list of 40 from the original design was
not available. The remaining names were assigned here, grouped into ten packages
(statistics, equations, dynamics, networks, calibration-and-inference,
model-selection, extremes, learning, synthetic-data, knowledge). They are capability
labels; a label says nothing about whether the capability is built, which is what the
`status` field is for.

* Alternatives: leave the unknown IDs unnamed.
* Reason: the API and the CLI list all 40; unnamed rows would be useless to a user.
  **Open question for the owner:** confirm or replace the names of the IDs not given
  in the task.

## D-4 Equations are expression trees, never code

Every equation is a validated tree of `Var`, `Const`, `Unary` and `Binary` nodes from
a fixed list of operations, with limits on size and depth. Text is parsed with a
whitelist walk over Python's `ast` (no `eval`, `exec`, `sympify` or `lambdify`), and
evaluated by a NumPy interpreter. SymPy is used only to build expressions node by node
for display and structural comparison in benchmarks.

* Alternatives: SymPy parsing; compiling to Python.
* Reason: discovered equations and uploaded files are untrusted; a tree interpreter
  has no path to code execution.

## D-5 Jobs run in spawned processes with limits

Each discovery job runs in its own process started with `spawn`, with an address-space
limit (4 GB by default), a wall-time limit plus a 10 s grace period after which the
process is killed, cooperative cancellation through a shared flag, and at most two
jobs at once.

* Alternatives: threads in the server; a task queue service.
* Reason: a runaway search must not take the web service down; no extra service to
  run.

## D-6 Results are hashed and checked on read

`result.json` is written atomically, its SHA-256 recorded in the experiment, and the
hash checked every time the result is read (API, CLI, reports). Dataset blobs are
stored under their SHA-256 and re-hashed on load.

* Alternatives: trust files on disk.
* Reason: reports must not silently present results that were edited after the run.

## D-7 Logistic growth is a USDE reference system, not UNDE's Bass model with p = 0

The task suggested reusing UNDE's Bass model (PM-024) with p = 0 for logistic growth
if its bounds allow. They do (p ≥ 0), but UNDE starts Bass at F(0) = 0 with no way to
set another start, and with p = 0 the solution stays at 0.

* Alternatives: change UNDE's Bass model to accept a start (changes a verified model).
* Reason: UNDE models are not changed by USDE; the logistic system is written as a
  USDE reference system and tested against its closed form.

## D-8 Full trajectories of UNDE models that record only summaries

UNDE's Lorenz-96 (PM-275) records site summaries, and its Kuramoto model (PM-058)
records phases only at the end of a run. Discovery needs every state over time.
Lorenz-96 is integrated with UNDE's own tendency function; Kuramoto is run as
consecutive UNDE runs, each starting from the previous end state, with the natural
frequencies given explicitly.

* Alternatives: add per-step recording to UNDE (changes UNDE); write the equations
  again in USDE only (no longer tests against UNDE's code).
* Reason: reuses UNDE's code unchanged. The Kuramoto construction is checked against
  an independent USDE network-ode integration (agreement better than 1e-6).

## D-9 Synthetic ground truth lives outside the dataset store

The manifest with the true equations and parameters is written to
`<data root>/synthetic/manifests/`, not to the dataset's metadata, so that nothing
that loads a dataset can see it. Network graphs are stored as a separate, visible
dataset because they are an input in the known-network tasks.

* Alternatives: a hidden field in the dataset record.
* Reason: a separate directory makes "engines never read it" checkable by a test.

## D-10 Candidate parameters are named variables; no promotion code

A D11 equation stored as a candidate has its free constants replaced by named
parameters (`c0, c1, ...`) with their fitted values and intervals, so a candidate
can be simulated with other values or refitted (WP4). `evidence_status` is a
literal type that accepts only `candidate`.

* Alternatives: keep constants inline; allow a status such as "promoted".
* Reason: named parameters are what calibration needs. Promotion to a UNDE model is
  a manual process through UNDE's registry and verification (docs/CANDIDATE_MODELS.md);
  a status field that could say otherwise would invite automatic promotion.

## D-11 D11 does not warn about residual patterns of an exact fit

When the recommendation's validation RMSE is at most 1e-9 × sd(target), the
autocorrelation and heteroscedasticity warnings are not raised (found in the browser
test: noise-free quadratic data produced a heteroscedasticity warning about residuals
of order 1e-15).

## D-12 D12: support refinement next to thresholded least squares

For each state D12 adds best-subset supports (exhaustive while a subset size has at
most 3000 subsets, greedy beyond) to the supports from the STLSQ threshold path, and
ranks all of them together by forward simulation of the validation block. Both
backends use a ridge of 1e-6.

* Alternatives: STLSQ alone with a validated threshold; PySINDy's default ridge 0.05.
* Reason: SIR has S + I + R = 1, so a polynomial library with a constant is exactly
  collinear and single-threshold STLSQ kept wrong terms; the default ridge 0.05 lost
  Lotka–Volterra terms in testing.

## D-13 The recommendation rule has an absolute slack

D12 recommends the Pareto-front system with the fewest active terms whose validation
error is at most (1 + 0.1) × best + 0.005.

* Alternatives: relative tolerance only (as D11).
* Reason: on noise-free Lorenz-63 the best error is near zero, and a relative
  tolerance alone then picked an over-fitted system.

## D-14 Benchmark data windows are stated, not tuned silently

The dynamics benchmark runs every system over its reference window with the default
D12 configuration. Any other setting (degree 3 for Van der Pol, the epidemic phase
t_end 60 for SIR) is a separate row with the setting in its `config` column, so the
default-configuration results stay visible, failures included.

## D-15 No Optuna: stochastic calibration uses seeded random search

D22 calibrates stochastic models by seeded quasi-random search followed by a local
Nelder–Mead refinement on a common-random-numbers objective. The TPE sampler of
Optuna was considered and **not added**, by the owner's choice: Optuna (MIT) depends
on tqdm (MPL-2.0 and MIT, file-level copyleft), and rule 0.9 asks before such a
dependency.

* Alternatives: Optuna's TPE as an optional extra.
* Reason: the owner chose the option without a new dependency.

## D-16 Research tracks: all pending

The hybrid-model, grid foundation-model, network-dynamics foundation-model and
research-agent tracks are defined in [USDE_ROADMAP.md](USDE_ROADMAP.md) with a
question, pilot, metric against a named baseline and compute cap. No track has
started; each go/no-go decision will be a new entry here.

* Alternatives: build them as work packages now.
* Reason: none has evidence yet that it beats a simpler baseline, and two need
  downloads or compute that require the owner's approval.

## D-17 Network discovery uses several trajectories; inferred edges are a separate record

D14 and D15 accept several stacked runs (option `trajectory_column`), and the network
benchmark uses several runs from independent starts on the same graph. Inferred edges
are `InferredEdge` records with evidence status `inferred` (a literal type), method,
score and assumptions, kept in the result and never written into a graph dataset.

* Alternatives: one long trajectory; writing inferred edges into a graph dataset.
* Reason: on one trajectory of graph diffusion the coupling columns were singular even
  with exact derivatives; and an inferred edge must never be mistaken for an observed one.

## D-18 Engines read data only under the experiment store's root

`RunContext` carries `data_root`, set by the experiment store from its own location.
D14, D21 and D22 read datasets and graphs only there. The option `data_root`, which the
calibration engine accepted, is still accepted for direct calls, but a value that
resolves to another directory is refused.

* Alternatives: keep the option free; drop it entirely.
* Reason: a free option let an HTTP caller point an engine at any directory on the
  server; dropping it would break direct library calls that pass the same root.

## D-19 The arena ranks by one metric, with no composite score

D27 fits every contestant on the same blocked split (the first share of the distinct
times) and ranks them by the RMSE of the target on the held-out block. Contestants
within 5 % of the best are marked tied and the result warns `not-distinguishable`.
Contestants that fail or give no finite held-out prediction are listed with their error
and are not ranked. Number of parameters and fitting-block RMSE are shown, not scored.

* Alternatives: an information criterion; a weighted score of error, complexity and
  stability; random or rolling splits.
* Reason: contestants differ in kind (a formula in time, an ODE, a stochastic network
  model), so likelihood-based criteria are not comparable between them, and a weighted
  score hides its weights; a blocked split is the forecast question asked of epidemic
  data. Rolling splits are a possible later addition.

## D-20 Empirical demonstration: one CDC wave, nominal population

The owner chose CDC weekly COVID-19 cases for one state (public domain). The demonstration
uses Washington State and the Omicron wave, weeks ending 2021-12-08 to 2022-03-30. The
window was chosen after looking at the series: from the last low week before the rise to
the trough after it. The SIR fits use a nominal population N = 10 000 000 with the
reporting fraction rho fitted: with incidence observed through rho, N and rho enter only
as the product N × rho, which the report states. One weekly wave has 17 rows, fewer than
D11 (20) and D12 (30) need; they are also run on the full 173-week series, labelled as such.

* Alternatives: the state's census population (the Census Bureau pages could not be read
  from this sandbox, and N would still be confounded with rho and prior immunity); daily
  data (this dataset is weekly); lowering D11/D12's minimum rows.
* Reason: report only what the data determine, without an external number that could not
  be checked; keep the engines' own refusal rules.

## D-21 Structure fingerprint (WP-S1)

`usde.structure.compute_fingerprint` turns a `StaticGraph` into a versioned
`StructureFingerprint` (`FINGERPRINT_VERSION = 1`, `usde/schemas.py`). It is a set of
tested patterns, not a model: nothing is added to UNDE's registry, and capability D16 stays
`proposed` until structure model selection (WP-S3) exists. Choices:

* **Degree tail.** The power law is fitted by `unde.extremes.tails` (Clauset, Shalizi and
  Newman 2009: discrete MLE, KS-chosen `xmin`, bootstrap goodness of fit with `n_boot`
  samples) and compared with lognormal and exponential by Vuong's test, unchanged. The
  **truncated power law** `k^-alpha e^-lambda k` is not in UNDE; it is fitted in USDE
  (`usde/structure/tails.py`), discrete only. Its normaliser is a direct sum up to
  `ceil(40/lambda)` terms (at most 1e4) plus an integral over `u = log x` for the rest
  (agreement with a 3e7-term sum to 1e-6 relative, tested). Being nested, it is compared by
  `p = erfc(sqrt(|R|))` (Appendix C of the paper); an optimiser result worse than the power
  law is clamped to `lambda = 0, R = 0`. The verdict follows a stated rule (recorded in each
  record) and is never drawn from a log-log slope.
* **Nulls.** Degree-preserving rewiring (igraph `rewire`, 10 × m swaps, simple graphs; in-
  and out-degrees kept for directed graphs), 20 by default, seeds spawned from
  `numpy.random.SeedSequence(seed)`. The same nulls give the Z-scores, the significance
  profile `Z/|Z|` (Milo et al. 2004) and the rich-club ratio `rho = phi/phi_null`
  (Colizza et al. 2006) at the 50th–99th degree percentiles. A Z-score whose null standard
  deviation is 0 is `null`, not infinite. Fewer than 2 nulls: `cannot_assess`.
* **Subgraphs.** Directed graphs: the 13 connected triad classes. Undirected: open triads
  and triangles (exact), and the 6 connected 4-node graphlets only when the estimated work
  `sum C(k,3) + sum_edges (k_u - 1)(k_v - 1)` is at most `graphlet_budget = 2e7`.
  Measured here: Barabási–Albert (BA) with 2,000 nodes and m = 5, 7.1e6 work, 2.3 s per count;
  BA with 5,000 nodes, 2.5e7, 9.9 s; Erdős–Rényi (ER) with 1e5 edges, 1.3e7, 3.1 s; BA with
  20,000 nodes, 1.5e8, 74 s. With 21 counts per fingerprint, the last would take about
  26 minutes. Above the budget the graphlets are `not_run`, with the numbers, rather than
  sampled. Directed 4-node motifs are not computed.
* **NetLSD** (Tsitsulin et al., KDD 2018, read in the paper): the normalized Laplacian,
  `h_t = sum exp(-t lambda_j)`, 250 times log-spaced in [1e-2, 1e2]. Exact eigenvalues are
  used up to 2,000 nodes. Above that, 150 eigenvalues are taken from each end (ARPACK, fixed
  start vector), with the interior linearly interpolated (Sec. 4.2). Zero eigenvalues are set
  from the component count. On a 3,000-node BA graph the interpolated trace is within 3.1 %
  of the exact one (the test allows 5 %). Two normalisation notes:
  * The empty graph's trace is `n`, since all its eigenvalues are 0, so the empty
    normalisation is `h/n`. The extracted paper text was garbled at that formula.
  * The complete-graph normalisation keeps the paper's `1 + (n-1) e^-t`, although the exact
    nonzero eigenvalue of `K_n` is `n/(n-1)`. The tests check the exact eigenvalues
    separately.

  The `netlsd` package (MIT, optional extra `structure`) is a second backend on request.
  It agrees with the builtin to 1e-10 in the test. It is not seeded (ARPACK without
  `v0`), so it is not the default.
* **Spectral solvers.** Dense below 1,500 nodes. Above that, the adjacency spectrum uses
  ARPACK with a fixed start vector, and the algebraic connectivity uses LOBPCG orthogonal to
  the constant vector, with a Jacobi preconditioner, a fixed start block and a residual
  check (`null` plus `cannot_assess` if the check fails). Shift-invert ARPACK was tried
  first and dropped: its sparse LU took 794 s on a BA graph with 1e5 edges, against 2.4 s for
  LOBPCG. Both sparse solvers match the dense ones in a test (relative 1e-9 and 1e-7).
* **Paths.** BFS on the largest component from 500 seeded sources (exact when the
  component is smaller). The largest distance found is reported as a diameter lower bound.
* **Distance.** `fingerprint_distance` is the root mean square of
  `w_k (a_k - b_k) / s_k` over the named scalar patterns (`pattern_vector`) that both
  records and the spread define. `ensemble_spread` is the per-pattern standard deviation
  over an ensemble, floored at `0.01 × max(1, |mean|)`. Without the floor, a pattern that
  is constant over a fixed-size ensemble, such as the mean degree, turned a 1 % difference
  into a distance of 3e7 (seen in development).
* **Determinism.** Every random step takes `seed`. Integers are equal and floats agree to
  relative 1e-9 across runs and across 1 and 4 BLAS threads (tested in subprocesses).
* **Time.** With defaults and one BLAS thread, graphs with about 1e5 edges took the following
  in the benchmark (seeds 0–2, [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md)):
  * BA with 20,000 nodes and m = 5: 71–86 s, mostly the heat trace (49–61 s); the 4-node
    graphlets are over budget.
  * ER with mean degree 10: 120–141 s, of which the nulls with graphlets take 63–71 s and the
    heat trace 53–62 s.

  The stated limit, checked by a `slow` test, is **300 s for 1e5 edges**.
* **Cache.** `GET /api/usde/datasets/{id}/fingerprint` and `usde dataset fingerprint` store
  results under `<data root>/fingerprints/<dataset version>-<settings hash>.json`. The hash
  includes `FINGERPRINT_VERSION`. A file that does not validate is recomputed.

* Alternatives: sampled graphlet counts (for example ORCA or random walks); the `netlsd`
  package as the default; configuration-model nulls with multi-edges; Hill or
  log-binned slope estimators for tails.
* Reason: exact counts within a stated budget, a seeded and deterministic spectrum, and a
  null that keeps the graph simple are reproducible and checkable against closed forms. A
  slope is not evidence of a power law.

## D-22 Generator fitting and ensembles (WP-S2)

`usde.structure.generators.fit_generator` estimates the arguments of one graph generator
from an observed graph. `usde.structure.ensemble.generator_ensemble` simulates graphs from
the fit and compares their fingerprints (D-21) with the observed one. A fit is a candidate
(`evidence_status = "candidate"`): nothing is added to UNDE, and D16 stays `proposed`
until model selection (WP-S3). Choices:

* **Estimators.** A closed form is used wherever the generator has one:
  * Erdős–Rényi: mean degree 2m/n. The generator is G(n, m), so this is exact.
  * Barabási–Albert: igraph's `Barabasi(n, m)` has exactly m(n − m) + m(m − 1)/2 edges
    (tested), so m solves that equation. A graph with no integer solution gets warning
    `not-exact`.
  * Random regular: the common degree. Unequal degrees make the fit not applicable.
  * Directed random: m/n.
  * Power-law configuration: k_min is the minimum degree, and gamma is the discrete maximum
    likelihood estimate with xmin = k_min.
* **Watts–Strogatz p.** igraph rewires each edge *endpoint* with probability p. A ring
  triangle therefore survives with probability about (1 − p)^6, not the (1 − p)^3 of
  Barrat and Weigt (2000), whose model rewires one end. With the exponent 3 the estimate
  was 0.22 for a true p of 0.1, which is how this was noticed. The start value
  p0 = 1 − (C/C0)^(1/6) is refined by simulation calibration: the mean transitivity of 6
  seeded graphs at each of 11 values of p within p0 ± 0.1 is interpolated at the observed
  transitivity.
* **Stochastic block model** (`usde/structure/sbm.py`):
  * Bernoulli likelihood with hard labels.
  * The start is a seeded k-means (`scipy.cluster.vq.kmeans2`) of the K leading adjacency
    eigenvectors, taken by largest magnitude so disassortative blocks are seen too.
  * Greedy single-node moves follow, in node order, until a sweep changes nothing.
  * K is chosen by ICL (Daudin, Picard and Robin 2008), searched upward from 1. The search
    stops after two successive drops or at K = 8.
  * No scikit-learn, so the fit is part of core.
* **Power-law configuration is a USDE generator.** UNDE's `power_law_configuration` uses
  igraph's rejection sampler `configuration_simple`. It does not finish on some draws:
  n = 200, gamma = 2.5 with k_min = 2 at seed 0, and with k_min = 1 at seed 1. On the
  owner's decision, UNDE is unchanged. USDE's `power_law_configuration_es` draws degrees
  in the same way, redraws non-graphical sequences (Erdős–Gallai, at most 100 times) and
  wires them with igraph's `edge_switching_simple`, which always terminates. Its graphs
  therefore differ from UNDE's for the same seed.
* **Uncertainty.** The parametric bootstrap uses 30 graphs by default, simulated from the
  fit with seeds from `SeedSequence([seed, generator index])` and refitted. It gives the
  standard error, the 2.5–97.5 % percentile interval and the bias, and for integer
  parameters the share of refits that return the same value. SBM refits search K within 1
  of the fit, with 2 k-means starts instead of 4, and their block densities are matched to
  the simulated blocks before they are pooled. These two shortcuts keep the cost down;
  they are recorded in each fit's `method`.
* **Warnings:**
  * `few-samples` (fewer than 50 nodes);
  * `boundary-estimate`;
  * `not-exact`;
  * `disconnected`;
  * `weights-ignored`;
  * `bootstrap-failures`;
  * `biased-estimator`, raised when the bootstrap bias exceeds both half the standard
    error and 3 standard errors of the bootstrap mean. The second bound was added after
    10-sample bootstraps raised it on noise.
* **Ensembles.** 30 members by default, with seeds from `SeedSequence([seed, 101])`. Each
  member's fingerprint uses 10 nulls and no tail bootstrap, and the observed graph is
  fingerprinted with the same settings. The ensemble stores the mean, spread, quantiles,
  the observed percentile per pattern and the distance. Acceptance is decided in WP-S3.
* **Interfaces.**
  * `usde dataset fit-generators` (with `--ensemble N`).
  * `GET /api/usde/datasets/{id}/generator-fits`, with at most 50 bootstrap graphs. It is
    cached under `<data root>/generator-fits/`.
  * Ensembles are not served over HTTP; in WP-S3 they will run as a job.

* Alternatives: degree-corrected or nested SBM (graph-tool, an optional conda extra, planned
  for WP-S3); fixing UNDE's generator (declined by the owner); maximum-likelihood or ABC
  estimation of p.
* Reason: closed forms are exact and cheap; the simulation calibration removes the
  finite-size bias of the clustering formula; the bootstrap measures what the closed
  forms ignore (giant component, degree cap) instead of assuming it away.

## D-23 Structure model selection (WP-S3, capability D16)

`usde.discovery.structure.engine.StructureSelectionEngine` (D16) asks which of the WP-S2
generators could have produced an observed network. It fingerprints the graph, fits every
generator that applies, simulates an ensemble from each fit, and applies the rules below.
D16 is now `implemented`. Every proposal is a candidate (`evidence_status = "candidate"`):
the engine stores `graph-generator` candidate models in its result and adds nothing to
UNDE. Choices:

* **Pattern-oriented acceptance** (Grimm et al. 2005). A pattern fails when the observed
  value lies outside the ensemble's closed 2.5–97.5 % band. A generator is accepted when
  its failures do not exceed the 95 % quantile of Binomial(P, a), for P compared patterns.
  * The plan said a = 0.05. Before the benchmark ran, this was corrected to the miss rate
    of a band estimated from m members: an observation exchangeable with the members falls
    below numpy's 2.5 % quantile with probability (h + 1)/(m + 1), h = 0.025(m − 1), so
    a = 2(h + 1)/(m + 1). That is 0.111 for 30 members, and it tends to 0.05 as m grows.
    With a = 0.05 the true generator would be rejected far more often than 5 % of the time.
  * Patterns are correlated (the clustering coefficients, the heat trace at nearby
    times), so the binomial count is an approximation. The benchmark measures how often
    the true generator is accepted.
  * The failed patterns are listed by name, with the observed value and the band.
* **Parsimony.** Accepted generators are ranked by `fingerprint_distance` to their
  ensemble mean. The recommendation is the one with the fewest free parameters among
  those within 5 % of the best distance, then the smaller distance. Free parameters: 1 for
  Erdős–Rényi, Barabási–Albert, random regular and directed random; 2 for Watts–Strogatz
  and the power-law configuration; K(K + 1)/2 + K − 1 for a K-block SBM. The node count is
  given by the data and not counted. When nothing is accepted there is no recommendation
  (warning `no-generator-accepted`), and the ranking is shown for information.
* **One-block SBM.** An SBM fitted with one block is the Erdős–Rényi model. When
  Erdős–Rényi is also compared, the one-block SBM does not compete, and the result says so
  under `not_contested`.
* **ABC random-forest second opinion** (Pudlo et al. 2016), in `usde.structure.abc_rf`.
  * The reference table holds 200 graphs per contesting generator. Their arguments come
    from stated priors centred on the observed graph: node count rounded to 20 above 200
    nodes, and mean degree rounded to 0.5, so tables are reused.
  * Each graph is summarised by the 18 fingerprint patterns that need no null model, without
    the raw mean degree. The first benchmark run (commit 9cd2643) included it, and the forest
    chose Watts–Strogatz for all five Erdős–Rényi graphs. The priors put the mean degree on
    a few exact values for Barabási–Albert (2m) and Watts–Strogatz (k), and spread it for
    Erdős–Rényi. A graph with mean degree exactly 6 therefore looked like Watts–Strogatz:
    the forest had learned the priors' shape, not the mechanism. The mean degree was
    removed and the benchmark re-run. This was a change made after seeing results; it does
    not touch the recommendation, which never uses the forest.
  * A seeded random forest (500 trees, one thread) gives the choice and the share of
    trees voting for each generator. A regression forest on the out-of-bag
    misclassification gives the posterior probability of the choice (Pudlo et al.,
    Algorithm 3).
  * The table is cached as `<data root>/structure-abc/<sha256>.npz`, read with
    `allow_pickle=False`. Its metadata repeats the definition and a SHA-256 of the arrays,
    and a file that does not match is rebuilt. Forests are retrained from the table on each
    run; no trained model is stored, so nothing loaded from disk is executed.
  * Without scikit-learn (`symbolic` extra) the status is `unavailable`, with the reason.
  * The forest never overrides the recommendation. A different choice raises the warning
    `methods-disagree`.
  * The priors overlap by design: Watts–Strogatz with p near 1 resembles Erdős–Rényi, and
    a power law with a large exponent resembles Barabási–Albert. A connected Erdős–Rényi
    graph is still often called Watts–Strogatz. Most reference Erdős–Rényi graphs at these
    degrees have a few isolated nodes, while Watts–Strogatz graphs are connected. The
    forest's posterior probability for that wrong choice can be close to 1, so it is
    overconfident in this region. This is recorded, not tuned away.
* **graph-tool nested SBM.** graph-tool is distributed through conda-forge, not PyPI, and
  is not installed. `usde.structure.graph_tool_nsbm` reports `unavailable`, with the
  install route. When graph-tool imports, it reports the description length and the
  blocks per level, as information only and never as a contestant. Its fitting path has
  not been run in this project.
* **`graph-generator` candidates.**
  * `CandidateModel` has a new kind `graph-generator`, with a `generator_spec`
    (`{"generator", "args"}`) and the fitted scalar parameters with their bootstrap
    intervals.
  * Validation (`check_spec`) checks the generator name, the argument names and the
    ranges without building a graph.
  * `usde candidates simulate` and `POST /api/usde/candidates/{id}/simulate` build one
    seeded graph and return its counts, content hash and pattern vector.
  * `candidates add` / `POST /api/usde/candidates` take a D16 experiment (default: the
    recommendation).
* **Seeds.** The observed fingerprint, the fits, the ensembles and the ABC table all use
  the configuration's seed, through the same `SeedSequence` streams as WP-S2. The ABC
  table uses streams 202 and 203.
* **Interfaces.**
  * `usde discover structure ID`.
  * The job API (`POST /api/usde/discovery/jobs` with task `structure-selection`).
  * `usde bench --structure [--jobs N]`.

* Alternatives:
  * Accept only when every pattern passes: this rejects the true model most of the time.
  * Pick by distance alone: no notion of "none fits".
  * Make the ABC forest primary: it depends on priors that the observed graph does not
    determine.
* Reason: the band check answers "could this generator have made the graph?" pattern by
  pattern, and the binomial count keeps the false-rejection rate near 5 %. Parsimony keeps
  a richer generator from winning on noise. The forest is an independent check whose
  disagreement is informative.

## D-24 Simulation-based inference (WP-S4, capability D24)

`usde.inference.likelihood_free.engine.SbiEngine` (D24) gives a posterior for the
parameters of one model (`unde:PM-003`, `unde:PM-005`, `reference:km-sir`,
`reference:km-seir` or `candidate:<id>`) from an observed time series. The model, network
and observation options are D22's, through the shared `build_model`. D24 is now
`implemented`. The posterior is a candidate (`evidence_status = "candidate"`); nothing is
added to UNDE. D23 (Bayes with a likelihood) stays `proposed`. Choices:

* **One realisation per simulation.** Each simulation is one seeded stochastic
  realisation (`UndeStochastic.simulate_one`) with observation noise from
  `usde.observation`. The posterior therefore includes the variability between
  realisations, which D22's mean-of-realisations fit and its profile intervals ignore.
  With `graph-family:` or `fitted:` networks, `n_realisations` graphs are drawn once and
  simulation k runs on graph k mod `n_realisations`.
* **Fitted networks.** `fitted:<candidate>` (D22 and D24) draws graphs from a D16
  `graph-generator` candidate (`FittedGenerator`): graph r is rebuilt by `build_from_spec`
  with seed `SeedSequence([seed, r])`. All seven WP-S2 generators work except the directed
  one (the epidemic models are undirected), and the result carries the warning
  `network-assumed`: the network is a generator fit, not the observed graph.
* **Summaries** (`usde.inference.patterns`). Default `patterns`: peak time, peak value,
  final size (a cumulative or removed column if observed, else the area under the
  prevalence), early growth rate (log-linear fit on the rise to a quarter of the peak, at
  least 3 points), time to half-peak, and the series at 10 equally spaced times. Counts
  enter as log(1 + y); an undefined growth rate becomes 0 and an undefined half-peak time
  the first time, so every simulation has a vector. `series` uses every observation.
* **Priors** (`priors.py`): independent uniform or log-uniform marginals, by default
  uniform over the adapter's search bounds (their origins are recorded), overridable per
  parameter. All methods work in unit space (the prior CDF). The prior is written into
  every result.
* **ABC rejection** (`abc.py`). A reference table of N prior draws (default 20,000)
  is simulated once. Distance: Euclidean after scaling each summary by its median absolute
  deviation over the table (×1.4826). The nearest fraction q (default 0.5 %) is accepted.
  The Beaumont et al. (2002) local-linear adjustment, in logit(unit) space with
  Epanechnikov weights, is optional and off by default.
* **Reference-table cache.** `<data root>/sbi-reference/<sha256>.npz`, keyed by the
  definition (model, network with graph SHA-256 digests, observation, prior, summaries,
  times, N, seed). It is read with `allow_pickle=False`; the metadata repeats the definition
  and a SHA-256 of the arrays, and a file that does not match is rebuilt, as for D16.
* **ABC-SMC** (`smc.py`): population Monte Carlo ABC (Beaumont et al. 2009). The
  tolerance is the median distance of the previous generation; the kernel is Gaussian with
  twice the weighted covariance, in unit space; importance weights. It stops when
  acceptance falls below 2 %, after 10 generations, or at the simulation budget (default
  200,000; an unfinished generation is dropped). Seed streams 505 and 506.
* **NPE** (`npe.py`): the `sbi` package's `NPE` (SNPE-C) with a masked autoregressive
  flow (`MAFConfig()`), trained on the same table, with a `BoxUniform(0, 1)` prior in unit
  space. Training is seeded with `torch.set_num_threads(1)`, so it gives the same posterior
  on any machine with the same versions. sbi's TensorBoard tracker is replaced by a no-op
  (otherwise it writes `./sbi-logs` into the working directory) and its console output is
  suppressed. No trained network is saved; it is retrained from the cached table.
* **Dependency.** New extra `sbi = ["sbi>=0.25", "torch>=2.5"]`; torch comes from
  PyTorch's CPU wheel index (`[tool.uv.sources]`, explicit index), so no CUDA build is
  pulled. Licences, checked on the publishers' pages: sbi Apache-2.0, PyTorch BSD-3.
  Installed here: sbi 0.28.0 and torch 2.16.0+cpu. No weights or datasets are downloaded.
  Without the extra, `method = "npe"` gives a BackendRun with status `unavailable`, the
  reason, the warning `npe-unavailable` and no candidates; ABC needs only numpy.
* **Diagnostics** (named warnings): `few-accepted` (under 50 accepted draws for rejection, an
  effective sample size under 50 otherwise), `posterior-at-prior-boundary` (posterior median
  in the outer 5 % of the prior's mass at either end), `non-identifiable` (the posterior 95 % width above 80 % of the prior's in
  some parameter), `predictive-check-failed` (an observed pattern outside the
  posterior-predictive 2.5–97.5 % band of 200 realisations), `npe-unavailable`.
* **Simulation-based calibration** (`sbc.py`, Talts et al. 2018). For each dataset with
  θ drawn from the prior, the rank of θ among L = 99 posterior draws (ties broken at
  random), the coverage of the central 50/80/90/95 % intervals (weighted quantiles), and a
  χ² uniformity test on 20 rank bins. Seed stream 404.
* **Parallel simulation.** Reference tables, SMC generations and the benchmark use a
  spawned process pool (option `jobs`), never fork: forking after igraph (libgomp) or
  numba threads have started hangs or aborts. Workers rebuild the simulator from a
  picklable factory and run with OMP, OpenBLAS, MKL and numba threads set to 1. Rows are
  seeded by index, so serial and parallel tables are identical (tested).
* **Gate** (fixed before any coverage run). SIR (PM-003) on one BA(500, 3, seed 0) graph
  as a known network, 5 initial infectious nodes, Poisson-noised prevalence of I at
  t = 0..40, 100 datasets with θ from the prior. Gated methods: ABC rejection (20,000
  simulations, q = 0.5 %, patterns) and NPE (same table). Pass per method and parameter:
  90 % coverage inside the 99 % binomial region of Binomial(100, 0.9), computed in code as
  82–97, and χ² p ≥ 0.01. Reported, not gated: 50/80/95 % coverage, posterior width,
  ABC-SMC on 20 datasets, and D22's 95 % profile-interval coverage on the same datasets.
  * The plan's prior was β ~ U(0.01, 0.1), γ ~ U(0.1, 0.5). The pre-run check the plan
    called for found growing outbreaks (peak ≥ 20) in only 43 % of draws, so most datasets
    would carry no information about β. Before any coverage run it was changed to
    β ~ U(0.04, 0.2) (83 % grow; the peak falls before t = 40 in 99 %). γ is unchanged.
  * **Outcome** (commit 0697c3b, [BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md)).
    * ABC rejection passed: 90 % coverage of 87 (β) and 96 (γ) of 100; χ² p = 0.93 and
      0.60.
    * NPE failed for β: 81 of 100, just below the region, with χ² p = 0.052. Its 50 % and
      80 % intervals also under-cover (32 and 65 of 100), so they are too narrow or
      misplaced. It passed for γ (82 of 100, p = 0.18).
    * The gate as planned (both methods) therefore failed. NPE was not re-tuned and
      re-run to pass, because that would make the check depend on its own result.
      Instead every NPE result carries the serious warning `npe-coverage-failed`, the
      catalogue and the engine's status reason say so, and the opt-in gate test asserts
      ABC and marks the NPE part as an expected failure.
    * D24 stays `implemented` on the strength of ABC rejection.
    * Not gated: ABC-SMC covered at 90 % in 19 (β) and 20 (γ) of 20 datasets, at
      6,014 s for the 20 datasets. D22's 95 % profile intervals covered β in 10 and γ in
      15 of 100, as expected for intervals that ignore the variability between
      realisations.
* **Arena and compatibility.** D21 takes option `graph_candidate`: a D16 candidate stands
  in for an observed graph in rule R4, with the reason "fitted graph from candidate X (a
  generator fit, not the observed network)" and warning `fitted-graph`; stochastic models
  get the note that D24 gives a posterior. D27 takes `network` (passed to D22 and D24) and
  `sbi` (D24 options) and contestants `sbi:<model>`, fitted by D24 on the fitting block
  and predicted by the posterior-predictive median. Each contestant also gets held-out
  pattern errors (peak time, peak value, final size, growth rate), each pattern ranked on
  its own, with "inside the predictive band" for D24 contestants. The ranking is still the
  held-out RMSE; no composite score (D-19).

* Alternatives:
  * Likelihood-based MCMC (D23): no closed-form likelihood for stochastic network models.
  * Synthetic likelihood: assumes Gaussian summaries, which counts near zero are not.
  * NPE only: needs the heavy extra; ABC keeps a core path.
  * Gate SMC as well: about 4 minutes and 30,000 simulations per dataset, too slow for 100.
* Reason: rejection and NPE amortise one reference table over many datasets, which makes a
  100-dataset coverage check feasible; SBC tests the claim that the intervals mean what
  they say, which is the thing a posterior adds over D22.

## D-25 Growth-rule discovery by genetic programming (WP-S5, capability D16)

`usde.discovery.structure.growth_engine.GrowthRuleEngine` answers D16's question with
rules instead of fixed generators: which *growth rule* could have produced an observed
network (after Menezes & Roth 2014, *Symbolic regression of generative network models*).
D16's engine dispatches on the task: `structure-selection` as before, and the new
`growth-rule-discovery`. The catalogue's D01–D40 rows are a fixed list, so no new row was
added. Every rule is a candidate (`evidence_status = "candidate"`), stored as a
`growth-rule` candidate model; nothing is added to UNDE. Choices:

* **A rule is an expression tree** w ≥ 0 over named variables (`usde.expressions`),
  evaluated with the safe evaluator. Negative, NaN and infinite weights count as 0. Weights
  that overflow are rescaled. If every allowed weight is 0, the choice is uniform, as in
  the paper. No self-loops or multi-edges are created.
* **Two processes** (`usde.structure.growth`), where the plan of the paper has one:
  * `growth` (node arrival), built like `igraph.Graph.Barabasi`, which UNDE's BA
    generator calls: node 0 starts alone, and node k adds min(k, m) edges. Variables:
    `deg`, `age` (arrival rank, the oldest = 1) and `dist` (from the arriving node, capped
    at 6, computed only when the rule uses it). The edge count is exactly
    m(n − m) + m(m − 1)/2, as BA's.
  * `edge` (fixed node set, the paper's form): n isolated nodes; each step joins a uniform
    origin a to a partner b chosen ∝ w(`deg_a`, `deg_b`, `dist`). w = 1 is exactly
    G(n, M).
  * Why two: a static graph has no arrival order. BA cannot come from the edge process
    (it has no minimum degree m), and ER cannot come from the growth process (it has nodes
    of degree below m). With the edge process alone, the BA half of the gate could not be
    met by w ∝ deg.
* **Fitness** (`usde.structure.growth_gp`): the mean, over four distributions and two
  common-seed simulations, of the earth-mover distance between simulated and observed
  distributions of degree, local clustering, shortest-path distance (50 seeded sources)
  and neighbour degree (relative to the mean degree). The full fingerprint costs about a
  second per graph, too slow for the inner loop.
  * The plan normalised each distance by the distance of an Erdős–Rényi graph with the
    same n and M, as in the paper. That reference is near zero when the observed graph is
    itself Erdős–Rényi. Before any gate run, each distance is therefore divided instead by
    the observed distribution's standard deviation (at least 0.001).
* **GP**: population 150 (ramped half-and-half over depths 0–5); trees of depth at most
  5 and at most 25 nodes; operators add, sub, mul, div, pow, exp, log, abs; constants in
  [0, 2].
  * Variation: tournament of 5 (ties broken by size), subtree crossover 0.7, subtree
    mutation 0.2, constant mutation 0.1, elitism 2.
  * Stopping: at most 30 generations, or 8 without improvement.
  * Fitness is cached by canonical form with constant values. Evaluations can run in
    spawned workers (`jobs`), with the result unchanged. Seed streams 707 (variation),
    708 (simulation seeds) and 709 (probe states).
  * Choice per process: the fewest nodes among the rules within 2 % of the best fitness
    (the paper's bloat control).
* **Behavioural equivalence** (`usde.structure.growth_select`). Rules are compared by
  what they do, not by their text: the mean total variation of their normalised choice
  probabilities, over 3 × 60 choice states recorded while simulating the rule described,
  at most 0.05. Known forms:
  * `constant`;
  * linear preferential attachment w = deg + a, a in [0, 2];
  * power w = deg^α, α in [0.1, 3].

  On these states, w = deg and w = deg + 1 differ by 0.039, and w = deg and a constant by
  about 0.27.
* **Pattern check and recommendation.** The best rule of each process is simulated 30
  times and judged by the WP-S3 acceptance rule (D-23). The recommendation is the
  accepted rule with the fewest nodes within 5 % of the best fingerprint distance.
  Warnings:
  * `no-rule-accepted`;
  * `rule-not-unique` (a rule within 2 % fitness that behaves differently);
  * `not-converged`;
  * `disconnected`;
  * `weights-ignored`.

  Directed graphs, graphs under 50 nodes and graphs over 5,000 nodes are refused.
* **`growth-rule` candidates.** `CandidateModel.growth_rule` holds
  `{process, n, m | n_edges, weight, variables}`. It is validated by `rule_from_spec`
  (known process, variables of that process, tree limits, sizes). It is simulated by
  `usde candidates simulate` and `POST /api/usde/candidates/{id}/simulate`.
  * D21 no longer lists `graph-generator` or `growth-rule` candidates as compatible with
    a time series: they fail R1. Before this change a stored D16 generator candidate
    passed R1 and R2 like an ODE candidate (a bug found while adding the kind).
* **Gate** (`usde bench --growth`): BA(500, 3) and ER with the same expected edge count
  (mean degree 5.976), seeds 0–4. A BA graph passes when the growth process is
  recommended and its rule is linear preferential attachment. An ER graph passes when the
  edge process is recommended and its rule is constant. The gate needs at least 4 of 5 for
  each. A Watts–Strogatz and an SBM graph are reported, not gated.
  * The plan said "equivalent to w ∝ deg". igraph's Barabasi, behind UNDE's BA, attaches
    with weight deg + 1 (zero appeal 1). A rule recovering the true mechanism can
    therefore sit at the 0.05 boundary from plain deg. A development run on the seed-0 BA
    graph found w = deg + 1.49, at 0.053 from deg. The BA criterion was then stated as
    "linear preferential attachment, deg + a with a in [0, 2]", which includes both deg
    and igraph's deg + 1, and the distance to plain deg is reported beside it. This
    change was made after that one development run on a gate graph. Later development
    runs, and the quick benchmark, use graph seed 100.
  * In the scoring code a BA graph passes only when linear preferential attachment is the
    *closest* of the three known forms (constant, deg + a, deg^α), which is stricter than
    the sentence above.
* **Outcome (commit a765c27, `usde bench --growth --no-symbolic --jobs 4`): gate failed.**
  * ER: 5 of 5 pass (edge process, constant rule; total variation to a constant 0.000–0.023).
  * BA: 3 of 5 pass. Seeds 0–2 gave deg + 1.5, deg + 1 and deg + 1.3. Seeds 3 and 4 gave
    `log(deg + 0.7355)·log(exp(log(deg)))` and `deg + 0.18 + exp(age·age)`. Both are within
    0.05 of plain deg (0.047 and 0.038) but closer still to deg^0.9, so they were scored
    as power attachment; seed 3 also stopped while still improving (`not-converged`).
  * Read against the criterion as written (any deg + a within 0.05), BA would be 5 of 5,
    and against the plan's "w ∝ deg" 4 of 5 (seed 0 is at 0.052). The verdict recorded is
    the one the code produced. The search was not re-tuned and the gate was not re-run.
  * Watts–Strogatz and SBM (information only): `no-rule-accepted` for both.
  * Every growth-rule result carries the warning `growth-gate-failed`; the opt-in gate test
    asserts ER and marks BA as an expected failure.
* Alternatives:
  * gplearn or PySR: they fit y = f(x) to rows, while this fitness needs a simulation.
  * Score rules by their text: equal behaviour has many spellings (deg, 2 deg,
    deg + 0.01).
  * One process: it cannot express both BA and ER.

## D-26 Documents to network, Task 4 and GNN-then-SR (WP-S6, capabilities D14 and D16)

* **Documents to network** (`usde/ingestion/documents.py`; `usde dataset from-documents`,
  `usde dataset extraction`, `POST /api/usde/datasets/from-documents`,
  `GET /api/usde/datasets/{id}/extraction`; Discover's "Or build a network from documents").
  * `.txt` and `.md` need nothing; `.pdf` (pypdf) and `.docx` (python-docx) need the extra
    `documents`. Files are data only: no macros (a `vbaProject.bin` is refused), no links or
    relationships followed, zip members checked for decompression bombs before python-docx
    opens them, at most 200 files and 50 MB.
  * Entities: a term list (`terms`), runs of capitalised words not starting a sentence
    (`capitalised`, warning `heuristic-entities`), or spaCy named entities from an
    installed pipeline (`spacy`, extra `documents-nlp`). usde never downloads a spaCy
    pipeline; none is installed here, so `spacy` reports itself unavailable. `llm` is an
    interface that reports itself unavailable; no language model is called.
  * Links: two entities within `window` sentences of each other in one segment (a
    paragraph, or a PDF page); weight = number of such sentence pairs. Every link keeps up
    to 20 places it was seen. The network is stored as an edge-list dataset with provenance
    `evidence_status = extracted`, and the full extraction record beside it.
  * Warnings `scanned-pdf` (pages without a text layer; no OCR), `heuristic-entities`,
    `few-sentences`, `isolated-entities`.
* **Task 4** (D14 task `network-and-dynamics`, `usde/discovery/network/joint.py`): D15 with
  a generic coupling term, then D14 on its edges and D15 with D14's terms, until the edge
  set is a fixed point. Edge weights are fixed to 1 and the coupling scale goes into g,
  stated as warning `non-identifiable` on every result.
  * **Check (fixed before the run): F1 >= 0.9 and the exact true coupling term in at least
    2 of 3 noise-free seeds, for graph diffusion (n = 15) and Kuramoto (n = 12, started from
    the diffusive coupling).** Result (`usde bench --task4`, commit 04b420c): 3 of 3 each,
    F1 1.000 in every noise-free case; with 1 % noise (information) all six cases also
    met the criteria (lowest F1 0.903). **Passed.** These are small networks whose true
    coupling is in D14's library.
* **GNN-then-SR** (D14 backend `gnn-sr`, extra `gnn`): a message-passing network with
  L1-sparse messages, trained from scratch and seeded on one thread; the dominant
  message is fitted by D11's symbolic regression and its shape proposed to D14's
  library. On graph diffusion the proposal is `x_j - x_i` and D14 recommends it; on
  Kuramoto the messages were not sparse and the fitted shape was a cubic (R² 0.74), so the
  warnings `messages-not-sparse` and `sr-poor-fit` were raised and, with the standard
  library beside it, D14 kept `sin(theta_j - theta_i)`. Tuned during development on these
  two cases (L1 0.01 to 0.1, 100 training times); no separate benchmark.
* **Discover** (web): Structure mode asks "Which generator?" or "Which growth rule?"; the
  growth view shows each process's best rule, its form and distances, the pattern check,
  the `growth-gate-failed` caution and a button that builds one network from the rule.
  Task 4 is CLI and API only.
* **Gate (fixed before the run): an end-to-end browser test.** `web/e2e/flow-documents.cjs`
  (three generated documents, 60 names: the counts shown must match the construction, the
  links must show where they were seen, then D16 structure selection on the extracted
  network) and `web/e2e/flow-structure.cjs` (structure selection, then growth-rule
  discovery with the quick settings and one network built from a rule), both with no
  console errors.
* Alternatives: a multipart upload for documents (needs python-multipart; base64 in JSON
  was enough); a joint regression over all candidate pairs and terms (grows as n² times
  the terms); an LLM for entities (off; the owner decides).

## D-27 Laplacian renormalization group (WP-S7, capability D16)

Source: Villegas, Gili, Caldarelli & Gabrielli, *Laplacian renormalization group for
heterogeneous networks*, Nature Physics 19, 445 (2023), arXiv 2203.07230 (CC BY according to
OpenAlex). The method was written from the arXiv text; no code or data was downloaded.
Built as D16 task `laplacian-rg` (`usde/structure/lrg.py`,
`usde/discovery/structure/lrg_engine.py`, `usde discover laplacian-rg`, `usde bench --lrg`,
Discover's "How does it look across scales?").

* **As in the paper:** the combinatorial Laplacian `L = D - A` of the undirected, unweighted
  largest component; `rho(tau) = exp(-tau L) / Z`; the entropy `S = -Tr rho log rho` (also
  reported divided by `log N`); the specific heat `C = -dS/dlog tau = tau^2 Var_rho(lambda)`,
  the paper's Methods Eq. 5 **without** the `1/log N` factor (only the unnormalised form has
  the lattice value `C1 = d/2`); Kadanoff supernodes from
  `rho'_ij = rho_ij / min(rho_ii, rho_jj) >= 1`, a merged node keeping every link of its
  members, self-loops dropped.
* **Not as in the paper (choices of this implementation, found before the gate in a scratch
  probe at n about 1000):**
  * Blocks: each node joins only its single strongest partner (the largest `rho' >= 1`),
    and the blocks are the connected components of those choices. Connected components of
    every pair with `rho' >= 1` chained into giant blocks (472 of 1000 BA nodes in one step).
    `rho'` is rounded to 9 decimals and ties go to the lowest index, so the result is the
    same for 1 and 4 BLAS threads.
  * Scale of a step: by default the smallest tau on an 80-point grid at which the number of
    blocks is at most `N / 2` (option `reduction`). The paper's choice, the first peak of
    `C`, is option `rule=peak`; at n about 1000 it merged BA and ER graphs into one
    supernode in one step.
  * Coarse graphs are unweighted (a link wherever members were linked), and each scale's
    tau axis is its own. The paper's Wilson (momentum-space) step gives a weighted graph
    and is not built.
* **Vertex-transitive graphs never coarse-grain**: all `rho_ii` are equal and `rho` is
  positive definite, so `rho_ij < rho_ii` and no pair reaches `rho' >= 1`. Rings, tori and
  complete graphs end with `no-reduction`; the gate uses an open grid for the flow and tori
  only for the specific heat.
* **Verdict.** Invariant under LRG when, for scales 1-3, `|log(<k>_s / <k>_0)| <= 0.2` and
  the Wasserstein-1 distance between the distributions of `k / <k>` at scale s and scale 0
  is `<= 0.30`, **and** `C` stays within 10 % of its median over at least one decade of tau
  at scale 0; not invariant when neither holds; mixed otherwise.
  * The plan fixed a degree-CV rule; before the gate it turned out that the CV of a BA
    m = 1 tree falls with N whatever the coarse-graining does, and a Kolmogorov-Smirnov
    distance on `k/<k>` is wrong for integer degrees (dividing by two slightly different
    means puts the distributions on disjoint points). The W1 statistic and both thresholds
    were set on calibration graphs (2D grid, BA m = 1 and 2, ER mean degree 4 and 6,
    Watts-Strogatz; seeds 100-102, n = 1000), not on the gate graphs.
  * The WP-S1 fingerprint of every scale and its drift from scale 0, in units of the spread
    of three degree-preserving rewirings, are reported, not judged.
* **Gate (fixed before the run): at least 4 of 5 seeds with the expected verdict for each of
  an open 39 x 39 grid (node labels shuffled), BA m = 1, ER mean degree 4 and ER mean degree
  6 at n = 1500; and the plateau C1 within 10 % of d/2 for a 39 x 39 torus (1.0) and an
  11 x 11 x 11 torus (1.5).** Result (`usde bench --lrg`, commit 46c51a3): every invariance
  class 5 of 5; 2D torus C1 = 1.030 (pass); 3D torus C1 = 1.856 over 0.84 decades (fail).
  **The gate failed** on the 3D item: at 11^3 nodes the stretch between the lattice spacing
  and the system size is too short for `C = d/2` to appear (a 10^3 torus gives 1.89). This
  was expected from the size before the run and the item was kept. Every result carries
  warning `lrg-gate-failed`; the result does not translate C1 into a dimension. The gate
  test asserts the four classes and the 2D torus and marks the 3D torus an expected
  failure.
* **Diagnosis of the 3D failure (after the gate; nothing re-tuned).** The curve itself is
  right: an L^3 torus is the Cartesian product of three L-rings, so its spectrum is every sum
  of three ring eigenvalues and C_3D(tau) = 3 C_ring(tau); for 11^3 the engine's spectrum
  matches the product spectrum to 1e-14 and C to 5e-14. On the infinite 3D lattice
  `C(tau) = 3 tau^2 d^2/dtau^2 log(e^{-2tau} I0(2tau)) = 1.5 + 3/(8 tau) + ...`, so C comes down
  to 1.5 slowly (1.74 at tau = 2.5, 1.54 at tau = 10), while an L-torus stops following the
  infinite lattice near `tau ~ L^2 / (4 pi^2)`, about 3 for L = 11. The plateau finder therefore
  sees the 1/(8 tau) shoulder. From exact product spectra with the same plateau rule:
  L = 11: 1.857 (0.87 decades); 16: 1.635 (0.63); 22: 1.587 (0.85); 30: 1.560 (1.08);
  40: 1.543 (1.29). A plateau of 1 decade within 10 % of 1.5 needs L of about 30 (27,000
  nodes), past the 5,000-node limit of the dense eigendecomposition. The 2D item passes for
  the same reason it would need L = 39: the shoulder is 2/(8 tau) and the window grows as L^2
  (L = 80 gives 1.009). Test `test_usde_lrg_torus_finite_size` checks the product identity
  and this trend. The gate item stays as specified and failed.
* After the gate run the engine only gained that warning and lost a `lattice_dimension`
  field; the verdict code is unchanged.
* Information rows (not gated): BA m = 2 and 3, Watts-Strogatz and a two-block SBM were all
  "not invariant" (their mean degree grows under coarse-graining); the paper's peak rule gave
  the same verdicts on BA m = 1 and ER, in fewer, larger steps.
* Alternatives not taken: stochastic trace estimation (Lanczos) for graphs above 5000
  nodes; the weighted Wilson step; using the LRG inside D16's generator ranking.

## D-28 Temporal network inference (WP-S8, capability D17)

D17 infers a network that switches at unknown times from node time series when the dynamics
form is known (D15's setting with time-varying weights). Built as
`usde/discovery/network/temporal.py` (engine `D17`, task `temporal-network`),
`usde discover temporal-network`, `usde bench --temporal`, and graph switches in the
synthetic factory (`SyntheticSpec.switches`, benchmarks only). No new dependency.

* **Model:** the weights are piecewise constant; switches are shared by all runs and sit on
  the boundaries of equal time blocks (40 by default). Each segment's network comes from D15
  unchanged; edges are `InferredEdge` with new optional fields `t_from` / `t_to` (`None` for
  D15).
* **Switch search:** an exact dynamic programme (optimal partitioning, in the style of
  Jackson et al. 2005) minimises the sum over segments of
  `sum_i RSS_i / (sigma_i^2 phi_i)` plus a penalty per segment (`bic`: the number of free
  coefficients of all nodes times `log` of the number of rows; or a number). `RSS_i` of any
  segment comes exactly from prefix sums of `Z^T Z`, `Z^T y`, `y^T y` over blocks. Each switch
  reports `delta_bic` (the cost of removing it) and a localisation interval (positions within
  2 cost units, the other switches fixed; a heuristic, labelled so).
* **Deviations from the plan, found on development seeds 100-102 before the gate:**
  * The plan's cost was the Gaussian likelihood with a free variance per segment,
    `sum_i m log(RSS_i / m)`, on derivative-based regressions. Two failures: a change of noise
    level alone lowers that cost, and derivative estimates smooth across a switch and over
    fast transients, which produced an extra switch one or two blocks after every true switch and up
    to five false switches on noisy data without any switch. The cost now uses **one noise
    variance per node for all segments**, estimated with an AR(1) inflation
    `phi = (1 + rho) / (1 - rho)` from local fits on chunks of the record, and the
    regressions are in **integral form**: the increment over two sampling steps against
    Simpson integrals of the candidate columns (no smoothing; a switch spoils one row).
  * The trapezoid rule was tried first; on noise-free Kuramoto data its truncation error
    (about 1e-4 of the increments, structured in time) produced false switches. Simpson's
    error is about 600 times smaller. A floor on the noise scale, option `precision`
    (default 1e-6 of each node's increment RMS), states that residual variation below the
    data's precision is no evidence.
  * Data properties set in the same probe (not engine settings): 20 diffusion runs (with 10,
    D15 itself identified the second segment poorly, F1 0.66-0.99, because diffusion has
    settled by then) and 12 Kuramoto runs over `t` in `[0, 1]` (with 6 runs over `[0, 2]`
    the phases had partly synchronised by the switch, F1 0.59-0.94).
  * The information row "a switch that changes 20 % of the edges" was cut: the synthetic
    factory draws whole graphs from generators and has no partial rewiring.
* **Gate (fixed before the run): for graph diffusion and Kuramoto (20 nodes, Erdős–Rényi
  mean degree 4, the graph after the switch an independent draw), noise 0 and 1 %, seeds
  0-4: at least 4 of 5 seeds with exactly one switch within 5 % of the record and edge F1 at
  least 0.9 in both segments; and on the same systems without a switch at least 4 of 5
  seeds with no switch.** Result (`usde bench --temporal`, commit f2fe5eb): **every group 5
  of 5; the gate passed.** The lowest segment F1 was 0.901 (diffusion, 1 % noise, seed 0).
  For information: two switches (0.3, 0.6) were found exactly with F1 1.0 in all three
  segments on both systems (2 seeds each), and windows mode gave median F1 1.0 in the
  windows inside one segment. After the gate run only the engine's status text changed.
* **Not taken:** kernel-weighted or fused graphical lasso (TESLA, KELLER: Ahmed & Xing 2009;
  Kolar et al. 2010), which model time-varying correlations rather than dynamics;
  fused-lasso segmentation of the regression coefficients (a tuning parameter per problem,
  no exact search); switching state-space models (latent regimes, EM, local optima).
* **Limits:** the dynamics form must be known; switches shared by all runs and resolved to
  one block; Gaussian residuals with an AR(1) correction; at most 100 nodes (default 50);
  no unknown dynamics, contact-sequence input, per-run switch times or web view.

## D-29 Higher-order interaction inference (WP-S9, capability D18)

D18 infers pairwise edges and three-body interactions (triangles) from node time series when
the dynamics form, including a three-body term `h(x_i, x_j, x_k)`, is known. Built as
`usde/discovery/network/higher_order.py` (engine `D18`, task `higher-order-network`),
`usde discover higher-order`, `usde bench --higher-order`, the three-body term in the
integrator (`usde.simulation.ode.hyper_network_rhs`) and two higher-order systems in the
synthetic factory (`higher-order-kuramoto`, `simplicial-contagion`, with
`SyntheticSpec.triangles`; benchmarks only). A new schema record `InferredHyperedge` holds
the triangles (evidence status `inferred`). No new dependency.

* **Model:** `d s_i/dt = f(x_i) + sum_j w_ij g(x_i, x_j) + sum_{j<k} w_ijk h(x_i, x_j, x_k)`,
  orders 2 and 3 only, `h` symmetric in `j` and `k` (checked on the data, refused otherwise).
  Sparse regression on all pairwise and triadic columns per node, in the line of
  hypergraph reconstruction from dynamics by sparse regression (Malizia et al., Nat.
  Commun. 2024; Delabays et al. 2025).
* **Decision:** D15's survival scores with one scale per order (the largest all-candidates
  weight of that order), Otsu's split per order (or given thresholds), triangle scores
  averaged over the three directed terms, refit on the kept interactions.
* **Order test:** Otsu always splits, so triangles are kept only when the selected model
  beats the pairwise-only model (fitted the same way) by more than `min_delta_bic` (10)
  in a BIC with one noise variance per node (floored at 1e-6 of the response RMS) and an
  AR(1) factor.
* **Deviations from the plan, found on development seeds 100-102 before the gate:**
  * The plan put the order test on the residuals of the regression that selected the
    support. With the derivative form on noise-free contagion data, false triangles absorbed
    the derivative estimator's structured error (residual lag-1 autocorrelation about
    -0.7, so the AR(1) factor stayed 1) and 2 of 3 controls kept 58-88 false triangles
    (delta BIC 441, 513). Both supports are now **refitted in D17's integral form** for the
    test (two-step Simpson increments; no estimator error); all controls then gave
    `pairwise-suffices`.
  * The plan did not choose a regression form. The integral form over two steps (D17's)
    failed at 1 % noise (the noise of a two-step increment is comparable to the increment;
    Kuramoto triangle F1 0.17-0.26), so the default is D15's **derivative form**; `form =
    integral` and option `steps` (rows over more steps average noise down) remain options.
  * Data properties set in the same probe (not engine settings): the contagion system
    settles near its endemic state by `t = 1`, where `(1 - x_i)` is small and the columns
    carry little information; with 12 runs over `[0, 2]` its triangles were not found at
    1 % noise (F1 0.04-0.26), with 60 runs over `[0, 0.6]` partly (0.57-1.0), with 120 runs
    over `[0, 0.6]` exactly. Kuramoto uses 12 runs over `[0, 2]`.
* **Gate (fixed before the run): for higher-order Kuramoto and simplicial contagion (15
  nodes, Erdős–Rényi mean degree 3, 8 random triangles independent of the pairwise graph),
  noise 0 and 1 %, seeds 0-4: at least 4 of 5 seeds with pairwise edge F1 and triangle F1
  both at least 0.9; and on the same systems without triangles at least 4 of 5 seeds with
  `pairwise-suffices` and no triangle.** Result (`usde bench --higher-order`, commit
  fbdb18f): **every group 5 of 5; the gate passed.** Every triangle case found exactly the 8
  triangles (F1 1.0); the lowest pairwise edge F1 was 0.955 (Kuramoto, 1 % noise). For
  information: simplicial triangles (their edges added to the graph) and 25 nodes were
  recovered exactly on 2 of 2 seeds per system; D15 on the triangle data, which cannot
  represent triangles, reached pairwise edge F1 0.87-0.91 (Kuramoto) and 0.67-0.68
  (contagion). After the gate run only status texts, D15's limitation text (it now points to
  D18), tests and documentation changed.
* **Not taken:** Bayesian hypergraph inference from pairwise observations (Young et al.
  2021), which infers hyperedges from a network's cliques rather than from dynamics;
  information-theoretic measures (O-information), which describe synergy but give no
  interaction weights; orders above 3 (the columns grow as `n^3` per node).
* **Limits:** the dynamics form must be known; order 3 at most; at most 40 nodes (default
  30); the triadic columns need many rows (the contagion gate used 120 runs); a pairwise edge
  inside a found triangle may be a shadow of it (warning `inside-triangle`); the order test
  assumes Gaussian residuals with an AR(1) correction; no web view.

## D-30 Hidden-node inference (WP-S10, capability D20)

D20 looks for evidence of unobserved nodes acting on the observed nodes when D15's dynamics
form is known. Built as `usde/discovery/network/hidden.py` (engine `D20`, task
`hidden-node`), `usde discover hidden`, `usde bench --hidden` (option `--jobs`), a hook in
D15's `reconstruct` for extra free columns per node (D15 itself passes none), and
`SyntheticSpec.hide` (`HideRecipe`: the full network is simulated and the hidden nodes'
columns are dropped; the manifest records them and their observed neighbours; benchmarks
only). A new schema record `InferredHiddenSource` (driven nodes, loadings, explained
residual, p-value, kind `network` or `local`; evidence status `inferred`). No new dependency.

* **Model:** D15 runs on the observed nodes; every node's support is refitted in D17's
  integral form. A hidden source is a smooth state `s(t)` (Legendre polynomial of degree
  `latent_degree` = 8 within each run) entering through the user's coupling term,
  `v_i h g(xbar_i, s)` per integration window. Each node's residual and model column are
  taken after projecting out the node's selected columns and the state-independent part
  `h g(xbar_i, 0)`. `v` by least squares, `s` by damped Gauss-Newton.
* **Count:** parallel analysis against residuals re-ordered by run and sign-flipped per run
  independently for every node (`n_null` = 100, `alpha` = 0.05, `min_effect` = 0.25 node
  residual variances, at most `max_hidden` = 3), in the line of residual-based hidden-node
  detection (Su, Wang and Lai, Phys. Rev. E 2012) and latent-confounder reconstruction.
* **Joint refit:** D15's selection again with the hidden-state columns free in every
  node's design (at D15's threshold); states and count refitted on supports that only grow
  (D15's plus edges a rerun added) until no edge is added; D15 edges the last rerun drops
  are proxy edges.
* **Driven nodes:** run-permutation test of the gain from a source's column in the node's
  final model (999 permutations, Holm over nodes); one driven node gives kind `local`, none
  drops the source (`weak-source`).
* **Deviations from the plan, found on development seeds 100-102 before the gate:**
  * The plan's residual factor model with a basis option (`hidden_basis`) was replaced by
    the hidden-state model: standardising by the noise estimate let single nodes dominate,
    Kuramoto's two-function basis had a null of about 2 and little power, and free factors
    per row were slow. The basis-mismatch warning became `form-mismatch`; the basis-mismatch
    information row became a 5 % noise row.
  * The null permutes runs **and flips the sign per run**: with runs from similar starts,
    residual shapes repeat across runs and run permutation alone kept them shared.
  * The joint refit **reruns D15's selection** with the hidden columns free (`g(x_i, 0)`
    and `g(x_i, s) - g(x_i, 0)` as separate columns, because the fitted state's scale is
    free), instead of only dropping edges: D15 missed edges at nodes a hidden node drives,
    and with the true hidden state as a column D15 recovered the exact support.
  * The driven-node test is a **run-permutation test**, not a partial F-test: residual
    autocorrelation made the F-test's correction too strict on noise-free data.
  * **Supports used for the states and the count only grow.** Replacing them by each
    rerun's selection let true edges the rerun dropped return as residual structure, which
    the next round read as further sources (first-source lambda up to 85 against about 2).
  * `min_effect` is 0.25, not 1: at 1 % noise a hidden node's lambda was 0.9 against a null
    quantile of 0.52; noisy controls stayed at 0.06-0.13, noise-free controls below 1e-5.
  * **Revised parallel analysis** (Green et al. 2012; option `pa_null = revised`) was tried
    for two hidden nodes, because plain parallel analysis scrambles a strong first source
    into many independent node signals that a second source fits easily (observed second
    lambda 1.2 against a null quantile of 9.9 on disjoint neighbourhoods). It found second
    sources but also split single hidden nodes (Kuramoto: one hidden node gave 2-3 sources;
    with the count tested only on D15's first residuals, every diffusion case gave 2-3), so
    plain parallel analysis is the default and the revised null an option.
  * Dev results of the final engine: 11 of 12 one-hidden-node cases, 12 of 12 controls, 1
    of 12 two-hidden-node cases (20 runs instead of 10 did not change that).
  * `usde bench --hidden` gained `--jobs` (cases in worker processes; rows do not depend on
    it).
* **Gate (fixed before the run): graph diffusion and UNDE Kuramoto on Erdős–Rényi graphs
  of 20 nodes with mean degree 4, hidden nodes of degree at least 3 and not adjacent, 1 and
  2 hidden nodes, noise 0 and 1 %, seeds 0-4: at least 4 of 5 seeds with the right number
  of sources and driven-node F1 at least 0.8; and without hidden nodes at least 4 of 5 seeds
  with no source.** Result (`usde bench --hidden --jobs 4`, commit
  09ff99d): **not passed.** One hidden node: 5, 4, 4 and 4 of 5 (diffusion noise 0 and 1 %,
  Kuramoto noise 0 and 1 %); the misses are one Kuramoto case with three sources for one
  hidden node (driven nodes right), one with none at 1 %, and one diffusion case at 1 % with
  driven-node F1 below 0.8. Controls: 5 of 5 in all four groups (no false source in 20
  runs). **Two hidden nodes: 0, 0, 1 and 2 of 5**: they were merged into one source or
  their driven nodes mixed (F1 0.36-0.75 in the failed cases). For information: two hidden
  nodes sharing a neighbour, 0 of 2 (diffusion) and 1 of 2 (Kuramoto); one hidden node at
  5 % noise, 0 of 2 (diffusion) and 2 of 2 (Kuramoto). Summed over the gated hidden cases,
  D20's refit left 149 false edges where D15 had 295, and missed 3 true edges where D15
  missed 1. After the gate run only status texts, the gate test (an expected failure for
  the two-hidden-node groups), tests and documentation changed.
* **Not taken:** compressive-sensing detection from anomalies in the reconstructed
  coefficients' variance (Su, Wang and Lai 2012), which needs many short perturbed
  experiments; EM over hidden trajectories (a full state-space model per hidden node);
  the rank of perturbation-response data (Haehne et al. 2019), which needs perturbation
  experiments.
* **Limits:** the dynamics form must be known and hidden nodes must act through the same
  coupling term; hidden nodes with the same observed neighbours are one source; two hidden
  nodes are usually merged (the gate's two-hidden-node groups); a `local` source may be a
  hidden state; the joint refit can drop true edges into driven nodes along with proxies
  (the fitted state is poorly identified within a run when it is close to its neighbours'
  states; the benchmark counts missed edges); at least 8 runs; no web view.
