# AutoUNDE: model compatibility (D21) and model calibration (D22)

Simulation-based inference (D24), which gives a posterior for the same models, is in
[SIMULATION_BASED_INFERENCE.md](SIMULATION_BASED_INFERENCE.md).

USDE asks two questions of a time series that looks like a dynamical process on a
population or network:

1. **Which verified UNDE models could describe it, and why not?** — D21, a filter on
   recorded properties.
2. **What parameter values make a given model reproduce it, how well are they
   determined, and how well does the fitted model forecast?** — D22, calibration.

Compatibility is a filter, not evidence of fit. A compatible model is one whose
recorded properties do not contradict the form of the data; only calibration (and
model comparison) can say whether it fits. Every fitted model is a *candidate
description of these data*, not an established mechanism.

Code: `src/usde/inference/compatibility.py` (D21), `src/usde/inference/calibration/`
(D22: `models.py` adapters, `fit.py` fitting and uncertainty, `identifiability.py`,
`engine.py`), `src/usde/observation/` (observation models), `src/usde/inference/demos.py`
(demos with known answers), `src/usde/inference/sbi.py` (interface only, see
[SIMULATION_BASED_INFERENCE.md](SIMULATION_BASED_INFERENCE.md)).

## D21 — AutoUNDE model compatibility

`compatibility(profile, schema, registry=None, specs=None, *, graph_available=False,
candidates=())` returns a `CompatibilityReport`. The engine (`CompatibilityEngine`,
task `compatibility`) profiles the dataset, applies the rules and returns the
compatible entries as ranked result candidates (evidence status `candidate`, with a
placeholder expression that only names the model) and the whole report in
`details["report"]` (plus `details["markdown"]`).

Entries: every UNDE model that is implemented and verified (it has a `ModelSpec` in
`unde.models.catalogue.SPECS`), the USDE reference systems `km-sir` and `km-seir`
(kind `reference`) and the stored candidates of the data root (kind `candidate`).
The rules read only recorded fields — the registry row (`time`, `state_type`,
`randomness`, `family`, `domains`, `claimed_substrates`, `key_parameters`), the
`ModelSpec` (`params`, `substrates`) — and the data profile. No registry row or spec is
changed (a test checks this).

Rules, in order; a compatible entry lists every rule it passed with what was checked,
an incompatible entry the first rule it failed:

| rule | passes when |
|---|---|
| R1 time | the model evolves in time (registry `time` Continuous, Discrete or Event-driven) and the data have a time column. Static models and algebraic candidates fail. |
| R2 series | the data have at least one numeric column besides the time column. |
| R3 values | count-like state types (Binary, Multi-state, Count, Categorical, Event) aggregate to numbers or fractions of nodes or events, so every series must be non-negative. Continuous, Position and Mixed states may take any real value. |
| R4 substrate | `ModelSpec.substrates` contains `none` (no network needed) or `static` (a static graph; without a graph dataset only a mean-field or graph-family assumption is possible, noted on the entry). Models needing only multilayer, temporal, adaptive or higher-order substrates fail (USDE reads static graphs only). A network-ode candidate needs a graph dataset. |

Ranking of compatible entries (a convenience, not a measure of fit): (1) D22 can
calibrate it now (PM-003, PM-005, `km-sir`, `km-seir`, ode candidates) first; (2) the
data's values match the model's state type (non-negative integer or fraction data with
a count-like state, real-valued data with a continuous state) before a mismatch;
(3) kind (UNDE, reference, candidate); (4) id.

D21 options: `graph_dataset` (a stored graph that goes with the data),
`graph_candidate` (a D16 `graph-generator` candidate that stands in for a graph),
`include_candidates` (default true), `data_root`.

With `graph_candidate` and no graph dataset, static-network models pass R4 with the
reason "fitted graph from candidate X (a generator fit, not the observed network)", the
note that D22 and D24 can run on `network = fitted:X`, and the warning `fitted-graph`. A
candidate of any other kind is refused. Stochastic models that D22 can calibrate also get
the note that D24 gives a posterior from single seeded realisations.

## D22 — Model calibration

### Models (adapters)

Every adapter implements `CalibrationModel`: `param_names`, finite search `bounds`
with their origin (`bound_origin`), `fixed`, `deterministic`, and
`simulate(theta, t, rng_seed)` returning latent states as **fractions of the
population** on a uniform grid.

| option `model` | adapter | parameters |
|---|---|---|
| `reference:km-sir`, `reference:km-seir` | `ReferenceODE` | the system's rates and `i0` (initial infectious fraction; start `S = 1 - i0`, `I = i0`) |
| `candidate:<id>` | `CandidateODE` (a stored ode candidate) | the candidate's named parameters, and `i0` when its states include `S` and `I` and no `initial_values` are given |
| `unde:PM-003` (SIR), `unde:PM-005` (SEIR) | `UndeStochastic` | `beta`, `gamma` (and `sigma`); with mean-field `beta_mf` replaces `beta` |

ODEs are integrated with `usde.simulation` (LSODA). UNDE models are simulated with
`unde.ensemble`: the latent trajectory is the mean of `n_realisations` seeded
realisations, with **common random numbers** — the same seeds for every parameter
value — so that differences between parameter values are not masked by Monte Carlo
noise. The number of initially infectious nodes is the option `initial`.

### Networks: known versus unknown

| option `network` | what is simulated | what the result states |
|---|---|---|
| `known:<graph dataset id>` | the network model on the given graph | the parameters are conditional on that graph; the graph was given, not inferred |
| `mean-field` (default for UNDE models) | the well-mixed ODE (`km-sir`/`km-seir`) with `beta_mf = beta x mean degree`; the stochastic network model is not simulated | the network is not identified; per-edge `beta` is not reported unless `mean_degree` is given (then as `beta_per_edge_implied`, conditional on the well-mixed assumption) |
| `graph-family:<generator>` (`erdos_renyi`, `barabasi_albert`, `watts_strogatz`, `random_regular`) with `graph_args` ranges | realisation `r` runs on its own graph drawn (seeded) from the family, arguments drawn uniformly from the ranges | nuisance sampling: the parameters are conditional on the family; the network is not identified |
| `fitted:<candidate id>` (a D16 `graph-generator` candidate; any undirected WP-S2 generator) | realisation `r` runs on a graph rebuilt from the candidate's fitted spec with seed `SeedSequence([seed, r])` | the parameters are conditional on the fitted generator (warning `network-assumed`); the network is not identified |

**Policy: a network is never reported as identified.** `details["network_approach"]`
always names the approach and what it assumes, and the identifiability report repeats
it.

### Observation model

`usde.observation.ObservationModel` states how latent fractions become the observed
numbers, applied in this order:

1. quantity — `prevalence` (level of `I`), `removed` (level of `R`), `cumulative`
   (cumulative incidence: the drop of `S` since the start, or a cumulative flow `C`),
   `incidence` (new infections per aggregation interval);
2. delay — `none`, `fixed` (lag in time units), or `gamma` (mean, sd; discretised on
   the grid, tail truncated and renormalised so that cases are conserved);
3. aggregation — `step`: incidence is summed over the interval of length `step`
   ending at each observation time; levels are point values;
4. scale — population `N` times reporting fraction `rho` (fittable with `fit_rho`);
5. noise — `poisson`, `negative-binomial` (dispersion `k`, fittable), `gaussian-log`
   (sd of `log(1 + y)`, fittable) or `none` (Gaussian with the variance profiled out:
   least squares).

`log_likelihood` is tested against `scipy.stats`; `sample` is seeded. The engine maps
columns to quantities with the option `observed` (`{column: quantity}`), or by name
(`I`/`prevalence`/`infectious`, `cases`/`incidence`/`new_cases`,
`cumulative`/`cumulative_cases`, `R`/`removed`). Every result contains the full
observation model used per column, with fitted values filled in
(`details["observation_model"]`).

The model starts at `t0` (option; default: the first observation time minus the
incidence step, so that the first day's incidence is the new infections of that day).

### Search bounds and their origin

Every free parameter has finite search bounds, recorded in `details["bounds"]` with
their origin:

* user option `bounds`;
* UNDE `ParamSpec` lower/upper where finite (a lower bound of 0 is replaced, because
  rates are searched on a log scale);
* where the `ParamSpec` has no upper bound (PM-003/PM-005 rates), a data-derived
  bound: rates from `0.01 / span` (slower changes nothing visible within the data) to
  `10 / median sampling step` (faster acts within a tenth of a step);
* stated defaults: `i0` from 1e-6 to 0.5; a candidate parameter from its stored
  `low`/`high`, else its stored value divided and multiplied by 100; observation
  parameters `rho` 0.01–1, `k` 0.1–1e4, `sd` 0.01–3.

### Fitting

Objective: the negative log-likelihood (NLL) of the training observations, summed over
columns. Parameters with a positive lower bound are searched on a log scale.

* deterministic models — a Latin-hypercube screen of the box, then L-BFGS-B from the
  best `n_starts` points (SciPy);
* stochastic models — a scrambled Sobol random search of `n_search` points
  (`scipy.stats.qmc`), then bounded Nelder–Mead from the two best points, on the
  common-random-numbers objective. No other optimiser is used.

### Intervals, profiles and identifiability

* Profile likelihood per free parameter: each side is walked outward from the estimate
  (steps tripling, up to the search bound), re-optimising the other parameters. The
  95 % interval is where the profile is within 1.92 NLL units (half the chi-square
  quantile with one degree of freedom) of its minimum; its ends are located by Brent's
  method (deterministic) or linear interpolation (stochastic). An end that reaches a
  search bound is marked (`low_at_bound`, `high_at_bound`).
* **Flat test**: a profile is flat when it rises by less than 1.92 over the whole
  search range on at least one side of the estimate.
* Identified: not flat and no interval end at a bound. Not identified: flat, or an
  interval reaching a bound (the data bound the parameter on one side only).
* Strongly correlated pairs: |r| > 0.9 in the normal approximation (inverse
  central-difference Hessian of the NLL, log scale for positive parameters).
* Identifiable combination: the early-epidemic growth rate `r`, with its own profile
  (the transmission parameter solved from `r` at each point):
  `r = beta S0 - gamma` (km-sir and mean-field), `r` solving
  `(r + sigma)(r + gamma) = sigma beta S0` (km-seir), `r = beta (<k^2>/<k> - 2) - gamma`
  for PM-003 on a known network or a graph family (pair approximation for a locally
  tree-like network; not computed for PM-005 on a network).

`identifiability_report(result)` collects these (`details["identifiability"]`), and
the engine adds a serious warning for flat profiles.

### Predictive band and forecast

* Blocked split: the fit uses the observation times up to the `split` fraction (default
  0.75); the rest is held out. `details["forecast"]` has the held-out times, observed
  values, predictions (expected values at the estimate) and errors (RMSE, MAE, RMSE
  relative to the mean observed value).
* Posterior-predictive band (`details["predictive"]`): parameter draws from the normal
  approximation (or independent normals with the profile-interval widths when the
  Hessian is not usable), each simulated — for stochastic models one realisation per
  draw with its own seed, so the band includes the variability between realisations —
  and passed through the observation noise; the 5–95 % quantiles form a 90 % band. The
  empirical coverage of the held-out observations is reported.

### Result

`details` keys of a D22 result: `calibration` (the `CalibrationResult` record:
estimates, objective value, intervals and their method, profiles, correlations,
observation models, bounds, seeds, number of realisations, runtime, optimiser,
warnings), `identifiability`, `network_approach`, `observation_model`, `predictive`,
`forecast`, `bounds`, `model`. Result candidates: one equation per state for ODE models
(with the fitted parameters), a placeholder naming the model for stochastic network
models. The engine reads stored candidates and graph datasets from the data root given
by the option `data_root` (the run context carries no data root), else the default data
root.

Options: `model`, `network`, `graph_args`, `n_nodes`, `mean_degree`, `observed`,
`population`, `rho`, `fit_rho`, `noise`, `dispersion`, `fit_dispersion`, `sd`, `fit_sd`,
`delay`, `delay_lag`, `delay_mean`, `delay_sd`, `step`, `t0`, `initial`,
`initial_values`, `n_realisations`, `n_starts`, `n_search`, `n_draws`, `split`,
`fixed`, `bounds`, `profiles`, `seed`, `data_root`. Inside an experiment the data
root is the experiment store's own; an option `data_root` that names another directory
is refused (USDE decision D-18).

## Residuals

Every D22 result carries residual diagnostics (observed minus expected value) on the
fitting block: Shapiro–Wilk p, lag-1 autocorrelation and the Spearman correlation of
|residual| with the expected value. With Poisson or negative-binomial noise the spread
grows with the expected value by design, so that correlation is expected there.

## Demos (tests with known answers)

`usde.inference.demos` generates synthetic data with a known truth, stores it like an
upload and runs the D22 engine on it; the engine never sees the truth.

* `demo_known_network` — PM-003 on an Erdős–Rényi graph built with
  `usde.synthetic.build_graph`, simulated with `unde.ensemble` (the synthetic factory
  simulates SIR only on a complete graph), observed as daily incidence and daily
  prevalence with Poisson noise (reporting fraction 1); PM-003 is calibrated on the
  stored graph.
* `demo_unknown_network` — the same data without the network: mean-field fit, and
  optionally a graph-family fit, with the identifiability report.
* `demo_early_identifiability` — km-sir observed as daily incidence only until 1 % of
  the population has been infected: beta and gamma are not separately identified, the
  growth rate is.

Tolerances are stated in the test files. Results (estimates, runtimes) are produced
by running the tests and are not copied into this document.

## Model arena (D27)

`usde arena DATASET --target I` (or `POST /api/usde/model-selection/jobs`, or Arena
mode on the Discover page) runs several contestants on one dataset:

* `d11` — symbolic regression of the target on time;
* `d12` — system identification on the fitting block, simulated forward from the first
  observed state;
* `reference:km-sir`, `reference:km-seir`, `unde:PM-003`, `unde:PM-005`,
  `candidate:<id>` — calibrated by D22 with the options given in `calibration`;
* `sbi:<any of those models>` — a D24 posterior on the fitting block (options in `sbi`),
  predicted by the posterior-predictive median.

Option `network` (for example `fitted:<D16 candidate>`) is passed to every D22 and D24
contestant; giving it in `calibration` as well is refused, and `sbi` may not set `model`,
`network` or `forecast_times`.

Every contestant is fitted on the same blocked split (the first `split` share of the
distinct times, default 0.75) and ranked by the RMSE of the target on the held-out
block. There is no composite score (USDE decision D-19). Contestants within 5 % of the
best are marked tied; failed contestants are listed with their error and not ranked.

Pattern scores (`details.arena.pattern_scores`): each contestant also gets the held-out
block's peak time, peak value, final size and growth rate, observed against predicted,
with the error. D24 contestants also say whether the observed pattern lies inside their
2.5–97.5 % posterior-predictive band. Each pattern is ranked on its own by absolute
error; the patterns are never combined, and the RMSE ranking is unchanged.
The report has an Arena section with the table and the ranking rule.

## Limitations

* Calibration fits the parameters of a given model; it cannot establish that the model
  is the mechanism.
* Stochastic models are fitted to the mean of seeded realisations; the likelihood
  ignores the variability between single realisations (in particular their timing),
  so the profile intervals of stochastic models are optimistic and need not contain the
  true values; the predictive band includes that variability. Daily incidence alone
  did not determine beta and gamma of PM-003 separately in our exploratory runs (the
  fit drifted to small gamma); the known-network demo therefore observes incidence and
  prevalence.
* The early-epidemic test uses a window up to 1 % infected: with a window up to about
  10 % (and even a few percent), the depletion of susceptibles already bounded beta from
  above within the default search range in our exploratory runs.
* Profile intervals rely on the chi-square approximation; with few observations, or
  parameters at a search bound, they are approximate.
* Mean-field fits of network data misstate per-edge rates; graph-family fits are
  conditional on the family and its argument ranges.
* The arena compares contestants on one dataset and one split; a win is not evidence
  that the model is the mechanism.
* Only km-sir, km-seir, ode candidates and UNDE PM-003/PM-005 can be calibrated.
* Simulation-based inference (D24) gives posteriors whose coverage was checked on one
  setting (SIR on a known BA graph); Bayesian inference with a likelihood (D23) is
  proposed, not implemented
  ([SIMULATION_BASED_INFERENCE.md](SIMULATION_BASED_INFERENCE.md)).
