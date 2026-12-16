# System identification (D12)

D12 looks for sparse systems of ordinary differential equations `dx/dt = f(x)` that
describe the numeric state columns of a time series. It is implemented in
`src/usde/discovery/dynamics/` (engine: `engine.py`, `SystemIdentificationEngine`;
libraries: `library.py`; backends: `sindy_backend.py` and `builtin.py`; delay
embedding: `embedding.py`) and uses the derivative estimators in `src/usde/derivatives/`.
Forward simulation uses `usde.simulation.ode` (`ode_rhs`, `integrate`).

Benchmark numbers are not written in this document; they are produced by running
`usde bench --dynamics`.

## What it does

1. Sorts the rows by the time column, drops rows with missing values (warning
   `rows-dropped`) and splits the samples in time order: the first 60 % are the
   **training** block, the next 20 % the **validation** block, the last 20 % the
   **test** block. D12 always uses this blocked split, whatever the configuration's
   `split` says (the split summary records this).
2. Estimates `dx/dt` of every state **on the training block only** (see
   [Derivatives](#derivatives)).
3. Evaluates a library of candidate terms (see [Libraries](#libraries)) on the
   training block and fits sparse models over a grid of thresholds with the chosen
   backend; a support refinement adds further candidates (see
   [Candidate systems](#candidate-systems)).
4. Simulates every candidate system forward over the validation block and ranks the
   candidates by one stated metric (see [Ranking](#ranking-rule)), with a Pareto front
   of validation error against the number of active terms.
5. Scores the recommendation once on the test block, computes inclusion probabilities
   of each term by bootstrap / ensemble fits, and raises the warnings below.

Every equation has `evidence_status = "candidate"`: a system consistent with these
data within the stated library, not a law of nature, a mechanism or a causal claim.

## Data and objective

- Data kind `time-series` with a numeric time column. Tables without a time column,
  networks and arrays are refused.
- `objective.task = "dynamics"`; `objective.time_column` (default: the data schema's
  time column); `objective.states` (default: every numeric column other than the time
  column and id columns).
- State names must be identifiers other than `t` that do not end in `_i` or `_j`
  (they become variable names in expression trees).
- At least 30 complete rows; fewer than 100 rows gives a compatibility warning.
- The time column must not repeat a value.

## Options

| option | meaning |
|---|---|
| `backend` | sindy (PySINDy, default when installed) or builtin-stlsq. `configuration.backends` with one entry overrides it. |
| `derivative` | savgol (default), spline, fd or tv: how dx/dt is estimated on the training block |
| `resample` | true to let savgol and tv run on irregular samples by resampling (default false) |
| `library` | polynomial (default), fourier, polynomial+fourier or custom |
| `degree` | largest polynomial degree, 1 to 3 (default 2) |
| `fourier_frequencies` | number of frequencies of the fourier library, 1 to 5 (default 1) |
| `custom_terms` | list of term expressions over the state names, e.g. `['x*sin(y)']`; with library custom they are the library (plus a constant), otherwise they are added to it |
| `optimizer` | stlsq (default) or sr3 (sindy backend only) |
| `threshold` | one sparsity threshold (scaled units, below); default: a grid of 30 thresholds from 0.001 to 10 (geometric), chosen by validation |
| `refine` | true (default) to add the per-state best-subset refinement candidates; ignored with a fixed threshold or the weak form |
| `ensemble` | true (default) for bootstrap / ensemble-SINDy inclusion probabilities of each term |
| `ensemble_models` | number of bootstrap models, 5 to 200 (default 20) |
| `weak_form` | true for weak-form SINDy (sindy backend, polynomial library, uniform grid; experimental; default false) |
| `weak_domains` | number of weak-form subdomains, 10 to 1000 (default 100) |
| `embedding` | Takens delay embedding of a single state: `{"dimension": 2..10, "lag": samples >= 1}` |
| `chaotic` | true, false or "auto" (default): rank on a short horizon plus invariant statistics |
| `seed` | random seed of the ensemble; default the configuration's seed |

Unknown options are refused. The same table is served by the engine's metadata
(`DiscoveryEngineSpec.options`).

## Derivatives

`usde.derivatives.estimate_derivative(t, x, method, *, resample=False, window=None,
lam=None, alpha=None)` returns a `DerivativeEstimate` (`values`, `method`,
`parameters` including the chosen smoothing parameter and how it was chosen,
`noise_sd`, `smoothed`, `warnings`).

| method | what | parameter choice | grid |
|---|---|---|---|
| `fd` | second-order central differences, `numpy.gradient(x, t, edge_order=2)` | none | any (uses the actual times; exact for polynomials of degree two or less) |
| `savgol` | Savitzky-Golay filter (`scipy.signal.savgol_filter`, polynomial order 3, `deriv=1`) | window by exact leave-one-out cross-validation of the smoothed signal: the filter is a local least-squares projection, so the leave-one-out residual at an interior point is `r_i / (1 - h)` with `h` the filter's centre weight; the odd window from 5 up to 20 % of the points with the smallest mean squared leave-one-out residual (over the interior points shared by all windows) is used | uniform |
| `spline` | cubic smoothing spline (`scipy.interpolate.make_smoothing_spline`), differentiated analytically | penalty by generalised cross-validation (GCV, SciPy's built-in choice), with time rescaled to [0, 1] | any |
| `tv` | total-variation-regularised derivative: `TrendFiltered(order=0, alpha)` from the MIT-licensed `derivative` package (installed with PySINDy) | discrepancy principle: the largest `alpha` on a geometric grid of 16 values (scaled by sd(x) x median spacing) whose reconstructed signal has an RMS residual at most 1.1 times the noise estimate | uniform; at most 2000 points |

**Uniform grid rule.** Samples are uniform when every spacing differs from the median
spacing by at most `1e-6` times the median spacing. `savgol` and `tv` refuse irregular
samples with a clear error unless `resample=True`: then the signal is interpolated
with a monotone cubic (PCHIP) interpolant onto a uniform grid with the same number of
points and end points, differentiated there, and the derivative is interpolated back
to the original times; the estimate carries a warning saying so. `fd` and `spline`
work on irregular grids directly. In D12 the option `resample` is passed through.

**Noise estimate.** For each run of five consecutive samples, `c` is the unit vector
orthogonal to all cubic polynomials on those five sample times (on a uniform grid
`c = (1, -4, 6, -4, 1) / sqrt(70)`); `c . x` then has standard deviation `sigma` for
independent noise of standard deviation `sigma` and almost no contribution from a
smooth signal. The estimate is `sigma_hat = 1.4826 x median |c . x|`.

**Warning for finite differences on noisy data.** With `fd`, if the noise carried into
the derivative, `sigma_hat / (sqrt(2) x median spacing)`, exceeds 5 % of the standard
deviation of the derivative estimate, the estimate carries a warning (D12 code
`fd-noisy`).

## Libraries

Each term is an expression tree (`usde.expressions`) with a label; both backends use
the same definitions (`library.build_library`):

- `polynomial`: every monomial of the states up to `degree`, the constant included,
  in PySINDy's `PolynomialLibrary` order;
- `fourier`: the constant, then `sin(k*s)` and `cos(k*s)` for `k = 1 .. fourier_frequencies`
  and every state `s` (PySINDy's `FourierLibrary` order);
- `polynomial+fourier`: both, the constant once;
- `custom`: the constant and the custom terms. With another library, custom terms are
  appended to it.

Custom terms are parsed with `usde.expressions.parse` over the state names only (no
other names; nothing is evaluated or executed); their numeric literals are structure,
not fitted constants. A custom term identical to a library term is refused.

## Backends

### `sindy`: PySINDy 2.1 (MIT)

Optional extra `dynamics` (`pysindy>=2.1`); imported only inside the backend's
functions. The result records `details["backend"] = {"name": "sindy", "package":
"pysindy", "version": <installed version>, "licence": "MIT", "optimizer", "weak_form"}`.
API calls used:

- `pysindy.SINDy(optimizer=..., feature_library=...)`, `SINDy.fit(x, t=t, x_dot=x_dot,
  feature_names=states)` (D12 passes its own derivative estimate as `x_dot`, scaled per
  state by its standard deviation) and `SINDy.coefficients()`;
- `pysindy.STLSQ(threshold, alpha=1e-6, normalize_columns=True, unbias=True)` or
  `pysindy.SR3(reg_weight_lam, regularizer="L0", relax_coeff_nu=1.0, normalize_columns=True,
  unbias=True)`;
- `pysindy.EnsembleOptimizer(opt, bagging=True, n_models=...)` for inclusion
  probabilities (its bagging draws from NumPy's global generator, which D12 seeds with
  `seed` and restores afterwards);
- `pysindy.PolynomialLibrary`, `pysindy.FourierLibrary`, `pysindy.CustomLibrary` (one per
  custom term, applied to exactly the states the term uses), combined with
  `pysindy.GeneralizedLibrary(..., inputs_per_library=...)`;
- `pysindy.WeakPDELibrary(function_library=PolynomialLibrary(...), spatiotemporal_grid=t,
  K=weak_domains, p=4)` for the weak form.

**Term-by-term conversion.** The fitted model is converted feature by feature: for each
feature of the fitted PySINDy library, the expression tree is built from that
sub-library's definition (`PolynomialLibrary.powers_`; `FourierLibrary`'s frequencies
and sin/cos flags; the custom term's own tree) and multiplied by its coefficient.
PySINDy's printed equations are never read. As a check, the library matrix PySINDy
computes (`transform`) is compared with the matrix evaluated from these trees by
`usde.expressions.evaluate`; a mismatch fails the backend.

### `builtin-stlsq`

The library matrix is evaluated through `usde.expressions.evaluate` on the term trees,
and sparse fits use `stlsq` from D11's `src/usde/discovery/symbolic/sparse.py` (ridge
weight `1e-6` per row on unit-RMS columns, the same as PySINDy's `alpha = 1e-6` on
unit-norm columns). Every support is refitted by ordinary least squares.

### Threshold scaling (both backends)

Every library column is divided by its root mean square on the training block and
every state's derivative by its standard deviation. A threshold `lam` then means: a
term is dropped when its typical contribution (|coefficient| x RMS of the term) is
below `lam` times the spread of that state's derivative. PySINDy normalises columns to
unit L2 norm instead, so D12 passes `lam x sqrt(n)` to it; for SR3 with an L0 penalty,
`reg_weight_lam = (lam x sqrt(n))^2 / 2` with `nu = 1`, which hard-thresholds at the same
level.

## Candidate systems

- **Path:** one candidate system per threshold on the grid (or the one given
  threshold). Systems with identical supports are merged (the first is kept).
- **Refinement** (`refine`, default on): sequential thresholding with one threshold for
  all states can miss the right support when library columns are nearly collinear (a
  conserved quantity such as `S + I + R = 1` makes `I`, `S*I`, `I^2` and `I*R`
  collinear). For each state, the support with the smallest training residual is
  found for every number of terms `k`: exhaustively for every `k` with at most 3000
  subsets, otherwise greedily (forward selection, and backward elimination from every
  support seen on the path and from the full library). For each tolerance `tau` in
  (0, 0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1), every state takes the smallest
  `k` whose residual sum of squares is at most `(1 + tau)` times its smallest one;
  each tolerance gives one candidate system, refitted by least squares.
- All candidates, from the path and the refinement, are ranked together.

## Ranking rule

Verbatim from `usde.discovery.dynamics.RANKING_RULE` (also stored in every result):

> Every candidate system is simulated forward from the observed state at the first
> validation sample and compared with the observed validation block: the validation
> error is the mean over states of RMSE(simulated - observed) / sd(state on the
> training block); a failed or diverging simulation has infinite error. For a chaotic
> system (option chaotic=true, or detected: the best candidate under that error has a
> maximal Lyapunov exponent lambda with lambda x (validation duration) > 2.0) the
> validation error is instead the same normalised error over the first 10 validation
> samples plus the invariant-statistics error (mean over states of (|difference of
> means| + |difference of standard deviations|) / sd on the training block, between a
> simulation over the training plus validation span and the data there). The Pareto
> front is taken over (validation error, number of active terms). The recommendation is
> the front member with the fewest active terms whose validation error is at most
> (1 + 0.1) x the best validation error + 0.005; ties go to the lower validation error.
> The test block is scored once, for the recommendation only, after this ranking.

Simulation details: `scipy.integrate.solve_ivp` with LSODA (`rtol = 1e-6`,
`atol = 1e-9 x` the largest training standard deviation) through
`usde.simulation.ode.integrate`; the right-hand side is built by `ode_rhs` from the
candidate's expression trees. A simulation is stopped as failed when a state leaves
the training range widened by 10 ranges on each side, or after 50 000 right-hand-side
evaluations. The start is the *observed* (noisy) state at the first validation
sample.

### Chaotic systems

With `chaotic = "auto"`, the maximal Lyapunov exponent of the best candidate under the
pointwise error is estimated by two-trajectory renormalisation (Benettin): a
perturbation of size `1e-7 x` the largest training standard deviation is followed for
the validation duration in 10 segments and renormalised after each. If
`lambda x validation duration > 2`, pointwise errors over the whole validation block are
dominated by the exponential separation of trajectories and say little about the
model, so the chaotic metric above is used. Long-horizon pointwise error is never used
for a system treated as chaotic. The invariant-statistics simulation covers the
training plus validation span (at most 2000 samples) from the first training sample.
`details["chaotic"]` records the option, the estimate, the duration and whether the
chaotic metric was used. The test block is then scored on the same short horizon.

## Output

A `DiscoveryResult` with:

- `candidates`: one `CandidateEquation` per state for every Pareto-front system, id
  `sys-<k>-<state>`, `lhs = "d<state>/dt"`, the right-hand side as an expression tree
  (coefficients as free constants), `parameters` named `c_<state>__<term>`,
  `metrics.rmse_train` (derivative fit on the training block) and, for the
  recommendation, per-state validation and test errors; `evidence_status = "candidate"`;
- `recommended_id`: the first equation of the recommended system;
- `ranking_rule`, `split_summary` (blocked, block sizes and time spans), `backends`,
  `warnings`;
- `details`:

| key | content |
|---|---|
| `candidate_model` | `CandidateModel.model_dump()` of the recommended system: kind `ode`, one equation per state, parameters named after terms (`c_<state>__<term>`) with the coefficients as values. `CandidateStore.from_experiment` stores it. |
| `recommended_system`, `recommended_equations` | id of the recommended system and its equation ids |
| `recommended_terms` | `{state: {term label: coefficient}}` of the recommendation |
| `inclusion_probabilities` | `{state: {term label: share of ensemble models with the term}}` (empty when `ensemble` is off or with the weak form) |
| `ensemble` | how the inclusion probabilities were obtained: PySINDy `EnsembleOptimizer` bagging when the recommendation came from a PySINDy threshold, otherwise bootstrap resamples of the training rows with the recommendation's own selection rule (same threshold or tolerance) |
| `pareto` | the front: `[{system, validation_error, n_active}]` |
| `systems` | front systems: id, origin (threshold or tolerance), number of active terms, validation error, equation ids, chaotic sub-errors |
| `all_systems` | every candidate system with its validation error and whether it is on the front |
| `derivative` | per state: method, chosen parameters, noise estimate, warnings |
| `noise_ratio` | per state: noise estimate / sd on the training block |
| `backend` | name, package, version, licence, optimizer |
| `library` | kind, degree, frequencies, custom terms, term labels |
| `thresholds`, `refinement` | the threshold grid used and whether the refinement ran |
| `chaotic` | see above |
| `validation`, `test` | per-state normalised errors of the recommendation; the test policy |
| `ranking_metric` | the metric used, in words |
| `embedding` | variable, dimension and lag (only with `embedding`) |
| `states`, `time_column` | as used |

## Warnings

| code | when | threshold |
|---|---|---|
| `partial-observation` | one state and no delay embedding; or the recommendation's pointwise validation error is poor (states may be unobserved, or the library may lack terms) | always for one state; error > 0.5 |
| `non-identifiable` | the library is nearly collinear on the training block: condition number of the unit-RMS library, or highly correlated pairs of non-constant terms, or terms identically zero | condition number > 1e5; Pearson abs(r) > 0.999 |
| `few-samples-per-term` | training samples per active term of the recommendation | fewer than 10 |
| `high-noise` | noise estimate / sd of the state on the training block | above 10 % |
| `fd-noisy` | finite differences on noisy data (see Derivatives) | noise in the derivative > 5 % of its sd |
| `derivative` | other derivative notes (for example resampling) | - |
| `uninformative-validation` (serious) | holding the state constant at its first validation value is within the recommendation tolerance of the best candidate: the validation block hardly changes, or no candidate predicts it | the recommendation tolerance |
| `no-candidates` (serious) | no candidate could be simulated over the validation block | - |
| `rows-dropped` (info) | rows with missing values were dropped | - |
| `embedding` (info) | the states are delay coordinates | - |
| `experimental` (info) | weak form used | - |

## Delay embedding

With `embedding = {"dimension": d, "lag": L}` and exactly one state `x` on a uniform
grid, the states become `x, x_lag<L>, ..., x_lag<(d-1)L>` (`x(t - kL dt)`); the first
`(d - 1) L` rows are dropped. Each delay coordinate gets its own derivative estimate.
A model found this way describes the delay coordinates, not the unobserved states of
the original system (warning `embedding`).

## Weak form (experimental)

With `weak_form = true` (sindy backend, polynomial library without custom terms,
uniform grid), PySINDy's `WeakPDELibrary` integrates the states against test functions
on `weak_domains` subdomains, so no pointwise derivative is estimated. Thresholds are
applied to unit-norm columns with unscaled targets (unlike the default path), the
refinement and the inclusion probabilities are not computed, and candidates are ranked
by the same forward simulation. It is tested on Lotka-Volterra only and is marked
experimental.

## Tests

`tests/usde/test_usde_derivatives.py`, `tests/usde/test_usde_dynamics_recovery.py`,
`tests/usde/test_usde_dynamics_engine.py`: exactness of `fd` on quadratics, accuracy of
the smoothers on `sin(t)` with and without noise, irregular grids, the noise estimate;
exact structure (right terms, no extras) of Lotka-Volterra and Kermack-McKendrick SIR
from `usde.synthetic.generate` data at 1 % additive noise for seeds 0, 1, 2 with the
default configuration and both backends, and of noise-free Lorenz-63, with coefficient
tolerances stated in the test file; every warning; determinism; cancellation;
compatibility refusals; option validation; optional dependencies missing; the stored
candidate model; and an AST check that the engine never imports `usde.synthetic`.

## Limitations

- Finds candidate systems consistent with these data; it cannot establish that a
  system is the mechanism or that it is causal.
- Only autonomous systems `dx/dt = f(x)` with `f` a sparse sum of library terms;
  inputs `u(t)` are not used.
- Terms outside the library are never found; a missing state can only be compensated
  by a delay embedding, which gives a model of the delay coordinates.
- Ranking needs a validation block in which the system still changes. A system that
  has settled by the last 40 % of the samples (for example an epidemic observed long
  after its peak) gives a validation block that a constant fits as well as any
  candidate; D12 then raises `uninformative-validation`, and the recommendation is not
  meaningful. Choose a time window in which the dynamics continue.
- With a conserved quantity (a constant sum of states) the library is collinear and
  equivalent systems exist; the selected form is the sparsest one the ranking prefers,
  not a unique answer.
- Derivative estimates bias coefficients when the sampling is coarse or the noise high;
  the simulation starts from a noisy observed state.
- The ensemble gives inclusion probabilities, not coefficient intervals.
- Weak-form SINDy is experimental.
