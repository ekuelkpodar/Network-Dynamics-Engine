# Symbolic regression (D11)

D11 looks for closed-form equations `y = f(x1, x2, ...)` that describe one numeric
target column of a table or time series in terms of numeric input columns. It is
implemented in `src/usde/discovery/symbolic/` (engine: `engine.py`,
`SymbolicRegressionEngine`), and uses the validation helpers in `src/usde/validation/`
(see [SCIENTIFIC_VALIDATION.md](SCIENTIFIC_VALIDATION.md)).

## What it does

- Runs several search backends on the **training rows only** and collects their
  candidate equations as expression trees (`usde.expressions`) with free constants.
- Refits every candidate's constants, tries simpler variants (each additive term
  removed; exponents snapped to multiples of 1/2), and merges candidates with the
  same structure.
- Ranks the candidates on **validation rows**: a Pareto front of validation RMSE
  against complexity, and one recommendation by a fixed, stated rule.
- Bootstraps the training rows to give intervals for the constants of every front
  member and the share of resamples in which each would have been recommended.
- Checks residuals, physical units (when given), and behaviour beyond the training
  range, and raises warnings for leakage, overfitting, autocorrelated or
  heteroscedastic residuals and unstable recommendations.
- Scores the front members on **test rows** once, after the ranking is fixed.

## What it does not do

- It does not establish that an equation is a physical law, a mechanism or a causal
  relation. Every result has `evidence_status = "candidate"`: an equation that fits
  these data within the stated search space.
- It does not search all possible equations. Templates cover a fixed list of
  families; gplearn and PySR search more widely but are stochastic and limited by
  their budgets. An equation outside the search space (for example
  `a*x**b*exp(-c*x)`, which is no template family) is found only if a genetic search
  happens to find it.
- It fits one target at a time, does not model time derivatives (that is D12/D13),
  and drops rows with missing or non-finite values in the target or inputs.
- It never executes text: backend outputs are converted by walking the backend's own
  objects (gplearn) or with the safe parser `usde.expressions.parse` (PySR).

## Backends

| backend | what it searches | default |
|---|---|---|
| `templates` | a fixed list of common families, fitted by variable projection | on |
| `sparse` | sparse linear combinations of library terms (STLSQ) | on |
| `gplearn` | genetic programming (`gplearn.genetic.SymbolicRegressor`) | on if gplearn is installed |
| `pysr` | PySR's evolutionary search (Julia) | off; see [Enabling PySR](#enabling-pysr) |

A backend that is not installed or not enabled is reported with status
`unavailable` and a reason; a backend that raises an error is reported `failed`
with the error; the other backends still run.

### templates (`templates.py`)

Variable projection: for given nonlinear parameters (a rate, an exponent, a midpoint,
a frequency) the linear coefficients are solved in closed form by least squares, and
`scipy.optimize.least_squares` searches only over the nonlinear parameters, from
several starting values. Families, fitted for each input separately:

| family | form | domain |
|---|---|---|
| linear | `a + b*x` | |
| poly2, poly3 | `a + b*x + c*x**2 (+ d*x**3)` | |
| exp, exp+offset | `a*exp(b*x) (+ d)` | |
| power, power+offset | `a*x**b (+ d)` | `x > 0` on all rows |
| log | `a + b*log(x)` | `x > 0` on all rows |
| inverse | `a + b/x` | `x != 0` on all rows |
| logistic, logistic+offset | `a/(1 + exp(-b*(x - c))) (+ d)` (the 1 is fixed) | |
| sinusoid, sinusoid+offset | `a*sin(w*x + p) (+ d)` | |

Over all inputs together: `linear-all` (`c0 + sum c_i*x_i`, when there is more than
one input) and `power-product` (`c * prod x_i**p_i`, when all inputs are positive and
the target has one sign; initialised from a linear fit of `log|y|` on `log x_i`).

The sinusoid is fitted as `a*sin(w*x) + b*cos(w*x)` with starting frequencies from a
periodogram grid and converted to amplitude and phase. Its frequency is bounded below
by one full period over the sampled range, because a "sinusoid" that sees less than
a period imitates a polynomial with a huge amplitude.

### sparse (`sparse.py`)

Library: the constant, and for each input `x, x**2, x**3, log(x)` (if `x > 0` on all
rows) and `1/x` (if `x != 0` on all rows), plus all products `x_i*x_j`. Columns are
standardised and the target scaled to unit standard deviation, then STLSQ
(sequentially thresholded least squares) is run for each threshold in
`numpy.geomspace(1e-4, 1e2, 80)`. Each distinct support (set of terms kept) is
refitted by ordinary least squares on the unstandardised columns and becomes one
candidate. The core is the reusable function
`stlsq(theta, y, threshold, max_iter=20, ridge=0.0) -> coef`.

### gplearn (`gplearn_backend.py`)

`SymbolicRegressor` with a fixed `random_state` (the run's seed), `n_jobs=1`, and the
function set `add, sub, mul, div, log, sqrt, sin, cos, neg, inv`. It runs one
generation at a time (`warm_start`) so a run can be cancelled between generations;
the result equals one uninterrupted fit. The best program and the next best distinct
programs of the final generation (up to ten in all) are converted by walking
gplearn's program list (its `_Function` objects, integer feature indices and float
constants). gplearn's protected `log` and `sqrt` act on `|x|` and are converted to
`log(abs(x))` and `sqrt(abs(x))`; protected division and inverse become plain `div`
and `inv`, so a converted program differs from gplearn's own only where a
denominator is within 0.001 of zero. Unavailable if gplearn is not installed (it is
in the `symbolic` extra).

### pysr (`pysr_backend.py`)

Off by default (see below). PySR's equation strings are converted by
`pysr_to_expr(equation_text, feature_names)`: PySR operator names (`square`, `cube`,
`neg`, `inv`, `safe_log`, `safe_sqrt`, ...) are mapped to USDE operations, variables
`x0, x1, ...` are renamed to the input names, and the text is read by
`usde.expressions.parse`. Every number becomes a free constant. Any operator outside
the map is refused. `pysr` is never imported at module import time.

## Options

Set in `DiscoveryConfiguration.options` (the configuration's `backends`, `split`,
`split_variable` and `seed` fields are used too).

| option | meaning | default |
|---|---|---|
| `backends` | backends to run; the configuration's `backends` field takes precedence when not empty | `templates, sparse, gplearn` |
| `max_complexity` | largest expression (number of nodes) kept | 40 |
| `n_bootstrap` | bootstrap resamples of the training rows; 0 turns the bootstrap off | 50 |
| `gplearn_population` | gplearn population size | 500 |
| `gplearn_generations` | gplearn generations | 20 |
| `pysr_iterations` | PySR iterations | 40 |
| `max_candidates` | candidates off the Pareto front that are reported (best validation RMSE first) | 30 |
| `seed` | seed for the split, gplearn and the bootstrap | the configuration's `seed` |
| `units` | mapping column name -> unit text, e.g. `{"d": "m", "t": "s", "v": "m/s"}` | none |

## Process

1. **Data.** The target and inputs (all numeric columns other than the target and id
   columns, unless inputs are listed) are taken from the table; a time series is
   sorted by its time column. Rows with a missing or non-finite value are dropped.
2. **Split** 60/20/20 into train, validation and test by `config.split`: `random`,
   `blocked` (contiguous in row/time order) or `extrapolate` (the top 20 % of
   `config.split_variable` is the test set).
3. **Backends** fit on the training rows only. `ctx.report` is called between stages
   and backends, so a cancelled run or an expired deadline stops with `Cancelled`.
4. **Variants.** For each candidate (up to `max_complexity` nodes): the candidate
   refitted, each one-term-removed variant (for a sum of several terms), and the
   variant with exponents within 0.05 of a multiple of 1/2 snapped to that fixed
   value. All constants are refitted on the training rows by
   `scipy.optimize.least_squares` from their current values.
5. **Merge** by structure (`usde.expressions.canonical`), keeping the variant with
   the best validation RMSE. Candidates with non-finite predictions on training or
   validation rows are dropped, and so are candidates containing a `sin` or `cos`
   whose argument spans less than half a period over the training rows (not
   identifiable as periodic).
6. **Pareto front and recommendation** on validation rows (rule below).
7. **Bootstrap** the training rows (`n_bootstrap` resamples): every front member's
   constants are refitted on the resample and scored on the rows not drawn (out of
   bag); the recommendation rule is applied to these out-of-bag errors. The 2.5 % and
   97.5 % percentiles of each constant become `ParameterEstimate.low/high` with
   `method = "bootstrap"`; the share of resamples in which a member would have been
   recommended is its `selection_rate`.
8. **Residual diagnostics** on validation rows for each front member (lag-1
   autocorrelation only for blocked splits and time series).
9. **Units** (when `units` gives the target and at least one input):
   `usde.expressions.check_units`; `units_consistent` is true, false or null
   (undetermined, because fitted constants can carry any units).
10. **Test rows** are scored once, for front members only (`rmse_test`, `r2_test`).
11. **Extrapolation report** (`DiscoveryResult.extrapolation`): for each input, the
    training range and the recommended equation's normalised RMSE (RMSE divided by
    the standard deviation of the training target) on test rows inside and beyond
    that range. With an `extrapolate` split the test rows lie beyond the range of
    the split variable, so this measures extrapolation.

## Ranking rule

Stated verbatim in every result as `DiscoveryResult.ranking_rule`:

> Candidates are ranked on the validation rows only. The Pareto front is the set of
> candidates not beaten on both validation RMSE and complexity (number of expression
> nodes; at equal node count, fewer free constants is simpler). The recommendation is
> the simplest front member whose validation RMSE is within 5 % of the best
> validation RMSE on the front (or within 1e-9 x sd(y) of it, sd of the training
> target); ties go to fewer free constants, then to lower validation RMSE. Test rows
> are scored once, only for front members, after this ranking, and never change it.

## Warnings

| code | when | severity |
|---|---|---|
| `leakage` | an input has \|r\| > 0.999 with the target on training rows (a copy or rescaling of the target makes the equation trivial; a genuinely exact linear law also triggers it) | serious |
| `overfitting` | the recommendation's validation RMSE is more than 1.5 times its training RMSE | warning |
| `autocorrelated-residuals` | \|lag-1 autocorrelation\| of the recommendation's validation residuals > 0.5 | warning |
| `heteroscedasticity` | Spearman test of \|residual\| against the fitted value has p < 0.01; suggests modelling log(target) when the target is positive | warning |
| `unstable-recommendation` | on bootstrap resamples another front member is recommended more often than the recommendation | warning |
| `rows-dropped` | rows with missing or non-finite values were dropped | info |
| `units-incomplete`, `units-unreadable` | the units check was skipped or some units could not be read | info |
| `no-candidates` | no backend produced a candidate with finite validation error | serious |

The two residual-pattern warnings (`autocorrelated-residuals`, `heteroscedasticity`) are
not raised when the recommendation's validation RMSE is at most 1e-9 × sd(target): such
residuals are rounding error of an exact fit and their pattern means nothing. The
overfitting warning likewise needs a validation RMSE above 1e-6 × sd(target).

## Benchmark

`src/usde/benchmarks/symbolic_recovery.py` runs D11 on nine seeded cases with known
equations (linear, quadratic, exponential, power law, logistic, sinusoid, the
interaction `x1*x2`, inverse square, and the hard case `a*x**b*exp(-c*x)`), and
reports whether the recommended equation (and any front member) has the true
structure, compared with SymPy after replacing every float constant by one symbol,
plus the normalised RMSE inside and beyond the sampled range.

```
python -m usde.benchmarks.symbolic_recovery --quick   # templates + sparse, eight cases
python -m usde.benchmarks.symbolic_recovery           # all nine cases, with gplearn
```

Results are printed as a Markdown table; none are copied into this document by hand.

## Enabling PySR

PySR searches in Julia. It is an optional extra (`unde[pysr]`) and stays off until
`USDE_ENABLE_PYSR=1` is set; until then the `pysr` backend reports status
`unavailable` with the reason, and nothing imports `pysr` (its first import installs
Julia packages).

### In a container

`Dockerfile.usde` builds an image with Python 3.13, uv, Julia (installed with juliaup,
version pinned by the build argument `JULIA_VERSION`) and `unde[usde,pysr]`. The build
runs `python -c "import pysr"`, so PySR's Julia packages are inside the image:

```sh
docker build -f Dockerfile.usde -t unde-usde .
docker run --rm unde-usde uv run pytest tests/usde -m pysr -o addopts=""
```

The workflow `.github/workflows/usde-pysr.yml` does the same on GitHub Actions, by hand
(`workflow_dispatch`) and weekly.

### On your own machine

```sh
curl -fsSL https://install.julialang.org | sh      # juliaup
juliaup add release                                # or a pinned version, e.g. juliaup add 1.11.9
uv sync --extra usde --extra pysr
# use this Julia, do not download another; give the real binary, not juliaup's launcher
export PYTHON_JULIAPKG_EXE="$(julia -e 'print(joinpath(Sys.BINDIR, "julia"))')"
uv run python -c "import pysr"                     # first import: installs SymbolicRegression.jl
export USDE_ENABLE_PYSR=1
uv run pytest tests/usde -m pysr -o addopts=""     # the integration test
```

Set `PYTHON_JULIAPKG_EXE` in **every** shell that imports PySR. Without it, juliapkg
downloads the newest Julia into the virtual environment and re-resolves PySR's Julia
environment for that version; switching back then needs
`python -c "import juliapkg; juliapkg.resolve(force=True)"` (seen while setting this up).

PySR's run files (hall of fame, and a pickled checkpoint that USDE never reads) go to a
temporary directory that is removed after the fit, not to `./outputs`.

### The integration test

`tests/usde/test_usde_pysr_integration.py` (marker `pysr`, excluded from the default run
by `tests/usde/conftest.py`) runs D11 with the PySR backend alone on `y = 2.5 x² − 1`
and requires the recommended equation to have that structure, with values within 1 %.
Whether it has been run, and with which versions, is recorded in
[USDE_STATUS.md](USDE_STATUS.md); the backend is `implemented` only if it passed.
