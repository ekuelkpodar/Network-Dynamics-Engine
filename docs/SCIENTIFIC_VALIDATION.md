# Scientific validation in USDE

How USDE engines (first D11, symbolic regression) separate fitting from judging, and
what each validation number means. The helpers are in `src/usde/validation/`:
`split_indices` (`splits.py`), `pareto_front` (`pareto.py`) and
`residual_diagnostics` (`residuals.py`).

## Train, validation and test sets

Every run splits the complete rows three ways, 60 % / 20 % / 20 % by default:

- **train**: the only rows a backend or a refit ever sees;
- **validation**: the rows that rank candidates and choose the recommendation;
- **test**: rows held back until the ranking is fixed.

`split_indices(n, kind, seed, values=None, fractions=(0.6, 0.2, 0.2))` returns the
three sorted index arrays; every row is in exactly one of them.

| kind | how | what it measures |
|---|---|---|
| `random` | a permutation seeded by `seed` | interpolation: error on rows like the training rows |
| `blocked` | contiguous in row order (time order): train, then validation, then test | forecasting; neighbours in time cannot leak between sets |
| `extrapolate` | the rows with the top 20 % of `values` (one input, `config.split_variable`) are the test set; the rest are split randomly 75/25 into train and validation | behaviour beyond the fitted range of that input |

Use `blocked` for time series: with a random split, autocorrelated neighbours of a
training row sit in the validation set and make every candidate look better than it
is. Use `extrapolate` when the equation will be used beyond the observed range.

## Pareto front

Each candidate has a validation RMSE and a complexity (number of nodes in its
expression tree; at equal node count, fewer free constants counts as simpler).
`pareto_front(points)` returns the indices of the points that no other point beats
on both counts. Ties are handled deterministically: of identical
`(error, complexity)` pairs only the one with the lowest index is kept, and points
with a non-finite error are never on the front. Every equation off the front is both
less accurate and no simpler than some equation on it.

## Recommendation rule

From the front, the recommendation is the simplest member whose validation RMSE is
within 5 % of the best validation RMSE on the front (or within 1e-9 times the
standard deviation of the training target, so that exact fits on noiseless data
compare as equal). Ties go to fewer free constants, then to lower validation RMSE.
The rule is written into every result (`DiscoveryResult.ranking_rule`). It prefers
parsimony on purpose: a slightly better fit bought with extra terms is usually noise
being fitted.

## Bootstrap

With `n_bootstrap` resamples (default 50) of the training rows, drawn with
replacement from a generator seeded by the run's seed:

- each front member's constants are refitted on the resample, starting from the
  fitted values; the 2.5 % and 97.5 % percentiles over resamples are reported as
  `ParameterEstimate.low` and `high` with `method = "bootstrap"`;
- each refitted member is scored on the rows not drawn (out of bag), and the
  recommendation rule is applied to these out-of-bag errors. The share of resamples
  in which a member would have been recommended is its `selection_rate`.

A low selection rate for the recommendation, or another member chosen more often
(warning `unstable-recommendation`), means that the data do not decide between the
candidates; the choice should be made on other grounds (theory, units,
extrapolation).

## Residual diagnostics

`residual_diagnostics(residuals, fitted, ordered)` on the validation rows of each
front member:

- **Shapiro-Wilk p** of normality, on up to 5000 points (an evenly spaced subsample
  beyond that, so the result is deterministic). A small p says the errors are not
  Gaussian; least-squares fits and intervals remain usable but are less efficient.
- **lag-1 autocorrelation**, only when `ordered` (blocked splits and time series); in
  arbitrary row order it has no meaning. A value above 0.5 in magnitude means
  structure is left in the errors (warning `autocorrelated-residuals`).
- **Spearman correlation of |residual| with the fitted value** and its p-value. A
  p below 0.01 means the error spread changes with the size of the prediction
  (warning `heteroscedasticity`; modelling `log(target)` often removes it).

## Test-set discipline

- Backends and all refits (variants, merges, bootstrap) use training rows only.
- Ranking, the Pareto front and the recommendation use validation rows only.
- Test rows are scored once, only for Pareto-front members, after the ranking. Off-front
  candidates have no test score.
- No decision depends on test rows: the D11 test suite corrupts the test targets
  (permuted, scaled and shifted) and checks that the candidates, their order, the
  front, the recommendation, the constants and the selection rates are unchanged,
  while the test scores change.
- The extrapolation report uses test rows too, so it is likewise computed after the
  ranking and only describes the already chosen recommendation.

Every candidate is a *candidate* (`evidence_status = "candidate"`): passing these
checks shows that an equation describes these data well and generalises to held-out
rows of the same kind, not that it is the true mechanism.
