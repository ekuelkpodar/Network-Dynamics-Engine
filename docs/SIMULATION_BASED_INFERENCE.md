# Simulation-based inference (D24): implemented; Bayes with a likelihood (D23): proposed

D24 gives a posterior for the parameters of one epidemic model from an observed time
series, by simulation. It complements D22's maximum-likelihood fit (see
[AUTOUNDE.md](AUTOUNDE.md)): for stochastic network models D22 fits the mean of seeded
realisations, and its profile intervals ignore the variability between realisations. D24
simulates single realisations with observation noise, so its posterior includes it.
Coverage is checked by simulation-based calibration (see the gate below). ABC
rejection passed that check. NPE failed it for β, and its results carry the warning
`npe-coverage-failed`. Design choices
are in decision D-24 of [USDE_DECISIONS.md](USDE_DECISIONS.md).

D23 (a sampler on the observation models' likelihood, for deterministic models) is still
proposed and not built.

## Running it

```
usde discover sbi DATASET --model unde:PM-003 --network known:my-graph \
    --method abc-rejection --n-simulations 20000 --option observed=I --option population=500
```

* The job API takes task `simulation-based-inference` with engine `D24`.
* `--network` takes `known:<graph dataset>`, `fitted:<D16 graph-generator candidate>`,
  `graph-family:<generator>` or `mean-field`.
* `--method` takes `abc-rejection` (default), `abc-smc` or `npe` (needs the `sbi` extra:
  `uv sync --extra sbi`, CPU torch).
* `GET /api/usde/discovery/engines` lists every option. The model and observation
  options are D22's.

## What it does

1. **Simulator.** `usde.inference.sbi.Simulator` composes:
   * a calibration model (`usde.inference.calibration`);
   * an observation model per observed column (`usde.observation`);
   * a summary.

   With `realisation="one"` each call is one seeded stochastic realisation.
2. **Summaries** (`usde.inference.patterns`):
   * the default `patterns`: peak time and value, final size (or the area under the
     prevalence), early growth rate, time to half-peak, and the series at 10 times;
   * or `series`: every observation, as log(1 + y).
3. **Prior.** Uniform or log-uniform per parameter. The default is uniform over the
   adapter's search bounds; override it with the option
   `prior = {"beta": {"dist": "log-uniform", "low": 0.01, "high": 1}}`.
4. **Methods.**
   * **ABC rejection** keeps the nearest 0.5 % of a 20,000-draw reference table
     (MAD-scaled Euclidean distance), with an optional regression adjustment.
   * **ABC-SMC** is population Monte Carlo ABC.
   * **NPE** trains a masked autoregressive flow (`sbi` package) on the same table.
   * The table is cached under `<data root>/sbi-reference/` and reused across datasets
     with the same definition.
5. **Result.** One candidate `sbi-001` with posterior estimates, and `details` that
   record:
   * the posterior: mean, median, 2.5/25/75/97.5 % quantiles, sd, width relative to the
     prior, correlations, and up to 2,000 samples;
   * the prior, model, network approach, observation model, summaries, assumptions and
     seed;
   * the reference table (size, failures, cache hit);
   * the method's own information (tolerance, generations, training epochs);
   * the posterior predictive: 200 realisations, with pattern bands and a check of the
     observed patterns;
   * optionally, a forecast at `forecast_times`.
6. **Warnings:** `few-accepted`, `posterior-at-prior-boundary`, `non-identifiable`,
   `predictive-check-failed`, `npe-unavailable`, and D22's `network-assumed`.

Everything is seeded and deterministic, including across worker counts. Nothing from the
data is executed.

## Calibration check (the gate)

* **Setting:** SIR (UNDE PM-003) on one Barabási–Albert graph (500 nodes, m = 3), with
  5 initial infectious nodes and Poisson-noised prevalence at t = 0..40.
* **Datasets:** 100, with β ~ U(0.04, 0.2) and γ ~ U(0.1, 0.5) drawn from the prior.
* **Pass, per method and parameter:**
  * the central 90 % interval covers the truth in 82–97 of 100 datasets (the 99 %
    binomial region);
  * the simulation-based-calibration rank histogram passes a χ² test at p ≥ 0.01.

Result (commit 0697c3b):

| method | 90 % coverage, β | 90 % coverage, γ | χ² p, β / γ | gate |
|---|---|---|---|---|
| ABC rejection | 87 of 100 | 96 of 100 | 0.93 / 0.60 | pass |
| NPE | 81 of 100 | 82 of 100 | 0.052 / 0.18 | **fail** (β) |
| ABC-SMC (20 datasets, not gated) | 19 of 20 | 20 of 20 | 0.52 / 0.40 | — |
| D22 profile 95 % intervals (not gated) | 10 of 100 (at 95 %) | 15 of 100 (at 95 %) | — | — |

`usde bench --sbi` runs the check. Its tables are in
[BENCHMARKS_DISCOVERY.md](BENCHMARKS_DISCOVERY.md) under "Simulation-based inference
coverage", with ABC-SMC (20 datasets) and D22's interval coverage for comparison.

## Limits

* Results depend on the prior and the summaries; both are recorded in each result.
* The gate covers one model on one known graph. Other networks, models and observation
  models are tested for function, not for calibration.
* With `fitted:` and `graph-family:` networks, the posterior is conditional on the
  assumed generator. The network itself is not inferred.
* NPE's intervals for β were too narrow in the gate. Use ABC rejection where coverage
  matters, until NPE passes the check.
* NPE needs the `sbi` extra, which installs PyTorch (about 830 MB on disk, CPU build).
* ABC-SMC costs tens of thousands of simulations per dataset, and no table is shared
  between datasets.
