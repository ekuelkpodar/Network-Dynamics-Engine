# Simulation-based inference (D23, D24): PROPOSED, not implemented

Status: **PROPOSED, not implemented.** USDE has no Bayesian or simulation-based
(likelihood-free) inference method, and no dependency on the `sbi` package or any other
inference library. What exists is the *interface* such a method would call, and the
maximum-likelihood calibration it would complement (D22, see [AUTOUNDE.md](AUTOUNDE.md)).

## The interface that exists

`usde.inference.sbi.Simulator` composes three parts that USDE already has and tests:

1. a calibration model (`usde.inference.calibration.CalibrationModel`): `km-sir`,
   `km-seir`, an ODE candidate, or UNDE PM-003 / PM-005 on a known network, mean-field
   or a graph family; it maps parameters to latent states (population fractions);
2. an observation model per observed column (`usde.observation.ObservationModel`):
   quantity, delay, aggregation, population and reporting fraction, noise;
3. a summary function (default: all observed series concatenated).

```python
from usde.inference.sbi import Simulator
sim = Simulator(model, {"cases": (observation_model, t_obs)}, grid)
x = sim([0.5, 0.2], seed=3)      # one simulated, noisy summary for theta = (beta, gamma)
x0 = sim([0.5, 0.2])             # expected values, no observation noise
```

Every call is seeded: the model's own randomness (stochastic UNDE models) and the
observation noise both come from `seed`. `SimulatorProtocol` states the contract:
`param_names` and `__call__(theta, seed) -> summary`.

## How a method would use it (proposal)

* **Neural posterior estimation** (for example with the `sbi` package): draw `theta`
  from a prior over the calibration model's search bounds (`model.bounds`, whose origins
  are recorded), call the simulator with fresh seeds, train a conditional density
  estimator on the pairs, and evaluate it at the observed summary. Coverage would have
  to be checked with simulation-based calibration before any interval is reported.
* **Approximate Bayesian computation**: accept `theta` whose simulated summary is within
  a tolerance of the observed one; the tolerance and the summary statistics are choices
  that must be reported with the result.
* **Bayesian inference with a likelihood** (D23): the same observation models already
  provide `log_likelihood` for deterministic models; a sampler (for example
  Hamiltonian Monte Carlo) would need a prior and convergence diagnostics.

None of this is built. Adding it needs: a decision on the dependency (licence, size,
whether it pulls in a deep-learning framework), priors stated in the result, tests on
the synthetic epidemics with known parameters, and posterior-coverage checks.

## Why not now

The maximum-likelihood path (D22) already gives profile-likelihood intervals, an
identifiability report and a predictive check; a posterior would add value mainly for
stochastic network models, whose likelihood is not available in closed form and whose
D22 intervals ignore the variability between realisations (see AUTOUNDE.md,
Limitations).
