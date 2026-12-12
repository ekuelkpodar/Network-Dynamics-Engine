# Rare and extreme outcomes

The `unde.extremes` package works on any sample of outcomes, usually a scalar
of an ensemble. Each estimator is verified on synthetic data with a known
answer (see [Architecture](ARCHITECTURE.md), section 15).

```python
import unde
from unde import extremes

g = unde.graphs.erdos_renyi(10_000, mean_degree=8, seed=1)
ens = unde.ensemble("SIR", g, beta=0.14, n=20_000, seed=1)
sizes = ens.scalars["cascade_size"]

fit = extremes.fit_power_law(sizes, n_boot=100)   # exponent, start of tail, intervals, p-value
extremes.compare(sizes, fit, "lognormal")        # is another family a better description?
extremes.fit_gpd(sizes).return_level(100_000)    # the 1-in-100,000 outcome, with an interval
```

| Question | Function |
|---|---|
| Is the tail a power law, and with what exponent? | `fit_power_law`, `compare` |
| How large is the 1-in-m outcome? | `fit_gpd(...).return_level(m)`, `fit_gev` |
| Is a time series approaching a transition? | `early_warning` |
| What share of disturbances ends in a system-wide cascade? | `model_basin_stability`, `basin_stability` |
| How likely is an event too rare to see by brute force? | `model_rare_event`, `multilevel_splitting` |

```python
# probability that 60 nodes are infected at once below the epidemic threshold:
# about 1e-9, out of reach of brute force
extremes.model_rare_event("SIR", g, {"beta": 0.1}, target=60, n_levels=12, n=1000)

# share of random 1-to-50-node disturbances that end in a network-wide cascade
extremes.model_basin_stability("Watts Cascade", g, initial_count=(1, 50), threshold=0.5)
```

A fitted tail says what the data are consistent with, not what the system
must do: a return level beyond the number of runs is an extrapolation and is
labelled as such in the interface, and a level larger than the network is
labelled as impossible.

On the command line: `unde tail RESULT_DIR`, `unde rare`.
