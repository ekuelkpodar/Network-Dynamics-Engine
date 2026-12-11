# Network-Dynamics-Engine

UNDE, the Universal Network Dynamics Engine: the simulation core of Complexity
Atlas, for dynamics and extreme events on complex networks.

One idea runs through it: a model is a small declarative **spec** (a dynamic),
run on a **substrate** (a network), by one of 13 generic **engines**. The
catalogue of 323 models comes from the registry workbook bundled with the
package.

**State: Phase 4 of 5.** 21 models are implemented and verified against known
results, with eight of the 13 engines: E1 (discrete-state update), E2
(monotone activation), E3 (linear operator), E4 (ODE), E5 (point processes),
E6 (branching), E7 (load redistribution) and E10 (percolation and other
structural processes). Substrates: static networks, two-layer interdependent
networks, and no network at all for whole-population models. A web interface
lets you browse all 323 models, build a network, set up an experiment, watch
it run, study the rare outcomes of an ensemble and compare saved results. See
`docs/STATUS.md` for every model.

## Install and try

```
uv sync
uv run unde models list --implemented
uv run unde models show SIR
uv run unde ensemble SIR -g erdos_renyi:n=20000,mean_degree=8 -p beta=0.3 -n 100 --graph-seed 1
```

```python
import unde

g = unde.graphs.erdos_renyi(10_000, mean_degree=8, seed=1)

run = unde.simulate("SIR", g, beta=0.3, initial=5, seed=42)   # one realisation
run.series["I"], run.node["first_activation_time"], run.events

ens = unde.ensemble("SIR", g, beta=0.3, n=500, seed=42)       # distributions
ens.summary()["cascade_size"]
sizes, prob = ens.ccdf("cascade_size")

run.save("out/sir")                    # manifest.json + arrays.npz
print(unde.to_python(run.config))      # a script that repeats the run
```

Every run takes an explicit seed, stores its full configuration and library
versions, and gives the same result for any number of threads.

## Percolation, cascading failure, and models without a network

```python
import unde

g = unde.graphs.erdos_renyi(100_000, mean_degree=4, seed=1)
unde.simulate("Site percolation", g, occupation=0.5, seed=1).scalars["giant_fraction"]
unde.ensemble("k-core percolation", g, k=3, occupation=0.9, n=100, seed=1).summary()["core_fraction"]

sf = unde.graphs.power_law_configuration(30_000, gamma=3.0, k_min=1, giant_only=True, seed=1)
run = unde.simulate("Motter–Lai", sf, alpha=0.2, attack="highest-load")   # overload cascade
run.scalars["G"]                       # largest component after / before

two = unde.graphs.interdependent(50_000, mean_degree_a=4, mean_degree_b=4, seed=1)
unde.simulate("Interdependent network failure", two, p=0.7, seed=1).scalars["giant_fraction"]

# models of a whole population take no graph
unde.simulate("Bass Diffusion", max_time=20).series["sales"]
unde.ensemble("Galton–Watson", offspring=(0.2, 0.3, 0.5), n=10_000, seed=1).summary()["extinct"]
unde.simulate("HawkesN (SIR-Hawkes)", kappa=5, theta=0.2, population=100, seed=1).events["t"]
```

On the command line a model without a network needs no `-g`:
`uv run unde run PM-024 --max-time 20`.

## Rare and extreme outcomes

```python
import unde
from unde import extremes

g = unde.graphs.erdos_renyi(10_000, mean_degree=8, seed=1)
ens = unde.ensemble("SIR", g, beta=0.14, n=20_000, seed=1)
sizes = ens.scalars["cascade_size"]

fit = extremes.fit_power_law(sizes, n_boot=100)       # exponent, start of tail, intervals, p-value
extremes.compare(sizes, fit, "lognormal")            # is another family a better description?
extremes.fit_gpd(sizes).return_level(100_000)        # the 1-in-100,000 outcome, with an interval

# probability that 60 nodes are infected at once below the epidemic threshold: about 1e-9,
# out of reach of brute force; about 40 s here
extremes.model_rare_event("SIR", g, {"beta": 0.1}, target=60, n_levels=12, n=1000)

# share of random 1-to-50-node disturbances that end in a network-wide cascade
extremes.model_basin_stability("Watts Cascade", g, initial_count=(1, 50), threshold=0.5)

print(unde.explain("SIR", g, beta=0.14))             # the model in plain language
```

Also `extremes.early_warning` for time series. On the command line:
`unde explain`, `unde tail`, `unde rare`.

## Web interface

```
uv sync --extra api
cd web && npm install && npm run build && cd ..
uv run unde serve            # then open http://127.0.0.1:8000
```

Six steps across the top: pick a model, build a network, set up the
experiment, watch it run, study the result, compare results. Finished runs
are kept in `~/.unde` (change with `--data-dir`). The Explain button describes
the current model in plain language and holds a glossary. Everything works from the keyboard, in a light or a
dark theme. For front-end development run `npm run dev` in `web/` next to
`unde serve`.

## Checks

```
uv run pytest          # unit, property and verification tests
uv run ruff check .
uv run mypy src
uv run unde status --write docs/STATUS.md
uv run unde bench
cd web && npm run build      # type-checks and builds the front end
node web/e2e/flow-mouse.cjs  # browser tests (four scripts in web/e2e); need Playwright and a running service
```

## Documents

- `docs/ARCHITECTURE.md` design, interfaces, phase plan
- `docs/DECISIONS.md` library choices and other decisions, with reasons
- `docs/STATUS.md` state of each of the 323 registry models (generated)
- `docs/REGISTRY_ISSUES.md` unreadable sources, registry/source disagreements
- `docs/BENCHMARKS.md` measured performance

No licence has been chosen yet.
