# Network-Dynamics-Engine

UNDE, the Universal Network Dynamics Engine: the simulation core of Complexity
Atlas, for dynamics and extreme events on complex networks.

One idea runs through it: a model is a small declarative **spec** (a dynamic),
run on a **substrate** (a network), by one of 13 generic **engines**. The
catalogue of 323 models comes from the registry workbook bundled with the
package.

**State: Phase 5 of 5 complete; the catalogue is being extended.** 143 models are implemented from their source papers
and verified against known results, with at least one model on each of the 13
engines: epidemics, cascades, random walks and opinion averaging (E1-E3);
ODEs, including oscillators on a network and opinions on a changing network
(E4); point processes (E5); branching (E6); load cascades and the sandpile
(E7); the auction algorithm (E8); queues (E9); percolation (E10); payment
clearing and DebtRank (E11); flocking and bounded-confidence agents (E12);
power flow and fuse networks (E13). Substrates: static networks, two-layer
interdependent networks, networks of groups, activity-driven networks, and no
network at all. Three network problems are solved in `unde.problems`. A web
interface lets you browse all 323 models, build a network, set up an
experiment, watch it run, study the rare outcomes of an ensemble and compare
saved results, with guided walkthroughs for a first visit. Twenty-two models are
blocked on their sources and 158 are not started; `docs/STATUS.md` gives the
state of every model and the reason.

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

## Groups, oscillators, debts, flocks, queues and sandpiles

```python
import unde

# opinions in groups: 70 % support collapses to none in 14 cycles, because ties go against (Galam 2002)
groups = unde.graphs.gatherings(12_000, [0.2, 0.2, 0.2, 0.2, 0.1, 0.1], seed=1)
unde.simulate("Majority rule", groups, initial=8_400, seed=1).scalars["support"]          # 0.0

# oscillators falling into step on a random network
g = unde.graphs.erdos_renyi(1000, mean_degree=10, seed=1)
unde.simulate("Kuramoto", g, coupling=0.5, max_time=50, seed=1).scalars["late_mean_r"]    # 0.95

# who cannot pay? debts as a directed, weighted network (u owes v the weight)
debts = unde.graphs.StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], [4.0, 3.0, 2.0], directed=True)
unde.simulate("Eisenberg–Noe", debts, external_assets=0.5).scalars["n_default"]           # 1

# flocking without a network: 300 particles
unde.simulate("Vicsek", eta=1.0, L=5.0, initial=300, max_steps=500, seed=1).scalars["late_mean_order_parameter"]  # 0.96

# two choices instead of one cut the time in a queue from 9.4 to 2.6 (Mitzenmacher 2001)
unde.simulate("PM-283", servers=100, arrival_rate=0.9, choices=2, max_time=2000, seed=1).scalars["mean_time"]

# avalanches of every size: 2,000 probes of prepared 50 x 50 sandpiles
ens = unde.ensemble("PM-086", unde.graphs.lattice([50, 50], periodic=False), n=2000, seed=1)
ens.scalars["size"].max()        # 1923 sites; 58 % of probes set nothing off
```

Network problems (`docs/problems.md`): `unde.problems.influence_maximization`,
`acquaintance_immunization`, `rumor_centrality`; on the command line
`unde influence` and `unde immunize`.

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
experiment, watch it run, study the result, compare results. The Guides
button offers four step-by-step tours that set everything up for you. Finished runs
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
node web/e2e/flow-mouse.cjs  # browser tests (seven scripts in web/e2e); need Playwright and a running service
uv run --group docs mkdocs serve   # the documentation site
```

## Documents

- `docs/ARCHITECTURE.md` design, interfaces, phase plan
- `docs/DECISIONS.md` library choices and other decisions, with reasons
- `docs/STATUS.md` state of each of the 323 registry models (generated)
- `docs/REGISTRY_ISSUES.md` unreadable sources, registry/source disagreements
- `docs/BENCHMARKS.md` measured performance
- `docs/models.md` every implemented model: rule, parameters, source, tests (generated)
- `docs/problems.md` influence maximization, immunization, source detection

No licence has been chosen yet.
