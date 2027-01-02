# Network Dynamics Engine

**UNDE**, the Universal Network Dynamics Engine, simulates things that spread,
fail, synchronise or pile up on networks: epidemics, rumours, bank defaults,
power-grid blackouts, opinions, traffic, avalanches. It is the simulation core
of Complexity Atlas. You can use it three ways: as a Python library, from the
command line, or through a web interface that takes you from picking a model
to studying its rare outcomes. A discovery layer, USDE, works the other way
round: it starts from your data and proposes candidate equations and models
for it.

![Live run: an epidemic spreading over a random network](docs/screenshots/live-run.png)

New in the Discover step: upload a network and ask which process could have built it.

![Discover, Network structure: the recommended generator, the random forest's second opinion and how every generator did](docs/screenshots/discover-structure.png)

## Contents

- [The idea](#the-idea)
- [What is in the catalogue](#what-is-in-the-catalogue)
- [A tour of the web interface](#a-tour-of-the-web-interface)
- [Install and try the library](#install-and-try-the-library)
- [Rare and extreme outcomes](#rare-and-extreme-outcomes)
- [USDE: discovery from data](#usde-discovery-from-data)
- [Checks](#checks)
- [Documents](#documents)

## The idea

Models of spreading on networks number in the hundreds, but they fall into a
small number of kinds. UNDE does not have one simulator per model. Instead:

- a **spec** is a short declarative description of a model: its states, its
  rule, its parameters, and the paper it comes from;
- a **substrate** is what the model runs on: a static network, two
  interdependent layers, a network of groups, a network that changes in time,
  or no network at all for models of a whole population;
- an **engine** is a generic simulator for one kind of rule. There are 13.

Every run takes an explicit seed, stores its full configuration and library
versions, and gives the same result for any number of threads.

## What is in the catalogue

The catalogue is a registry workbook of 579 models, bundled with the package.
Each model is implemented from its source paper and counts as done only when a
test reproduces a known result: an exact solution, a closed form, or a number
from the paper.

| State | Models |
|---|---|
| Implemented and verified | 368 |
| Blocked: the source could not be read, or disagrees with the registry | 208 |
| Not started: added to the registry on 2026-12-17, to be built in batches | 3 |

A blocked model has no code at all. Nothing is filled in by guesswork;
`docs/STATUS.md` gives the state of every model and the reason, and
`docs/REGISTRY_ISSUES.md` lists each source problem.

| Engine | Kind of dynamics | Verified | Examples |
|---|---|---|---|
| E1 | Discrete states on nodes | 91 | SI, SIS, SIR, SEIR, majority rule, q-voter, Hopfield network, leader election, snapshots |
| E2 | Cascades and activation | 23 | Independent Cascade, Linear Threshold, Watts cascade, Gai–Kapadia |
| E3 | Linear operators, walks and consensus | 33 | random walk, Friedkin–Johnsen, quantum walk, gossip averaging |
| E4 | ODEs and mean-field | 86 | Bass diffusion, Kuramoto, swing equation, Hodgkin–Huxley, replicator dynamics |
| E5 | Point processes | 17 | Hawkes process, HawkesN, SEISMIC, renewal-equation epidemic |
| E6 | Branching and trees | 10 | Galton–Watson, urn with triggering, Yule meme variants, fitness wave, recursive-incentive recruitment |
| E7 | Load and flow | 10 | Motter–Lai, Bak–Tang–Wiesenfeld sandpile, fiber bundle, OPA power grid, Coulomb stress transfer, elastoplastic flow |
| E8 | Flow optimisation | 5 | auction algorithm, metabolic flux cascade, push-relabel maximum flow, graph pebbling, risk-sharing network |
| E9 | Queueing and particles | 23 | supermarket model, TASEP, zero-range process, order book |
| E10 | Structure and percolation | 24 | site, bond, k-core, explosive and clique percolation, interdependent failure, liquid democracy |
| E11 | Fixed-point clearing | 9 | Eisenberg–Noe, DebtRank, Rogers–Veraart, fire-sale clearing, network bargaining, sovereign-bank doom loop, LRU cache networks |
| E12 | Agent-based | 30 | Vicsek, Hegselmann–Krause, Deffuant–Weisbuch, naming game, minority game, garbage can model, technology evolution |
| E13 | Network solves | 7 | DC and AC power flow, random fuse network, Physarum flow network, Hughes crowd flow, mean field game on a graph, epithelial vertex model |

`docs/models.md` describes every implemented model: its rule, parameters,
source and tests. Three network problems are solved in `unde.problems`:
influence maximization, immunization and finding the source of a rumour.

## A tour of the web interface

```
uv sync --extra api          # or --extra usde to include the Discover step
cd web && npm install && npm run build && cd ..
uv run unde serve            # then open http://127.0.0.1:8000
```

Seven numbered steps run down the left side of the page (across the top on a
narrow window), in the order you would work. Each step says in a few words
what it is for, then shows what you chose there, such as the model's name or
the network's size, and turns into a tick once it is done. Steps 1 to 6 simulate
models from the catalogue; the screenshots follow one example through all six:
the SIR epidemic model on a random network of 10,000 nodes. Step 7, Discover,
works the other way round: it starts from your own data and looks for equations
and models that describe it.

### 1. Models

Browse and search all 579 models, or narrow the list to the ones that can be
run, and read about any one of them. A verified model shows its rule in plain language, its
parameters with their meaning and limits, the paper it was implemented from,
and how it was checked. A blocked model shows why it is blocked.

![Model explorer with the SIR model selected](docs/screenshots/models.png)

### 2. Network

Build the network the model will run on: generate one from a standard recipe,
such as a random graph, or bring your own as a list of links. The page reports
the number of nodes and links, the mean and largest degree and the share of
nodes in the largest connected part, warns if the network is in separate
pieces, and draws the degree distribution, so you can see what you built
before running anything on it.

![Network builder with a 10,000-node random network](docs/screenshots/network.png)

### 3. Experiment

Set the parameters and the starting condition, then choose a single run to
watch or many runs to get distributions. Each parameter says where its default
comes from: the source paper, a value chosen by UNDE with the reason, or none. The "What to expect"
panel works out what theory says before you run, for example whether the
infection rate is above or below the epidemic threshold on this network.

![Experiment builder: parameters, starting condition and what to expect](docs/screenshots/experiment.png)

### 4. Live run

Watch a single run unfold. Nodes are coloured by state, the curves on the
right follow the count in each state, and you can pause, step or stop. The
picture at the top of this page is the same view part-way through an epidemic.

![Live run with the network and the state curves](docs/screenshots/live-run.png)

### 5. Results

Every finished run is saved and listed here. For an ensemble the page shows
the spread of outcomes, then looks at the large and rare ones: the tail of the
distribution on log axes with a fitted power law, and a table that says
whether a power law is really a better description than the alternatives.

![Results: spread of outcomes and the tail of the distribution](docs/screenshots/results.png)

### 6. Compare

Tick saved results to set them side by side. The page lists the settings that
differ between them, overlays their distributions on one chart, and gives a
summary table with the difference of means and its standard error. Here the
only difference is the infection rate, above and near the epidemic threshold.

![Compare: two ensembles, what differs and their tails overlaid](docs/screenshots/compare.png)

### 7. Discover

Upload a table (CSV, TSV, JSON or Parquet) or a network (an edge list,
GraphML, GEXF or GML). The page first assesses it, with findings such as gaps,
outliers or a periodic component and the engines worth trying next, then
offers three modes for tables and one for networks. Everything Discover finds is labelled
**candidate (not a verified UNDE model)** and never enters the catalogue; each
run is stored with its provenance and links to a full report.

**Equation** searches for a formula y = f(x) with several methods (templates,
sparse regression, genetic programming, and PySR when enabled). Candidates are
ranked on held-out rows, and the simplest one within 5 % of the best error is
recommended. Here the data follow y = 2.5 x² − 1, and that is the
recommendation:

![Discover, Equation mode: candidate formulas ranked on held-out rows](docs/screenshots/discover-equation.png)

**Dynamics** identifies differential equations dx/dt = f(x) from time series.
Each candidate system is simulated forward and scored on a later block of the
data it was not fitted on. On noisy predator–prey data it recovers the
Lotka–Volterra terms with coefficients close to the true 1, −0.5, −0.6 and 0.2:

![Discover, Dynamics mode: candidate systems with the recommended pair](docs/screenshots/discover-dynamics.png)

Any candidate can be simulated next to the data it came from:

![The recommended system simulated beyond the observed data](docs/screenshots/discover-simulate.png)

**Arena** fits several models to the first part of a series and ranks them by
one number, their error on the rest; there is no combined score. Contestants
include symbolic regression, system identification, a calibrated SIR or SEIR
ODE and UNDE's stochastic SIR and SEIR. Errors within 5 % of each other are
reported as a tie, and the page reminds you that one held-out block of one
dataset does not prove a model correct:

![Discover, Arena mode: four models ranked by held-out error](docs/screenshots/discover-arena.png)

**Network structure** asks which process could have built a network (D16).
Upload a list of links and the page first summarises the network: size,
degrees, clustering, path length, communities and whether the degrees follow a
power law. Then pick the generators to compare (random links, preferential
attachment, small world, power-law degrees, communities, random regular) and
how hard to look:

![Discover, Network structure: the network at a glance and the generators to compare](docs/screenshots/discover-network.png)

Each generator is fitted to the network and used to simulate look-alike
networks. A generator is **accepted** when the network's patterns fall inside
the range its simulations produce, and the simplest accepted one is
recommended. An ABC random forest, trained on simulated networks, gives a
second opinion next to it; it compares the shape of the network only (the raw
mean degree is left out, see decision D-23) and never overrides the
recommendation. When the two disagree the page says so. In the screenshot at
the top of this page the network was built by preferential attachment: the
forest names it, while the pattern check accepts only the power-law
configuration model, which shares its degree distribution. The table shows
where each generator falls short, and the fitted parameters and missed
patterns are listed for the recommendation.

### Guides

The Guides button offers four step-by-step tours for a first visit. Each one
sets up a complete example for you and explains every screen as it goes.

![Guides panel with four tours](docs/screenshots/guides.png)

### Explain

The Explain button describes the current model in plain language: how it
works step by step, what each parameter means, and what to look at in the
results. A second tab holds a glossary.

![Explain panel for the SIR model](docs/screenshots/explain.png)

### Dark theme

Everything is available in a light and a dark theme and works from the
keyboard alone.

![A finished run in the dark theme](docs/screenshots/dark-theme.png)

Finished runs are kept in `~/.unde` (change with `--data-dir`). For front-end
development run `npm run dev` in `web/` next to `unde serve`.

## Install and try the library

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

## USDE: discovery from data

USDE is a discovery layer on top of UNDE (package `usde` in the same repository). It
reads a dataset, assesses its quality, and searches for equations that describe it.
Everything it finds is a **candidate (not a verified UNDE model)**; it never changes
UNDE's catalogue. Install its extras with `uv sync --extra usde`.

```
uv run usde dataset import data.csv          # store a file; the version is its SHA-256
uv run usde dataset profile data             # quality findings and suggested engines
uv run usde discover symbolic data --target y --input x
uv run usde experiments list                 # every run, with provenance
uv run usde report EXPERIMENT_ID --format html -o report.html
uv run usde engines list                     # capabilities D01-D40 and their real status
uv run usde discover dynamics data --time-column t   # D12: dx/dt = f(x) (needs --extra dynamics)
uv run usde discover compatibility data      # D21: which UNDE models could describe the data
uv run usde discover calibrate data --model reference:km-sir   # D22: fit a model to a series
uv run usde arena data --target I            # D27: compare models on one held-out block
uv run usde synthetic generate --system lotka-volterra --id lv --noise 0.01   # known answer, truth kept apart
uv run usde candidates list                  # candidate models (never verified UNDE models)
uv run usde bench --dynamics --network       # recovery benchmarks (docs/BENCHMARKS_DISCOVERY.md)
```

In the web interface step 7, [Discover](#7-discover), does the same: upload,
assessment, then the Equation, Dynamics or Arena mode. See
`docs/USDE_STATUS.md` for what is built and `docs/USDE_ARCHITECTURE.md` for how.

## Checks

```
uv run pytest          # unit, property and verification tests
uv run ruff check .
uv run mypy src
uv run unde status --write docs/STATUS.md
uv run unde bench
cd web && npm run build      # type-checks and builds the front end
uv run pytest tests/usde   # USDE tests
node web/e2e/flow-mouse.cjs  # browser tests (flow-structure.cjs covers network structure) (scripts in web/e2e); need Playwright and a running service
uv run --group docs mkdocs serve   # the documentation site
```

## Documents

- `docs/ARCHITECTURE.md` design, interfaces, phase plan
- `docs/DECISIONS.md` library choices and other decisions, with reasons
- `docs/STATUS.md` state of each of the 579 registry models (generated)
- `docs/REGISTRY_ISSUES.md` unreadable sources, registry/source disagreements
- `docs/BENCHMARKS.md` measured performance
- `docs/models.md` every implemented model: rule, parameters, source, tests (generated)
- `docs/problems.md` influence maximization, immunization, source detection
- `docs/USDE_STATUS.md`, `docs/USDE_ARCHITECTURE.md`, `docs/USDE_DECISIONS.md` the USDE discovery layer
- `docs/EXPANSION.md` the expansion toolkit (`unde lab`): topology fixtures, walks, Markov chains, reliability, queues, stock-flow, events, graph transport, evaluation benchmarks and the freight-hub experiment

No licence has been chosen yet.
