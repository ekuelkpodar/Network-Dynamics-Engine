# Getting started

## Install

UNDE needs Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```
git clone <this repository> && cd Network-Dynamics-Engine
uv sync                      # the library and the command line
uv sync --extra api          # also the web service
```

## A first run

```python
import unde

g = unde.graphs.erdos_renyi(10_000, mean_degree=8, seed=1)

run = unde.simulate("SIR", g, beta=0.3, initial=5, seed=42)   # one realisation
run.scalars                      # cascade size, peak, duration
run.series["I"]                  # infected over time
run.node["first_activation_time"]

ens = unde.ensemble("SIR", g, beta=0.3, n=500, seed=42)       # 500 independent runs
ens.summary()["cascade_size"]    # mean, standard error, median, min, max
sizes, prob = ens.ccdf("cascade_size")
```

A model is named by its registry ID (`"PM-003"`) or its name (`"SIR"`).
`unde.models.get("SIR")` returns its spec; `print(unde.explain("SIR", g, beta=0.3))`
describes it in plain language and says where this network's threshold lies.

Parameters without a default must be given: the library does not invent
values. `unde.explain` lists each parameter and whether its default comes
from the source paper or was chosen here, and why.

## Reproducing a run

Every run takes an explicit seed and stores its full configuration, the
network's recipe and fingerprint, and the versions of the libraries used. The
result is the same for any number of threads.

```python
run.save("out/sir")                    # manifest.json and arrays.npz
print(unde.to_python(run.config))      # a script that repeats the run
again = unde.rerun(run.config)         # the same numbers
```

## Networks

```python
unde.graphs.erdos_renyi(10_000, mean_degree=8, seed=1)
unde.graphs.barabasi_albert(10_000, 3, seed=1)
unde.graphs.watts_strogatz(10_000, 6, 0.1, seed=1)
unde.graphs.lattice((100, 100))
unde.graphs.power_law_configuration(30_000, gamma=3.0, seed=1)
unde.graphs.interdependent(50_000, mean_degree_a=4, mean_degree_b=4, seed=1)   # two layers
unde.graphs.read_edgelist("links.txt")
unde.graphs.from_networkx(G)
```

Models of a whole population take no network:

```python
unde.simulate("Bass Diffusion", max_time=20).series["sales"]
unde.ensemble("Galton–Watson", offspring=(0.2, 0.3, 0.5), n=10_000, seed=1).summary()["extinct"]
```

## Command line

```
uv run unde models list --implemented
uv run unde models show SIR
uv run unde explain SIR
uv run unde run SIR -g erdos_renyi:n=10000,mean_degree=8 -p beta=0.3 --seed 1
uv run unde ensemble SIR -g erdos_renyi:n=20000,mean_degree=8 -p beta=0.3 -n 100 --graph-seed 1
uv run unde run PM-024 --max-time 20        # a model without a network needs no -g
uv run unde status                          # run the verification tests, report every model
uv run unde bench                           # the reference benchmark
```

## Checks

```
uv run pytest          # unit, property and verification tests
uv run ruff check .
uv run mypy src
```
