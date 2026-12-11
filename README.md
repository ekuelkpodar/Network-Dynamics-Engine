# Network-Dynamics-Engine

UNDE, the Universal Network Dynamics Engine: the simulation core of Complexity
Atlas, for dynamics and extreme events on complex networks.

One idea runs through it: a model is a small declarative **spec** (a dynamic),
run on a **substrate** (a network), by one of 13 generic **engines**. The
catalogue of 323 models comes from the registry workbook bundled with the
package.

**State: Phase 1 of 5.** 13 models are implemented and verified against known
results, on static networks, with engines E1 (discrete-state update), E2
(monotone activation) and E3 (linear operator). There is no web interface
yet. See `docs/STATUS.md` for every model.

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

## Checks

```
uv run pytest          # unit, property and verification tests
uv run ruff check .
uv run mypy src
uv run unde status --write docs/STATUS.md
uv run unde bench
```

## Documents

- `docs/ARCHITECTURE.md` design, interfaces, phase plan
- `docs/DECISIONS.md` library choices and other decisions, with reasons
- `docs/STATUS.md` state of each of the 323 registry models (generated)
- `docs/REGISTRY_ISSUES.md` unreadable sources, registry/source disagreements
- `docs/BENCHMARKS.md` measured performance

No licence has been chosen yet.
