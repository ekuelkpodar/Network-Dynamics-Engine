# UNDE

UNDE, the Universal Network Dynamics Engine, is the simulation core of
Complexity Atlas: a library and a web interface for dynamics and extreme
events on complex networks.

One idea runs through it. A model is a small declarative **spec** (a
dynamic), run on a **substrate** (a network, or none), by one of 13 generic
**engines**. The catalogue of 323 models comes from the registry workbook that
ships with the package; a model is implemented only from a source paper that
was actually read, and counts as verified only when its tests against known
results pass.

- [Getting started](getting-started.md): install, first runs from Python and
  the command line.
- [Web interface and guides](web-interface.md): browse the models, build a
  network, run and compare experiments, follow a guided walkthrough.
- [Implemented models](models.md): what each one does, its parameters and
  where every default comes from, its source and its verification tests.
- [Status of all 323 models](STATUS.md): verified, blocked, or not started
  and why.
- [Rare and extreme outcomes](extremes.md): heavy tails, return levels, early
  warning, basin stability, rare-event simulation.
- [Problems on top of models](problems.md): influence maximization,
  immunization and other tasks that use the models.
- [Python API](api.md), [Architecture](ARCHITECTURE.md),
  [Decisions](DECISIONS.md), [Benchmarks](BENCHMARKS.md),
  [Registry issues](REGISTRY_ISSUES.md).

## What to trust

Every implemented model names the paper it was built from, the equations
used, and the tests that check it. Where a paper is silent and a choice had
to be made, the choice is listed with the model and shown in the interface's
Explain panel. Where a paper could not be read, the model is not implemented
and [STATUS](STATUS.md) says so. Where a statement in a paper could not be
reproduced, [Registry issues](REGISTRY_ISSUES.md) says so.
