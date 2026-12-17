# USDE roadmap: research tracks

The later phases of the USDE brief (hybrid models, foundation models, the
network-dynamics foundation model, the research agent) are **research tracks**, not
build items. Each has a written question, a small pilot, a success metric measured
against a named simpler baseline, a compute cap, and a go/no-go decision that is
recorded in [USDE_DECISIONS.md](USDE_DECISIONS.md) before any further work. The brief
numbers these as Phases 8–12; the brief is not in the repository, so the tracks are
listed by name.

Rules for every track:

* **No GPU or cloud spend without the owner's approval.** The caps below are for CPU
  work on one development machine; a track that needs more stops and asks.
* **No downloads of weights or datasets without approval**, and only after the licence
  is checked on the publisher's page.
* Results come from code in this repository, with the benchmark harness of the
  relevant package; a pilot that fails is reported like one that succeeds.
* A "go" means: build the capability to the same standard as D11/D12 (tests,
  refusals, warnings, benchmark rows, documentation). A "no-go" records why and closes
  the track until new evidence appears.

| track | capabilities | question | pilot | success metric and baseline | compute cap | decision |
|---|---|---|---|---|---|---|
| Hybrid mechanistic–learned models | D31 | Does a small learned correction to a mechanistic model (e.g. SIR with a neural term for time-varying contact) forecast held-out data better than the mechanistic model alone? | Synthetic SIR with a known time-varying beta from the synthetic-data factory; one correction architecture; blocked split. | Held-out forecast error at least 20 % lower than the calibrated mechanistic model (D22) **and** than D12's sparse model, on at least 3 of 3 seeds, without worse behaviour beyond the training range. | 4 CPU-hours | pending |
| Scientific foundation models (grid data) | D34 | Would a grid-field model such as Walrus serve any USDE user? USDE's data are tables, time series and networks. | None until a dataset of continuum fields on regular grids is in scope; then a read-only adapter on one The Well-format example. | Forecast error below a persistence baseline and a DMD baseline (D32) on held-out time steps. | 0 until approved; then 2 CPU-hours, no GPU | pending (scope limited by [SCIENTIFIC_FOUNDATION_MODELS.md](SCIENTIFIC_FOUNDATION_MODELS.md)) |
| Network-dynamics foundation model | D35 (ND2-style adapter interface in WP6) | Does a pretrained network-dynamics model recover network edges and dynamics terms better than USDE's sparse-regression engines? | With an approved checkpoint: graph diffusion and Kuramoto on ER and BA graphs from the synthetic-data factory, the same cases as the network benchmark. | Edge PR-AUC and term recovery above D15 and D14 on the same cases and seeds; runtime reported. | 4 CPU-hours; GPU only with approval | pending (checkpoint not downloaded) |
| Research agent | D37–D40 | Can an orchestrating agent choose engines and experiments that a user would otherwise choose by hand, without overstating evidence? | Scripted tasks over synthetic datasets with known answers: the agent picks engines, runs them, and writes a report. | Correct engine choice and correct final claim on at least 8 of 10 tasks, against a fixed rule-based recommender (the profiling recommendations); zero claims beyond the evidence labels. | 2 CPU-hours plus any language-model API cost approved in advance | pending |

Further capabilities in the catalogue (`usde engines list`) are built as ordinary work
packages, not research tracks, when they are scheduled.
