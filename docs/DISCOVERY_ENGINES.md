# Discovery engines: forty capability labels, ten packages

The capability catalogue (`usde.discovery.catalogue`) lists forty IDs, D01–D40. They are
**capability labels**, not forty modules: they differ greatly in size, and many will
share code. Each row has a `package` field naming one of ten real packages, and a
truthful status: `implemented` only with a working engine and passing tests,
`experimental` with the reason, `proposed` otherwise.

| package | what belongs there | code |
|---|---|---|
| `statistics` | profiling, dependence, causal discovery, change points, distributions, decomposition, anomalies, projections, clustering, feature relevance | `usde.profiling` (profiling is a function, not an engine) |
| `equations` | symbolic regression | `usde.discovery.symbolic` |
| `dynamics` | system identification, ODE/PDE discovery | `usde.discovery.dynamics`, `usde.derivatives` |
| `networks` | network dynamics discovery, reconstruction, structure, temporal and higher-order inference, sources, hidden nodes | see [NETWORK_DISCOVERY.md](NETWORK_DISCOVERY.md) |
| `calibration-and-inference` | AutoUNDE compatibility, calibration, Bayesian and simulation-based inference, identifiability, data assimilation | see [AUTOUNDE.md](AUTOUNDE.md) |
| `model-selection` | the model arena, information criteria and cross-validation | see [AUTOUNDE.md](AUTOUNDE.md) |
| `extremes` | extreme-value analysis and early-warning signals; wraps `unde.extremes` rather than re-implementing it | none yet |
| `learning` | hybrid mechanistic-learned models, Koopman/DMD, reservoir computing, foundation-model adapters | none yet; see [SCIENTIFIC_FOUNDATION_MODELS.md](SCIENTIFIC_FOUNDATION_MODELS.md) |
| `synthetic-data` | ground-truth datasets from reference systems and UNDE models | `usde.synthetic`, `usde.reference` |
| `knowledge` | literature linking, hypothesis generation, experiment design, the research agent | none yet; research track in [USDE_ROADMAP.md](USDE_ROADMAP.md) |

## The catalogue as built

The tables below are the output of `usde engines list --markdown` and are regenerated
from the code, not edited by hand.

<!-- generated: usde engines list --markdown -->
### `statistics`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D01 | Data profiling | proposed | table, time-series, network | no engine; profiling is built as the function usde.profiling.profile (`usde dataset profile`). |
| D02 | Dependence analysis | proposed | table, time-series | not built yet |
| D03 | Causal discovery | proposed | table, time-series | not built yet |
| D04 | Change-point detection | proposed | time-series | not built yet |
| D05 | Distribution fitting | proposed | table | not built yet |
| D06 | Time-series decomposition | proposed | time-series | not built yet |
| D07 | Anomaly detection | proposed | table, time-series | not built yet |
| D08 | Dimensionality reduction | proposed | table | not built yet |
| D09 | Clustering | proposed | table | not built yet |
| D10 | Feature relevance | proposed | table | not built yet |

### `equations`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D11 | Symbolic regression | implemented | table, time-series | templates, sparse and gplearn backends tested; PySR backend tested by the pysr integration test (needs Julia). |

### `dynamics`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D12 | System identification | implemented | time-series | PySINDy and built-in STLSQ backends tested on Lotka-Volterra, SIR and Lorenz-63; weak form experimental. |
| D13 | ODE and PDE discovery | proposed | time-series | not built yet |

### `networks`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D14 | Network dynamics discovery | implemented | network, time-series | built-in STLSQ on a known graph, tested on graph diffusion and Kuramoto on Erdos-Renyi graphs; task network-and-dynamics (unknown graph too, alternating D15 and D14) passed its check on small diffusion and Kuramoto networks; backend gnn-sr (torch) recovers the diffusion coupling, not Kuramoto's (see docs/NETWORK_DISCOVERY.md) |
| D15 | Network reconstruction | implemented | time-series | tested on graph diffusion and Kuramoto on Erdos-Renyi graphs (see docs/NETWORK_DISCOVERY.md) |
| D16 | Community and structure inference | implemented | network | structure model selection over seven fitted generators: pattern-oriented acceptance, parsimony and an ABC random-forest second opinion; tested on six undirected generators at n = 500; graph-tool nested SBM is an interface only (unavailable); growth-rule GP (task growth-rule-discovery) recovered a constant rule on 5 of 5 ER graphs but linear preferential attachment on only 3 of 5 BA graphs: its gate failed. The Laplacian renormalization group (task laplacian-rg) gave the expected verdict on 5 of 5 graphs of each of four classes; its gate failed on the 3D-lattice specific heat (1.86, not 1.5). |
| D17 | Temporal network inference | implemented | time-series | one switch found within 5 % of the record and edge F1 >= 0.9 in both segments on 5 of 5 seeds for graph diffusion and Kuramoto (20 nodes, Erdos-Renyi, noise 0 and 1 %), and no switch on 5 of 5 controls each; gate passed (docs/BENCHMARKS_DISCOVERY.md, temporal network inference) |
| D18 | Higher-order interaction inference | implemented | time-series | every triangle found with pairwise edge F1 >= 0.9 on 5 of 5 seeds for higher-order Kuramoto and simplicial contagion (15 nodes, Erdos-Renyi plus 8 random triangles, noise 0 and 1 %), and pairwise-suffices with no triangle on 5 of 5 controls each; gate passed (docs/BENCHMARKS_DISCOVERY.md, higher-order interaction inference) |
| D19 | Source localisation | proposed | network, time-series | not built yet |
| D20 | Hidden-node inference | implemented | time-series | gate not passed (D-30): one hidden node found in 4-5 of 5 seeds and no false source on controls; two hidden nodes in 0-2 of 5 (merged into one source or driven nodes mixed) |

### `calibration-and-inference`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D21 | AutoUNDE model compatibility | implemented | table, time-series | four written rules over registry rows, ModelSpecs and the data profile; a D16 fitted graph can stand in for an observed one; tested. |
| D22 | Model calibration | implemented | time-series | deterministic and stochastic calibration tested on synthetic epidemics (known network, mean-field, early-epidemic identifiability). |
| D23 | Bayesian inference | proposed | time-series | not built yet |
| D24 | Simulation-based inference | implemented | time-series | ABC rejection, ABC-SMC and NPE (optional `sbi` extra) for the D22 models; ABC rejection passes simulation-based calibration on SIR on a BA graph (100 datasets); NPE failed it for β and carries the warning `npe-coverage-failed`. |
| D25 | Identifiability analysis | proposed | time-series | not built yet |
| D26 | Data assimilation | proposed | time-series | not built yet |

### `model-selection`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D27 | Model arena | implemented | time-series | tested on a synthetic network epidemic with all four default contestants and a D24 contestant; per-pattern held-out scores. |
| D28 | Information criteria and cross-validation | proposed | table, time-series | not built yet |

### `extremes`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D29 | Extreme-value analysis | proposed | table, time-series | not built yet |
| D30 | Early-warning signals | proposed | time-series | not built yet |

### `learning`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D31 | Hybrid mechanistic-learned models | proposed | time-series | not built yet |
| D32 | Koopman and DMD | proposed | time-series | not built yet |
| D33 | Reservoir computing | proposed | time-series | not built yet |
| D34 | Scientific foundation model adapters | proposed | array | not built yet |
| D35 | Network-dynamics foundation model | proposed | network, time-series | not built yet |

### `synthetic-data`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D36 | Synthetic data factory | proposed | time-series | no engine; the synthetic factory is built as usde.synthetic (`usde synthetic generate`). |

### `knowledge`

| id | capability | status | data kinds | note |
|---|---|---|---|---|
| D37 | Literature linking | proposed | table, time-series | not built yet |
| D38 | Hypothesis generation | proposed | table, time-series | not built yet |
| D39 | Experiment design | proposed | table, time-series | not built yet |
| D40 | Research agent | proposed | table, time-series | not built yet |

