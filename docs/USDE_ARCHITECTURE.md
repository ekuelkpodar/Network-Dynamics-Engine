# USDE architecture

USDE is the discovery layer on top of UNDE: it takes data, proposes equations and
models that could describe them, and checks them against held-out data. Everything it
produces is a **candidate (not a verified UNDE model)**. UNDE's verified catalogue
(the registry, `unde.models.SPECS`, the verification tests) is never changed by USDE;
promotion of a candidate to an UNDE model is a manual process described in
[CANDIDATE_MODELS.md](CANDIDATE_MODELS.md).

## Layout

```
src/usde/
  schemas.py        Pydantic records (extra fields forbidden, schema_version, non-finite -> null),
                    including CandidateModel and InferredEdge
  storage.py        data root, ID checks, SHA-256, atomic writes
  expressions/      validated expression trees: nodes, safe parser, evaluator,
                    serialisation, LaTeX/infix/SymPy export, unit checks
  ingestion/        readers for tables, arrays and networks, with size and safety limits
  datasets.py       DatasetStore: content-addressed versions, metadata, previews
  profiling/        DataProfile: quality findings, relations, time and network structure
  structure/        structure fingerprint of a graph (WP-S1, D-21): fingerprint.py (record,
                    pattern vector, distance), tails.py (degree tails incl. truncated power
                    law), motifs.py (triads, graphlets, rewired nulls, rich club), netlsd.py
                    (heat trace), store.py (cache per dataset version), _graph.py (igraph);
                    generators.py, sbm.py, ensemble.py (generator fits, bootstrap and
                    ensembles, WP-S2, D-22); selection.py (acceptance and parsimony),
                    abc_rf.py (ABC random-forest second opinion), graph_tool_nsbm.py
                    (optional nested SBM) (WP-S3, D-23); growth.py (growth processes),
                    growth_gp.py (genetic programming of growth rules), growth_select.py
                    (behavioural equivalence, known forms, pattern check) (WP-S5, D-25)
  reference/        reference systems with exact properties (systems.py) and
                    UNDE-backed trajectories (unde_systems.py)
  synthetic/        synthetic datasets with hidden manifests (generator.py)
  candidates.py     CandidateStore: candidate models, never in UNDE's catalogue
  simulation/       ODE integration of expression trees (ode.py), candidate simulation
  derivatives/      finite differences, Savitzky-Golay, smoothing spline, total variation
  observation/      observation models: incidence, prevalence, reporting, delays, noise
  discovery/
    base.py         DiscoveryEngine protocol, RunContext (progress, cancel, deadline, data root)
    catalogue.py    capability catalogue D01-D40 with truthful statuses and packages
    symbolic/       D11 symbolic regression (templates, sparse STLSQ, gplearn, PySR)
    dynamics/       D12 system identification (library, PySINDy and built-in STLSQ,
                    delay embedding)
    network/        D14 network dynamics (dynamics.py), D15 reconstruction
                    (reconstruction.py), shared code (common.py), ND2 interface (nd2.py)
    structure/      D16 structure model selection (engine.py) and growth-rule discovery
                    (growth_engine.py, task growth-rule-discovery)
  inference/
    compatibility.py  D21: which UNDE models the data could be compared with
    calibration/    D22: model adapters, fitting, profiles and identifiability, engine
    demos.py        calibration demos with known answers
    sbi.py          Simulator (model -> observation -> summary) and pattern summaries
    patterns.py     epidemic patterns (peak, final size, growth rate, half-peak time)
    likelihood_free/  D24 (WP-S4, D-24): priors.py, abc.py (reference table, cache,
                    rejection, regression adjustment), smc.py (PMC-ABC), npe.py (sbi
                    extra), sbc.py (coverage and rank checks), problem.py, engine.py
  arena.py          D27 model arena: one blocked split, ranking by held-out RMSE, pattern scores
  validation/       splits, Pareto front, residual diagnostics
  experiments.py    ExperimentStore: create, execute, hash-checked results, rerun
  jobs.py           JobManager: one spawned process per job, limits, cancellation
  reports.py        Markdown / JSON / escaped HTML reports
  api.py            FastAPI router mounted at /api/usde
  cli.py            the `usde` command
  benchmarks/       recovery benchmarks with known answers (symbolic, dynamics, network,
                    structure fingerprint, generators, D16, D24 coverage, growth rules)
```

## Data flow

1. **Import.** `usde dataset import FILE` or `POST /api/usde/datasets?filename=...`
   reads the bytes with a reader chosen by extension, refusing pickles, archives
   other than `.npz`, XML with entity declarations, and files over the limits in
   [DATA_INGESTION.md](DATA_INGESTION.md). The bytes are stored under their SHA-256;
   that hash is the dataset version.
2. **Profile.** `profile(data)` reports findings (missing values, constant columns,
   identifiers, possible leakage, outliers, collinearity, time regularity, network
   structure) and recommends engines, flagging which are built.
3. **Configure.** A `DiscoveryConfiguration` names the engine, the dataset version,
   the objective (target and inputs), the split and the seed.
4. **Run.** `ExperimentStore.create` refuses engines that are not built; the job
   runs in a separate process (`JobManager`) or in-process (CLI), reporting progress
   to `progress.json` and checking for cancellation and the deadline.
5. **Result.** `result.json` holds every candidate with its expression tree, metrics,
   parameters and residual diagnostics; its SHA-256 is recorded in the experiment and
   checked on every read.
6. **Report.** `usde report EXP` or `GET /api/usde/experiments/{id}/report`.

## Integration with UNDE

* `unde.api.create_app` includes the USDE router before the front-end catch-all, in
  `try/except ImportError`. With a `data_dir`, USDE keeps its data in
  `data_dir/usde`; otherwise in `$USDE_DATA_DIR`, else `$UNDE_DATA_DIR/usde`, else
  `~/.unde/usde`.
* Network files are read into UNDE's `StaticGraph`, so later engines can simulate
  UNDE models on them.
* The web interface has a **Discover** section (`web/src/pages/Discover.tsx`) with
  three modes: Equation (D11), Dynamics (D12, with candidate simulation) and Arena (D27).
* D21 reads UNDE's registry and `unde.models.SPECS`; D22 and the arena simulate UNDE
  models PM-003 and PM-005 with `unde.ensemble`. Neither writes to UNDE.
