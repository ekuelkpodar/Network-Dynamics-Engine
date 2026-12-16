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
  schemas.py        Pydantic records (extra fields forbidden, schema_version, non-finite -> null)
  storage.py        data root, ID checks, SHA-256, atomic writes
  expressions/      validated expression trees: nodes, safe parser, evaluator,
                    serialisation, LaTeX/infix/SymPy export, unit checks
  ingestion/        readers for tables, arrays and networks, with size and safety limits
  datasets.py       DatasetStore: content-addressed versions, metadata, previews
  profiling/        DataProfile: quality findings, relations, time and network structure
  discovery/
    base.py         DiscoveryEngine protocol, RunContext (progress, cancel, deadline)
    catalogue.py    capability catalogue D01–D40 with truthful statuses
    symbolic/       D11 symbolic regression (templates, sparse STLSQ, gplearn, PySR)
  validation/       splits, Pareto front, residual diagnostics
  experiments.py    ExperimentStore: create, execute, hash-checked results, rerun
  jobs.py           JobManager: one spawned process per job, limits, cancellation
  reports.py        Markdown / JSON / escaped HTML reports
  api.py            FastAPI router mounted at /api/usde
  cli.py            the `usde` command
  benchmarks/       recovery benchmarks with known answers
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
* The web interface has a **Discover** section (`web/src/pages/Discover.tsx`).
