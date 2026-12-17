# USDE data schemas

All USDE records are Pydantic models in `src/usde/schemas.py`. Common rules:

* every record carries `schema_version` (currently 1);
* unknown fields are refused (`extra="forbid"`), so a misspelt field is an error, not
  a silently ignored value;
* numbers that may be undefined use the `Num` type: NaN and infinities become `null`
  in JSON, which is written with `allow_nan=False`;
* JSON files are written atomically (temporary file, `fsync`, rename) with sorted keys.

## Datasets

| record | fields |
|---|---|
| `Variable` | name, dtype, unit, role, description |
| `DataSchema` | kind (`table`, `time-series`, `network`, `array`), variables, time_column, n_rows, n_nodes, n_edges, directed, notes |
| `ReaderConfig` | format, delimiter, sheet, has_header, time_column, no_time_column, directed, array_name |
| `DatasetVersion` | version (SHA-256 of the bytes), created, filename, format, size_bytes, reader, data_schema |
| `Dataset` | id, name, description, created, units, provenance, versions |
| `DatasetRef` | dataset_id, version (full hash or unique prefix; empty means latest, resolved when an experiment is created) |

Units and provenance are metadata of the dataset, not of a version: changing them
does not create a new version.

## Discovery

| record | fields |
|---|---|
| `DiscoveryEngineSpec` | id (D01–D40), name, package, status (`implemented`, `experimental`, `proposed`, `blocked`, `deprecated`), summary, data_kinds, backends, options, limitations, status_reason |
| `DiscoveryObjective` | task, target, inputs, time_column, states |
| `DiscoveryConfiguration` | engine_id, dataset, objective, backends, split (`random`, `blocked`, `extrapolate`), split_variable, seed, time_limit_s, options |
| `CandidateEquation` | id, expression (tree as JSON), infix, latex, lhs, complexity, n_constants, parameters, metrics, backend, on_pareto_front, recommended, selection_rate, residuals, units_consistent, units_note, evidence_status (always `candidate`) |
| `DiscoveryResult` | engine_id, configuration, candidates, recommended_id, ranking_rule, backends, warnings, split_summary, extrapolation, details, created |

## Experiments

| record | fields |
|---|---|
| `ExperimentProvenance` | created, python, platform, packages (name → version), git_commit |
| `Experiment` | id, name, configuration, status (`created`, `running`, `succeeded`, `failed`, `cancelled`), created, started, finished, result_sha256, error, provenance, rerun_of |

## Expression trees

An expression is JSON of the form

```json
{"type": "binary", "op": "add",
 "left": {"type": "binary", "op": "mul",
          "left": {"type": "const", "value": 2.0, "fixed": false},
          "right": {"type": "var", "name": "x"}},
 "right": {"type": "const", "value": 1.0, "fixed": true}}
```

with unary operations `neg exp log sqrt sin cos tanh abs square cube inv` and binary
operations `add sub mul div pow`. Trees are limited to 2,000 nodes and depth 64; text
input to 20,000 characters. See `src/usde/expressions/serialize.py` for the exact
format.
