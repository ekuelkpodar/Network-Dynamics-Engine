# Candidate models

A **candidate model** is an equation or system of equations that a USDE discovery
engine proposed, or that someone wrote by hand to compare against data. Every
candidate carries the label **candidate (not a verified UNDE model)**, and its
`evidence_status` can only be `candidate`: the schema refuses any other value.

## What a candidate is

`usde.candidates.CandidateModel` (JSON under `<data root>/candidates/<id>.json`):

| field | meaning |
|---|---|
| `id` | `cand-` followed by 12 hex digits |
| `kind` | `algebraic` (target = f(inputs)), `ode` (one right-hand side per state), `network-ode` (node term f and coupling term g per state), `graph-generator` (a fitted generator spec, from D16) or `growth-rule` (a growth process and its weight tree, from D16's growth-rule discovery) |
| `states`, `inputs` | names; for `algebraic` the single target and its inputs |
| `equations` | expression trees (`algebraic`, `ode`) |
| `node_terms`, `coupling_terms` | expression trees (`network-ode`): dx_i/dt = f(x_i) + Σ_j w_ij g(x_i, x_j); g sees `x_i` and `x_j` |
| `generator_spec` | `graph-generator`: `{generator, args, seed}` |
| `growth_rule` | `growth-rule`: `{process, n, m` or `n_edges, weight` (a tree over the process's variables)`, variables}` |
| `parameters` | name, value (a number, or one value per node), interval, unit |
| `source_experiment`, `source_candidate` | where it came from |
| `evidence_status`, `label` | fixed: `candidate`, "candidate (not a verified UNDE model)" |
| `provenance` | engine, backend, dataset version |

Every tree is validated when a candidate is created or loaded: only the operations
of `usde.expressions`, no unknown names, size limits. A candidate file that was
edited into something invalid is refused on load (test).

When a D11 equation is stored as a candidate, its free constants become named
parameters `c0, c1, ...` with the fitted values and bootstrap intervals.

## Simulating a candidate

`usde.simulation.candidate.simulate_candidate` integrates `ode` and `network-ode`
candidates with SciPy's `solve_ivp`, and evaluates `algebraic` ones. The right-hand
side is evaluated only by `usde.expressions.evaluate`; network coupling uses the CSR
arrays of a UNDE `StaticGraph` for all edges at once. The result has `t` and
`series`, like UNDE's `RunResult`. A failed integration is returned with
`success = false` and the values up to the failure, not raised.

```
uv run usde candidates add EXPERIMENT_ID            # store the recommended equation
uv run usde candidates list
uv run usde candidates show cand-...
uv run usde candidates simulate cand-... --t-end 20 --y0 x=4 --y0 y=2 -o run.csv
```

HTTP: `GET /api/usde/candidates`, `POST /api/usde/candidates` (from an experiment),
`GET /api/usde/candidates/{id}`, `POST /api/usde/candidates/{id}/simulate`. In the web
interface, **Simulate** on a row of the Discover results stores that equation and
plots it across the range of its first input.

Tests (`tests/usde/test_usde_candidates.py`): a candidate built from the Lotka–Volterra
reference equations reproduces the reference trajectory; malformed trees, unknown
names, path-like ids and any status other than `candidate` are refused; a
network-ode on a ring matches the derivative written out by hand; candidates are
never in `unde.models.SPECS` or the registry.

## Promotion to a UNDE model is manual

There is no code that turns a candidate into a UNDE model, and none should be added.
A candidate becomes a UNDE model only through UNDE's own process, by a person:

1. Find a published source that states the model (equations, parameters, the
   experiment or observation it describes). A discovered equation on its own is not a
   source.
2. Add a registry row through the owner of the registry workbook, as for any model
   (UNDE decisions on registry changes apply).
3. Implement it from the source as a `ModelSpec` with its engine, not from the
   candidate's trees.
4. Write verification tests against the source's results, as for every UNDE model.
5. Record the decision in `docs/DECISIONS.md`.

The candidate can be cited in that decision as the reason the model was looked for.
