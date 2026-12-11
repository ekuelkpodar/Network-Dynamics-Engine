# Decisions

Each entry: what was chosen, why, and how expensive it is to reverse.
Versions and dates were read from PyPI and the npm registry on 2026-12-11.
Maintenance notes come from project pages read the same day; "not verified"
means I could not confirm the point from a primary page.

## D-001 Core numerics: NumPy 2.5, SciPy 1.18

NumPy 2.5.5 (2026-11-15), SciPy 1.18.1 (2026-08-21). Both current, both
require Python 3.12 or later. Adopt. Minimum Python for `unde`: 3.12.

## D-002 Hot loops: Numba 0.68

Numba 0.68.1 (2026-10-27) supports Python 3.10 to 3.15 and NumPy up to 2.5.
Adopt for all kernels.

A throwaway spike on this machine (4 cores) ran 100 exact continuous-time SIR
realisations on a 10^5-node random graph with mean degree 10 (beta 0.3,
gamma 1, 59% of runs became large outbreaks) in 0.72 s on 4 threads and 2.2 s
on 1 thread. This is a feasibility check, not the Phase 1 benchmark.

Numba's documentation says each thread has its own independent random stream
and gives no reproducibility guidance for `prange`. Decision: kernels use an
explicit-state generator whose state is passed in, so results do not depend on
thread count. Cost to reverse: low.

## D-003 JAX and Diffrax: deferred to Phase 4, optional extra

JAX 0.12.1 (2026-11-18) is active. Diffrax 0.7.2 has had no release since
2026-02-18; issues are still being answered, and one open issue reports a wrong
gradient with a vmapped adaptive solve on the current JAX. E4 will start on
`scipy.integrate.solve_ivp` with Numba right-hand sides, plus our own fixed-step
and Euler-Maruyama integrators. JAX/Diffrax becomes an optional `[jax]` backend
only if the E4 benchmark shows a need. Cost to reverse: low, because E4 models
are specs and the backend is behind the engine interface.

## D-004 Graph libraries: own CSR core, NetworkX 3.7 and igraph 1.0 at the edges

- Internal representation is plain CSR arrays (see ARCHITECTURE section 4).
- NetworkX 3.7 (2026-09-21): input, output, convenience conversion.
- igraph 1.0.0 (2025-10-23): fast generators and GraphML, and it exports SciPy
  CSR directly.
- rustworkx 0.18.1 (2026-07-30) not chosen: sparse-matrix export is still an
  open request, and I found no published benchmark at 10^5 to 10^6 nodes that
  would justify it over igraph.

Cost to reverse: low.

## D-005 Higher-order substrate: XGI 1.1 (Phase 5)

XGI 1.1 (2026-11-13) covers hypergraphs and simplicial complexes and returns
incidence matrices as SciPy CSR. HyperNetX 2.4.3 is maintained, but I could not
confirm simplicial-complex support or its sparse return type from its own
documentation. Choose XGI; re-check at Phase 5.

## D-006 Temporal substrate: write our own

Raphtory 0.18 is the only very active option and is GPL-3.0, which would
constrain the licence of this project. Reticula (last commit mid-2025), DyNetx
(2024), teneto (low activity) and pathpy (2019) are stale; pathpyG requires
PyTorch. The structure we need is small: a time-sorted contact array and a
snapshot iterator. Write it. Cost to reverse: low.

## D-007 Specs and validation: Pydantic 2.14

Pydantic 2.14.4 (2026-11-19). Adopt for `ModelSpec`, `RunConfig` and API
schemas.

## D-008 Registry loading: pandas 3.1 with openpyxl 3.1.5

Tested against the actual workbook: all 323 rows load, IDs are unique, and
formula cells (Priority score, Engines counts) return their cached values.
openpyxl's last release was June 2024; it is stable but slow-moving.
python-calamine 0.10 (2026-11-27) is the fallback if openpyxl breaks on a
future Python. The loader opens the workbook read-only and has no write path.

## D-009 Heavy-tail fitting: own estimators, `powerlaw` 2.0 as a cross-check

`powerlaw` 2.0.0 (2026-01-02) is a major refactor led by a new contributor,
with no detailed changelog, and I could not confirm from its documentation that
it reports a standard error on the exponent. For a toolkit whose point is tail
estimates with uncertainty, the estimators (continuous and discrete maximum
likelihood, Hill, bootstrap intervals, KS-based lower cutoff) will be ours and
tested on synthetic data. `powerlaw` is a test-time cross-check only.

## D-010 Sensitivity and statistics: SALib 1.6, statsmodels 0.15

Both current (2026-09-19, 2026-08-27). Added when first used, in Phase 3.

## D-011 Hawkes processes: write our own (Phase 4)

`tick` 0.8.0.2 (2026-05-04) was revived for packaging only; its last
algorithmic commit was March 2023 and correctness issues remain open (a kernel
estimator that mismatches its reference, a likelihood inference bug).
`hawkeslib` (2019), `hawkes` (2021) and `pyhawkes` (2017) are abandoned.
Decision: implement Ogata thinning and the exact cluster (branching)
construction ourselves and verify against mu T / (1 - branching ratio).

## D-012 Testing, lint, types

pytest 9.2, Hypothesis 6.173, Ruff 0.17, pytest-benchmark 5.3: adopt.

Type checker: **mypy 2.4** with the Pydantic plugin. `ty` reached 1.0 on
2026-12-01 and `pyrefly` 1.0 in May 2026; both claim production readiness and
built-in Pydantic support, but I could not verify how well either handles NumPy
typing, which this code base leans on. Revisit after Phase 1; switching is a
configuration change.

## D-013 Packaging and CLI: uv, Typer 0.29

`pyproject.toml` with a `src/` layout, uv for environments and locking.

## D-014 Documentation site: decide in Phase 5

MkDocs Material 9.8 is in maintenance mode (fixes only, until May 2027) and its
team now develops Zensical. Zensical is at 0.1.6, supports mkdocstrings, and
does not yet call itself production-ready. MkDocs core has had no release since
August 2024. All documentation is plain Markdown until Phase 5, so nothing is
locked in. Current lean: Zensical if it is stable by then, otherwise Material.

## D-015 Backend: FastAPI 0.167, Uvicorn 0.56

Both released this week. WebSocket streaming with binary frames; runs in a
process pool.

## D-016 Front end

- React 19.3, Vite 8.4.
- **TypeScript 6.x, not 7.0.** TypeScript 7.0 ships without the JavaScript API,
  and typescript-eslint does not support it yet. Move to 7 when the lint
  tooling does.
- Sigma.js 4 with `@react-sigma/core` 6 and Graphology 0.26. Sigma 4.0 has been
  stable since October; `@react-sigma/core` 6 supports Sigma 4 only. Sigma 4 is
  WebGL2-only. Its migration guide is still hosted on a site labelled beta, so
  I will build the network canvas first in Phase 2 to find problems early.
- Charts: ECharts 6.1. Log scales on both axes, canvas rendering for large
  series, built-in ARIA descriptions and decal patterns. Non-positive values
  are dropped on log axes, which is correct for complementary CDFs. uPlot is
  faster but has had no release since March 2025 and I could not verify its
  accessibility support.
- Components: React Aria Components 1.23 (2026-12-02) for keyboard and
  screen-reader behaviour, styled with our own CSS variables for light and dark
  themes.

Cost to reverse: chart and component libraries are moderate; the rest low.

## D-017 Results on disk: JSON manifest plus NumPy `.npz`

No extra dependency and readable without `unde`. Revisit if event streams
grow past what `.npz` handles comfortably.

## D-018 Default clock for compartmental models: exact continuous time

The registry gives SI, SIS and SIR as continuous-time stochastic processes.
E1 will simulate them as exact event-driven Markov processes by default, with
synchronous discrete time available as an explicit option. Chosen because the
spectral threshold and final-size results used for verification are stated for
the continuous-time process.

## D-019 Source substitutes approved by the owner (2026-12-11)

The owner approved: Kempe, Kleinberg and Tardos (KDD 2003) as the source for
PM-015 Independent Cascade and PM-019 Linear Threshold, and Pastor-Satorras et
al. (Rev. Mod. Phys. 2015) as the source for PM-003 SIR. Each spec records
`substitute = true` and the registry's own source. PM-045 Voter and PM-046
DeGroot have no approved substitute and stay blocked.

## D-020 The workbook is bundled with the package

The owner approved committing the registry workbook. A byte-for-byte copy
lives at `src/unde/registry/data/` and is opened read-only; a unit test checks
that loading leaves its SHA-256 unchanged. `UNDE_REGISTRY` points the loader
at another copy. The literature survey is not committed (not asked for).

## D-021 One spec, optional named variants

A registry row sometimes has two readings that share a definition (random
walk: one sampled walker, or the occupation probability). These are `variants`
of one spec, each with its own rule payload, not separate models.

## D-022 Engine default step limits

Every engine has a default `max_steps` (E1 5e7 events, E2 1e7 rounds, E3 1e4
iterations) so that no run is unbounded. The value used is written into the
saved configuration. Continuous-time linear flow requires an explicit
`max_time` and raises without one.

## D-023 Seeding of graph generators

igraph generators draw from Python's `random.Random(seed)` installed for the
duration of the call, so a `(generator, arguments, seed)` triple fixes the
graph. The triple and a fingerprint of the edge list are stored with every
run; `rerun` refuses a graph whose fingerprint differs. Reproducing a graph
across igraph versions is not guaranteed, which is why the fingerprint is
checked.

## D-024 Lint: line length not enforced

Ruff's E501 is switched off. Numba kernels take long flat argument lists and
citations are long; wrapping them hurt readability.

## D-025 Synchronous rounds for the Watts model

Watts (2002) updates nodes in random asynchronous order. E2 uses synchronous
rounds. The final active set is identical for any update order because
activation is monotone (tested against an asynchronous implementation), but
activation *times* are in rounds, not in Watts' time units. Recorded in the
spec notes.

## Open, needs the owner's decision

- **O-1** Resolved, see D-020.
- **O-2** Licence for the code. Still open; no licence file has been added.
- **O-3** Resolved for three models, see D-019. Still open for PM-045 and
  PM-046.
