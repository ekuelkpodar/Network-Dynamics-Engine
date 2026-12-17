# Synthetic data factory and reference systems

Discovery methods are tested on data whose answer is known. USDE has two sources of
such data.

## USDE reference systems (`usde.reference`)

These are **USDE reference systems, not UNDE models**: they are not in the UNDE
registry and have no UNDE verification status. Each is written as expression trees
(parameters are named variables) and simulated with `usde.simulation` (SciPy
`solve_ivp`, DOP853, rtol 1e-10, atol 1e-12 by default; the right-hand side is only
ever evaluated by `usde.expressions.evaluate`).

| id | equations | property checked in `tests/usde/test_usde_reference.py` |
|---|---|---|
| `logistic` | x' = r x (1 − x/K) | matches the closed form K / (1 + (K/x0 − 1) e^(−rt)) |
| `lotka-volterra` | x' = αx − βxy, y' = δxy − γy | V = δx − γ ln x + βy − α ln y is constant |
| `lorenz-63` | x' = σ(y − x), y' = x(ρ − z) − y, z' = xy − bz | the three fixed points; divergence −(σ + 1 + b) |
| `van-der-pol` | x' = v, v' = μ(1 − x²)v − x | amplitude ≈ 2 for μ = 0.1 |
| `harmonic` | x' = v, v' = −ω²x | x = cos ωt; energy constant |
| `damped-harmonic` | x' = v, v' = −ω²x − 2ζωv | energy never increases |
| `km-sir` | S' = −βSI, I' = βSI − γI, R' = γI | S + I + R constant; final-size relation; no outbreak when R0 S0 < 1 |
| `km-seir` | adds E' = βSI − σE | S + E + I + R constant; final-size relation |
| `graph-diffusion` | x_i' = D Σ_j A_ij (x_j − x_i) | sum constant; converges to the average on a connected graph |

The properties follow by differentiation; the derivations are in the docstrings of
`src/usde/reference/systems.py`. No external source was consulted for them in this
work. The Lorenz-63 largest Lyapunov exponent (often quoted as about 0.906) is **not**
tested: no source for it was read here.

## Systems simulated by UNDE (`usde.reference.unde_systems`)

Where UNDE already implements a model, USDE uses UNDE's code with explicit seeds:

| factory id | UNDE model | how |
|---|---|---|
| `unde-gompertz` | PM-026 | `unde.simulate`; the number living by age |
| `unde-lorenz96` | PM-275 | UNDE records only site summaries, so the full state is integrated with UNDE's tendency function `unde.engines.e4_boxes.lorenz96_tendency` |
| `unde-kuramoto` | PM-058 | UNDE records phases only at the end of a run, so the trajectory is built from consecutive UNDE runs with the frequencies given explicitly; it agrees with the USDE network-ode simulator to better than 1e-6 (test) |
| `unde-sir`, `unde-seir`, `unde-sirs` | PM-003, PM-005, PM-004 | on a complete graph; one seeded realisation or the mean of `n` (`unde.ensemble`), as population fractions |

The logistic system is a USDE reference system and not UNDE's Bass model (PM-024)
with p = 0, because UNDE starts Bass at F(0) = 0, which with p = 0 stays at 0
(USDE decision D-7).

## Generating a dataset

```
uv run usde synthetic systems
uv run usde synthetic generate --system lotka-volterra --id lv-1pct --noise 0.01 --seed 1
uv run usde synthetic generate --system km-sir --id sir-partial --observe I --noise 0.05 --irregular
uv run usde synthetic generate --system graph-diffusion --id diff-er --graph erdos_renyi --nodes 50 --graph-arg mean_degree=4
```

Degradations, applied in this order:

* **partial observation** (`--observe`): only the named states are kept;
* **noise** (`--noise f`): additive `f · sd(column) · N(0, 1)`, or multiplicative
  `value · (1 + f · N(0, 1))` with `--noise-kind multiplicative`;
* **missing values** (`--missing p`): each value removed with probability p (never `t`);
* **irregular sampling** (`--irregular`): times drawn uniformly, then sorted, with
  the first and last time kept.

Everything is drawn from one generator seeded with `--seed`: the same command gives
the same bytes, hence the same dataset version.

## The ground truth is kept apart

The data are stored like any upload (CSV bytes in the dataset store). Network
systems store their graph as a second dataset (`<id>-graph`, an edge list), because
for the "known network" tasks the graph is an input. The ground truth (system,
equations, true parameters, initial state, SHA-256 of the clean data, the edges)
goes to `<data root>/synthetic/manifests/<id>.json`, outside the dataset store.

Discovery engines never read the manifest. Two tests check this: no module of
`usde.discovery`, `usde.experiments` or `usde.jobs` imports `usde.synthetic`, and a
D11 run on a synthetic dataset succeeds while every way of opening a file under the
manifest directory raises (the same guard is shown to fire on `read_manifest`).
Benchmarks read manifests only to score results after a run.
