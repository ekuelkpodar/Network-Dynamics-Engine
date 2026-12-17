"""One likelihood-free inference problem: model, observation, summaries, prior; and its diagnostics.

:class:`Problem` ties a calibration model (simulated ONE realisation at a time), the
observed columns with their observation models, a summary (``patterns`` or ``series``)
and a prior. :func:`infer` runs a method and :func:`report` summarises the posterior,
draws the posterior predictive and names the warnings:

* ``few-accepted`` — fewer than ``MIN_ACCEPTED`` draws (rejection) or an effective
  sample size below ``MIN_ACCEPTED`` (SMC);
* ``posterior-at-prior-boundary`` — a posterior median in the outer ``BOUNDARY`` of the
  prior's range (unit space);
* ``non-identifiable`` — a central 95 % posterior interval wider than
  ``NON_IDENTIFIABLE`` of the prior's;
* ``predictive-check-failed`` — an observed pattern outside the 2.5–97.5 % band of the
  posterior predictive (single realisations with observation noise).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...discovery.base import RunContext
from ...observation import ObservationModel, observe
from ...schemas import DiscoveryWarning
from ..calibration.fit import ObservedSeries, make_grid
from ..calibration.models import (
    CalibrationModel,
    FittedGenerator,
    GraphFamily,
    KnownNetwork,
    UndeStochastic,
)
from ..patterns import PATTERNS, patterns
from ..sbi import PatternsSummary, Simulator, log_series_summary
from .abc import Posterior, ReferenceTable, SimFn, reference_table, rejection, summarise
from .priors import Prior

FloatArray = NDArray[np.float64]

METHODS = ("abc-rejection", "abc-smc", "npe")
SUMMARIES = ("patterns", "series")
MIN_ACCEPTED = 50
BOUNDARY = 0.05
NON_IDENTIFIABLE = 0.8
PREDICTIVE_BAND = (0.025, 0.975)
CUMULATIVE_QUANTITIES = ("cumulative", "removed")


def graph_digest(graph: Any) -> str:
    """SHA-256 of a UNDE graph's adjacency arrays (part of the reference-table definition)."""
    h = hashlib.sha256()
    for a in (graph.indptr, graph.indices):
        h.update(np.ascontiguousarray(np.asarray(a, np.int64)).tobytes())
    return h.hexdigest()


@dataclass
class Problem:
    """A model and the observed columns, ready to simulate summaries."""

    model: CalibrationModel
    series: list[ObservedSeries]
    prior: Prior
    summary: str = "patterns"
    #: start of the simulation (default: the first observation time, as D22's grid)
    t0: float | None = None
    grid: FloatArray = field(init=False)
    simulator: Simulator = field(init=False)

    def __post_init__(self) -> None:
        if self.summary not in SUMMARIES:
            raise ValueError(f"summaries must be one of {SUMMARIES}")
        if self.prior.names != list(self.model.param_names):
            raise ValueError(f"the prior is over {self.prior.names}; the model's free parameters are "
                             f"{self.model.param_names}")
        for s in self.series:
            if not np.all(np.isfinite(s.y)):
                raise ValueError(f"observed column {s.column!r} has missing values; D24 needs complete columns")
        self.grid = make_grid(self.series, self.t0)
        obs = {s.column: (s.model, s.t) for s in self.series}
        times = {s.column: s.t for s in self.series}
        cum = [s.column for s in self.series if s.model.quantity in CUMULATIVE_QUANTITIES]
        summ = PatternsSummary(times, cum) if self.summary == "patterns" else log_series_summary
        self.simulator = Simulator(self.model, obs, self.grid, summ, list(self.model.param_names),
                                   realisation="one")
        self._patterns = summ if isinstance(summ, PatternsSummary) else None

    # ------------------------------------------------------------ simulate
    def sim_fn(self) -> SimFn:
        names = list(self.model.param_names)
        simulator = self.simulator

        def f(theta: FloatArray, seed: int) -> FloatArray:
            return simulator(dict(zip(names, (float(x) for x in theta), strict=True)), seed)

        return f

    def observe(self, theta: Mapping[str, float], seed: int) -> dict[str, FloatArray]:
        """One noisy observation of every column at ``theta`` (the same draw the simulator summarises)."""
        th = {k: float(theta[k]) for k in self.model.param_names}
        one = getattr(self.model, "simulate_one", None)
        lat = one(th, self.grid, int(seed)) if one is not None else self.model.simulate(th, self.grid, int(seed))
        rng = np.random.default_rng(int(seed))
        return {s.column: observe(lat, self.grid, s.model, rng, t_obs=s.t) for s in self.series}

    def summarise_observed(self, obs: Mapping[str, FloatArray] | None = None) -> FloatArray:
        data = obs if obs is not None else {s.column: s.y for s in self.series}
        return np.asarray(self.simulator.summary(data), np.float64)

    def summary_names(self) -> list[str]:
        if self._patterns is not None:
            return self._patterns.names()
        return [f"{s.column}[{i}]" for s in self.series for i in range(s.t.size)]

    def at_times(self, times: FloatArray) -> Problem:
        """The same model, prior and observation models observed at other ``times`` (from the same start),
        e.g. a held-out block; the observed values are placeholders."""
        ts = np.unique(np.asarray(times, np.float64))
        if ts.size < 2 or ts[0] < self.grid[0]:
            raise ValueError("forecast times need at least two values, none before the simulation start")
        series = [ObservedSeries(s.column, s.model, ts, np.zeros(ts.size)) for s in self.series]
        return Problem(self.model, series, self.prior, self.summary, t0=float(self.grid[0]))

    def definition(self) -> dict[str, Any]:
        """Everything the simulations depend on (the reference-table cache key; the prior is added there)."""
        m = self.model
        d: dict[str, Any] = {"model": m.label, "fixed": dict(m.fixed), "params": list(m.param_names),
                             "summary": self.summary, "realisation": "one",
                             "grid": [float(self.grid[0]), float(self.grid[-1]), int(self.grid.size)],
                             "observed": {s.column: {"model": s.model.model_dump(mode="json"),
                                                     "t": [float(x) for x in s.t]} for s in self.series}}
        if isinstance(m, UndeStochastic):
            d["initial"] = m.initial
            net = m.network
            if isinstance(net, KnownNetwork):
                d["network"] = {"known": graph_digest(net.graph)}
            elif isinstance(net, GraphFamily | FittedGenerator):
                d["network"] = {"draws": net.describe(), "n_graphs": m.n_realisations,
                                "graphs": [graph_digest(g) for g, _ in m._graphs]}
            else:
                d["network"] = net.describe()
        return d

    def observed_patterns(self, obs: Mapping[str, FloatArray] | None = None) -> dict[str, dict[str, float]]:
        data = obs if obs is not None else {s.column: s.y for s in self.series}
        out = {}
        for s in self.series:
            cum = data[s.column] if s.model.quantity in CUMULATIVE_QUANTITIES else None
            out[s.column] = patterns(s.t, data[s.column], cumulative=cum).values
        return out


def table_for(problem: Problem, n: int, *, seed: int, cache_dir: Any = None, jobs: int = 1,
              factory: Callable[[], SimFn] | None = None, ctx: RunContext | None = None) -> ReferenceTable:
    """The (cached) reference table of ``problem``; ``factory`` rebuilds its simulator in worker processes."""
    return reference_table(problem.sim_fn(), problem.prior, n, seed=seed, definition=problem.definition(),
                           cache_dir=cache_dir, jobs=jobs, factory=factory, ctx=ctx)


def infer(problem: Problem, method: str, s_obs: FloatArray, *, table: ReferenceTable | None = None,
          npe_fit: Any = None, accept_fraction: float = 0.005, adjust: bool = False, n_particles: int = 1000,
          max_generations: int = 10, max_simulations: int = 200_000, n_npe_draws: int = 2000, seed: int = 0,
          jobs: int = 1, ctx: RunContext | None = None) -> Posterior:
    """Run one method on the observed summary ``s_obs``."""
    if method == "abc-rejection":
        if table is None:
            raise ValueError("ABC rejection needs a reference table")
        return rejection(table, s_obs, accept_fraction=accept_fraction, adjust=adjust)
    if method == "abc-smc":
        from .smc import abc_smc

        return abc_smc(problem.sim_fn(), problem.prior, s_obs, n_particles=n_particles,
                       max_generations=max_generations, max_simulations=max_simulations, seed=seed, jobs=jobs,
                       ctx=ctx)
    if method == "npe":
        if npe_fit is None:
            raise ValueError("NPE needs a trained estimator")
        return npe_fit.infer(s_obs, n_npe_draws, seed)  # type: ignore[no-any-return]
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def predictive(problem: Problem, post: Posterior, n: int, seed: int, ctx: RunContext | None = None
               ) -> dict[str, Any]:
    """Posterior predictive: ``n`` single realisations with observation noise at resampled posterior draws.

    Returns per column the 2.5/50/97.5 % bands of every pattern and of the series.
    """
    from .abc import resample

    ctx = ctx or RunContext()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 606]))
    unit = resample(post.unit, post.weights, n, rng)
    theta = problem.prior.from_unit(unit)
    seeds = np.random.SeedSequence([int(seed), 607]).generate_state(n)
    sims: dict[str, list[FloatArray]] = {s.column: [] for s in problem.series}
    pats: dict[str, dict[str, list[float]]] = {s.column: {k: [] for k in PATTERNS} for s in problem.series}
    failed = 0
    for i in range(n):
        if i % 20 == 0:
            ctx.report(i / n, f"posterior predictive {i} of {n}")
        try:
            obs = problem.observe(problem.prior.as_dict(theta[i]), int(seeds[i]))
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            failed += 1
            continue
        pp = problem.observed_patterns(obs)
        for c, y in obs.items():
            sims[c].append(y)
            for k in PATTERNS:
                pats[c][k].append(pp[c][k])
    out: dict[str, Any] = {"n": n, "failed": failed, "band": list(PREDICTIVE_BAND), "columns": {}}
    for s in problem.series:
        if not sims[s.column]:
            continue
        arr = np.vstack(sims[s.column])
        q = np.quantile(arr, [PREDICTIVE_BAND[0], 0.5, PREDICTIVE_BAND[1]], axis=0)
        col: dict[str, Any] = {"t": [float(x) for x in s.t], "low": [float(x) for x in q[0]],
                               "median": [float(x) for x in q[1]], "high": [float(x) for x in q[2]],
                               "patterns": {}}
        for k in PATTERNS:
            v = np.asarray(pats[s.column][k], np.float64)
            v = v[np.isfinite(v)]
            col["patterns"][k] = (None if v.size == 0 else
                                  {"low": float(np.quantile(v, PREDICTIVE_BAND[0])),
                                   "median": float(np.median(v)),
                                   "high": float(np.quantile(v, PREDICTIVE_BAND[1])),
                                   "n_defined": int(v.size)})
        out["columns"][s.column] = col
    return out


def diagnose(problem: Problem, post: Posterior, summary: Mapping[str, Any],
             pred: Mapping[str, Any] | None) -> tuple[list[DiscoveryWarning], dict[str, Any]]:
    """The named warnings and the predictive check of observed patterns."""
    warns: list[DiscoveryWarning] = []
    prior = problem.prior
    if post.method.startswith("abc"):
        size = post.n if post.method.startswith("abc-rejection") else post.ess()
        if size < MIN_ACCEPTED:
            warns.append(DiscoveryWarning(code="few-accepted", severity="serious", message=(
                f"only {size:.0f} accepted draws (effective): the posterior is poorly resolved; raise n_simulations "
                "or accept_fraction")))
    edge, wide = [], []
    for m in prior.marginals:
        u_med = float(m.to_unit(np.array([summary["parameters"][m.name]["median"]]))[0])
        if u_med < BOUNDARY or u_med > 1.0 - BOUNDARY:
            edge.append(m.name)
        if summary["parameters"][m.name]["width_95_relative_to_prior"] > NON_IDENTIFIABLE:
            wide.append(m.name)
    if edge:
        warns.append(DiscoveryWarning(code="posterior-at-prior-boundary", message=(
            f"the posterior median of {', '.join(edge)} lies in the outer {BOUNDARY:.0%} of the prior range: the "
            "prior may cut off the posterior; widen it (option prior) if that range is plausible")))
    if wide:
        warns.append(DiscoveryWarning(code="non-identifiable", severity="serious", message=(
            f"the 95 % posterior interval of {', '.join(wide)} is wider than {NON_IDENTIFIABLE:.0%} of the prior's: "
            "the data barely inform " + ("it" if len(wide) == 1 else "them"))))
    check: dict[str, Any] = {}
    if pred:
        obs_p = problem.observed_patterns()
        outside = []
        for c, col in pred.get("columns", {}).items():
            check[c] = {}
            for k, band in col["patterns"].items():
                v = obs_p[c][k]
                if band is None or not np.isfinite(v):
                    check[c][k] = {"observed": None if not np.isfinite(v) else float(v), "inside": None}
                    continue
                inside = band["low"] <= v <= band["high"]
                check[c][k] = {"observed": float(v), "inside": bool(inside)}
                if not inside:
                    outside.append(f"{c}:{k}")
        if outside:
            warns.append(DiscoveryWarning(code="predictive-check-failed", message=(
                "observed pattern(s) outside the 2.5-97.5 % posterior predictive band: " + ", ".join(outside)
                + "; the model (or the observation model) does not reproduce them")))
    return warns, check


def posterior_summary(problem: Problem, post: Posterior, seed: int) -> dict[str, Any]:
    return summarise(post, problem.prior, seed)


def observed_series(columns: Sequence[tuple[str, ObservationModel, FloatArray, FloatArray]]) -> list[ObservedSeries]:
    return [ObservedSeries(c, om, t, y) for c, om, t, y in columns]


__all__ = ["BOUNDARY", "METHODS", "MIN_ACCEPTED", "NON_IDENTIFIABLE", "SUMMARIES", "Problem", "diagnose",
           "graph_digest", "infer", "observed_series", "posterior_summary", "predictive", "table_for"]
