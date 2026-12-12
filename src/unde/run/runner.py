"""Run a model once, or as an ensemble."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .. import models
from ..engines import STOP_REASONS, engine_for
from ..engines.e3_linear import LinearOperatorEngine
from ..engines.rng import derive_seeds
from ..engines.stepped import SteppedEngine
from ..registry import load_registry
from ..spec import ActivationRule, CompartmentalRule, ModelSpec
from ..substrates.wellmixed import NoGraph
from .config import InitSpec, RunConfig, StopSpec
from .results import EnsembleResult, RunResult, provenance

#: full node-by-time trajectories of linear models are kept below this many numbers
MAX_TRAJECTORY_CELLS = 5_000_000


def _init_spec(initial: Any) -> InitSpec:
    if initial is None:
        return InitSpec()
    if isinstance(initial, InitSpec):
        return initial
    if isinstance(initial, dict):
        return InitSpec(**initial)
    if isinstance(initial, int | np.integer):
        return InitSpec(mode="random", count=int(initial))
    arr = np.asarray(initial)
    if arr.dtype.kind in "iu":
        return InitSpec(mode="nodes", nodes=[int(v) for v in arr.ravel()])
    return InitSpec(mode="values", values=[float(v) for v in arr.ravel()])


def _prepare(
    model: str | ModelSpec, graph: Any, params: dict[str, Any] | None, initial: Any,
    seed: int, max_time: float | None, max_steps: int | None, variant: str | None,
    extra: dict[str, Any],
) -> tuple[ModelSpec, Any, Any, RunConfig]:
    spec = model if isinstance(model, ModelSpec) else models.get(model)
    if graph is None:
        graph = NoGraph()
    if graph.kind not in spec.substrates:
        raise ValueError(f"{spec.id} {spec.name} is not verified on {graph.kind} substrates")
    given = dict(params or {})
    overlap = set(given) & set(extra)
    if overlap:
        raise ValueError(f"parameter(s) given twice: {sorted(overlap)}")
    given.update(extra)
    resolved = spec.resolve_params(given)
    engine = engine_for(spec.engine, spec.rule_for(variant))
    compiled = engine.compile(spec, graph, resolved, variant)
    if max_steps is None:
        # a rule can name its own number of steps for a run that gives no limit
        max_steps = getattr(compiled.rule, "default_steps", None) or engine.default_max_steps
    stop = StopSpec(max_time=max_time, max_steps=max_steps)
    stored = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in resolved.items()}
    cfg = RunConfig(
        model=spec.id, variant=variant, params=stored,
        graph=graph.spec.to_dict() if graph.spec is not None else None,
        graph_fingerprint=graph.fingerprint(), init=_init_spec(initial), stop=stop, seed=seed,
    )
    return spec, engine, compiled, cfg


def _provenance(started: float) -> dict[str, Any]:
    return provenance({"registry_sha256": load_registry().sha256,
                       "wall_seconds": round(time.perf_counter() - started, 6)})


def simulate(
    model: str | ModelSpec,
    graph: Any = None,
    params: dict[str, Any] | None = None,
    *,
    initial: Any = None,
    seed: int = 0,
    realisation: int = 0,
    max_time: float | None = None,
    max_steps: int | None = None,
    n_grid: int = 201,
    variant: str | None = None,
    **param_kwargs: Any,
) -> RunResult:
    """Run one realisation and return its full record.

    ``initial`` may be an int (that many random seed nodes), a list of node
    ids, a float vector (linear models), or an :class:`InitSpec`.  Parameters
    go in ``params`` or as keyword arguments.  ``realisation=k`` reproduces
    member ``k`` of ``ensemble(..., seed=seed)``.
    """
    started = time.perf_counter()
    _spec, engine, compiled, cfg = _prepare(model, graph, params, initial, seed, max_time,
                                            max_steps, variant, param_kwargs)
    cfg = cfg.model_copy(update={"realisation": realisation, "n_grid": n_grid})
    run_seed = int(derive_seeds(seed, realisation + 1)[realisation])
    state = engine.initialise(compiled, cfg.init, run_seed)
    rule = compiled.rule
    if isinstance(engine, SteppedEngine):
        why = engine.advance(state, cfg.stop)
        return RunResult(cfg, _provenance(started), why, *engine.summarise(state))
    n = graph.n_nodes
    series: dict[str, NDArray[Any]] = {}
    node: dict[str, NDArray[Any]] = {}
    events: dict[str, NDArray[Any]] = {}
    scalars: dict[str, Any] = {"n_nodes": n}

    if isinstance(rule, CompartmentalRule):
        why = engine.advance(state, cfg.stop)
        obs = engine.observe(state)
        ev = obs["events"]
        t_end = max_time if (max_time is not None and why == "time-limit") else obs["time"]
        t = np.linspace(0.0, t_end if t_end > 0 else 1.0, n_grid)
        n_states = len(rule.states)
        delta = np.zeros((ev["t"].size + 1, n_states), np.int64)
        delta[0] = obs["initial_counts"]
        rows = np.arange(1, ev["t"].size + 1)
        np.add.at(delta, (rows, ev["to"].astype(np.int64)), 1)
        np.add.at(delta, (rows, ev["from"].astype(np.int64)), -1)
        cum = np.cumsum(delta, axis=0)
        at = np.searchsorted(ev["t"], t, side="right")
        for i, s in enumerate(rule.states):
            series[s] = cum[at, i]
            scalars[f"final_{s}"] = int(obs["counts"][i])
        node["first_activation_time"] = obs["first_time"]
        node["final_state"] = obs["states"]
        node["initial_state"] = obs["initial_state"]
        events = ev
        scalars.update(
            cascade_size=int(np.count_nonzero(~np.isnan(obs["first_time"]))),
            duration=float(ev["t"][-1]) if ev["t"].size else 0.0,
            n_events=int(obs["n_events"]),
            states=list(rule.states),
        )
        scalars[f"peak_{rule.activation_state}"] = obs["peak"][0]
        scalars[f"peak_time_{rule.activation_state}"] = obs["peak"][1]
    elif isinstance(rule, ActivationRule):
        why = engine.advance(state, cfg.stop)
        obs = engine.observe(state)
        step = obs["active_step"]
        last = int(obs["time"])
        t = np.arange(last + 1, dtype=np.float64)
        series["active"] = np.cumsum(np.bincount(step[step >= 0], minlength=last + 1))
        node["first_activation_time"] = np.where(step >= 0, step, np.nan).astype(np.float64)
        scalars.update(cascade_size=obs["n_active"], duration=obs["duration"])
    else:
        assert isinstance(engine, LinearOperatorEngine)
        if rule.mode == "walker":
            why = engine.advance(state, cfg.stop)
            obs = engine.observe(state)
            t = np.arange(obs["path"].size, dtype=np.float64)
            series["position"] = obs["path"]
            node["visit_counts"] = obs["visits"]
            node["first_activation_time"] = np.where(
                obs["first_visit"] >= 0, obs["first_visit"], np.nan).astype(np.float64)
            scalars.update(
                cascade_size=int(np.count_nonzero(obs["first_visit"] >= 0)),
                duration=float(obs["time"]), final_node=int(obs["position"]),
            )
        else:
            t, xs, why = engine.trajectory(state, cfg.stop, n_grid)
            series.update(sum=xs.sum(axis=1), min=xs.min(axis=1), max=xs.max(axis=1),
                          std=xs.std(axis=1))
            if xs.size <= MAX_TRAJECTORY_CELLS:
                series["x"] = xs
            node["final_value"] = xs[-1]
            node["initial_value"] = xs[0]
            scalars["duration"] = float(t[-1])
            if rule.mode == "iterate":
                scalars.update(n_steps=int(state.step), residual=float(state.residual))
    return RunResult(cfg, _provenance(started), why, t, series, node, events, scalars)


def ensemble(
    model: str | ModelSpec,
    graph: Any = None,
    params: dict[str, Any] | None = None,
    *,
    n: int = 100,
    initial: Any = None,
    seed: int = 0,
    max_time: float | None = None,
    max_steps: int | None = None,
    n_grid: int = 201,
    keep_series: bool = False,
    keep_node_times: bool = False,
    variant: str | None = None,
    **param_kwargs: Any,
) -> EnsembleResult:
    """Run ``n`` realisations in parallel and return their distributions.

    Scalars (cascade size, duration, final counts, ...) are always returned.
    ``keep_series`` adds time series on a common grid (needs ``max_time`` for
    continuous-time models); ``keep_node_times`` adds per-node first-activation
    times for every realisation, which can be large.
    """
    started = time.perf_counter()
    _spec, engine, compiled, cfg = _prepare(model, graph, params, initial, seed, max_time,
                                           max_steps, variant, param_kwargs)
    cfg = cfg.model_copy(update={"n_realisations": n, "n_grid": n_grid, "keep_series": keep_series,
                                 "keep_node_times": keep_node_times})
    seeds = derive_seeds(seed, n)
    out = engine.run_batch(compiled, cfg.init, seeds, cfg.stop, n_grid=n_grid,
                           keep_series=keep_series, keep_node_times=keep_node_times)
    reasons = np.asarray(STOP_REASONS)[out.stop_reason]
    return EnsembleResult(
        cfg, _provenance(started), seeds, reasons, out.scalars, out.t, out.series or {},
        out.node or {}, out.aggregate or {},
    )


def rerun(config: RunConfig | dict[str, Any], graph: Any = None) -> RunResult | EnsembleResult:
    """Repeat a run from its stored configuration.

    The graph is rebuilt from the configuration when it came from a generator
    or a file; otherwise pass it.  A fingerprint mismatch raises.
    """
    from ..substrates import from_spec, read_edgelist

    cfg = config if isinstance(config, RunConfig) else RunConfig(**config)
    if graph is None and cfg.graph is not None and cfg.graph["generator"] == "none":
        graph = NoGraph()
    if graph is None:
        if cfg.graph is None:
            raise ValueError("the configuration does not say how to build the graph; pass it")
        if cfg.graph["generator"] == "file":
            a = cfg.graph["args"]
            graph = read_edgelist(a["path"], directed=a["directed"], weighted=a["weighted"])
        else:
            graph = from_spec(cfg.graph)
    if cfg.graph_fingerprint and graph.fingerprint() != cfg.graph_fingerprint:
        raise ValueError("graph does not match the fingerprint stored with the run")
    common: dict[str, Any] = dict(
        params=cfg.params, initial=cfg.init, seed=cfg.seed, max_time=cfg.stop.max_time,
        max_steps=cfg.stop.max_steps, n_grid=cfg.n_grid, variant=cfg.variant,
    )
    if cfg.n_realisations > 1:
        return ensemble(cfg.model, graph, n=cfg.n_realisations, keep_series=cfg.keep_series,
                        keep_node_times=cfg.keep_node_times, **common)
    return simulate(cfg.model, graph, realisation=cfg.realisation, **common)
