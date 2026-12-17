"""D22 model calibration engine: fit a reference system, a stored candidate or a UNDE model to a time series.

One model is calibrated per run (option ``model``). The observed columns are mapped to
quantities of an observation model (option ``observed``); the fit uses the first
``split`` fraction of the observation times and the rest is forecast. Stored
candidates and graph datasets are read from the data root given by the option
``data_root`` (set by the caller), else the default data root (``usde.storage.data_root``):
the :class:`~usde.discovery.base.RunContext` carries no data root. See
``docs/AUTOUNDE.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...candidates import CandidateStore
from ...datasets import DatasetStore
from ...discovery.base import RunContext, opt_float, opt_int, opt_str
from ...expressions import Var, complexity, to_dict, to_infix, to_latex
from ...ingestion.readers import LoadedData
from ...observation import QUANTITIES, ObservationModel, describe
from ...reference import systems as ref
from ...schemas import (
    BackendRun,
    CandidateEquation,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    Metrics,
    ResidualDiagnostics,
    ResourceEstimate,
)
from ..compatibility import data_root_option
from .fit import CalibrationResult, ObservedSeries, calibrate
from .identifiability import identifiability_report
from .models import (
    GRAPH_FAMILIES,
    CalibrationModel,
    CandidateODE,
    FittedGenerator,
    GraphFamily,
    KnownNetwork,
    MeanField,
    Network,
    ReferenceODE,
    UndeStochastic,
    rate_bounds_from_times,
)

ENGINE_ID = "D22"
MODELS = ("reference:km-sir", "reference:km-seir", "unde:PM-003", "unde:PM-005")
#: column names recognised when the option ``observed`` is not given (case-insensitive)
AUTO_COLUMNS: dict[str, str] = {
    "i": "prevalence", "prevalence": "prevalence", "infectious": "prevalence",
    "cases": "incidence", "incidence": "incidence", "new_cases": "incidence",
    "cumulative": "cumulative", "cumulative_cases": "cumulative",
    "r": "removed", "removed": "removed",
}
MIN_ROWS = 8

OPTIONS: dict[str, str] = {
    "model": "reference:km-sir (default), reference:km-seir, candidate:<candidate id>, unde:PM-003 or unde:PM-005",
    "network": "for unde models: known:<graph dataset id>, fitted:<graph-generator candidate id from D16>, "
               f"mean-field (default) or graph-family:<generator> ({', '.join(GRAPH_FAMILIES)})",
    "graph_args": "graph-family: {argument: [low, high]} drawn per realisation (erdos_renyi: mean_degree; "
                  "barabasi_albert: m; watts_strogatz: k, p; random_regular: k)",
    "n_nodes": "mean-field / graph-family: number of nodes (default: population)",
    "mean_degree": "mean-field: mean degree, if known, to report the implied per-edge beta",
    "observed": "{column: quantity} with quantity prevalence, incidence, cumulative or removed; default: columns "
                "named I/prevalence/infectious, cases/incidence/new_cases, cumulative/cumulative_cases, R/removed",
    "population": "population size N (fractions to counts); default: the number of nodes of a known network",
    "rho": "reporting fraction in (0, 1] (default 1)", "fit_rho": "true to fit rho (default false)",
    "noise": "poisson (default), negative-binomial, gaussian-log or none (least squares)",
    "dispersion": "negative-binomial k", "fit_dispersion": "true to fit k",
    "sd": "gaussian-log sd", "fit_sd": "true to fit sd",
    "delay": "none (default), fixed or gamma", "delay_lag": "fixed delay in time units",
    "delay_mean": "gamma delay mean", "delay_sd": "gamma delay sd",
    "step": "aggregation interval of incidence in time units (default: the median time step)",
    "t0": "time at which the model starts (default: first time minus the incidence step, else the first time)",
    "initial": "unde models: number of initially infectious nodes (default 10)",
    "initial_values": "candidate models: {state: value} at t0 (default for S, I, ... states: S = 1 - i0, I = i0, "
                      "i0 fitted)",
    "n_realisations": "unde models: realisations per simulation, 1 to 500 (default 20)",
    "n_starts": "deterministic models: local optimisations, 1 to 20 (default 3)",
    "n_search": "stochastic models: random-search points, 8 to 1024 (default 64)",
    "n_draws": "predictive-band draws (default 200 deterministic, 40 stochastic)",
    "split": "fraction of observation times used for fitting, 0.2 to 1 (default 0.75)",
    "fixed": "{parameter: value} held fixed", "bounds": "{parameter: [low, high]} search bounds",
    "profiles": "true (default) to compute profile likelihoods and intervals",
    "seed": "seed of the search, the common random numbers and the predictive draws (default: configuration seed)",
    "data_root": "USDE data root holding datasets/ and candidates/ (set by the caller; default: the standard "
                 "data root)",
}
LIMITATIONS = [
    "Fits parameters of a given model; it does not establish that the model is the mechanism.",
    "Stochastic UNDE models are fitted to the mean of seeded realisations: the likelihood ignores the "
    "variability between realisations, so their intervals are optimistic; the predictive band includes it.",
    "A network is never identified: a known network is an input; mean-field and graph-family fits assume one.",
    "Profile intervals rely on the chi-square approximation; with few observations they are approximate.",
]
RANKING_RULE = ("One model is calibrated per run; there is no ranking. The estimate maximises the likelihood of "
                "the training observations; intervals are 95 % profile-likelihood intervals.")


def _opt_bool(o: Mapping[str, Any], key: str, default: bool) -> bool:
    v = o.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"option {key!r} must be true or false")
    return v


def _opt_num_map(o: Mapping[str, Any], key: str) -> dict[str, float]:
    v = o.get(key, {})
    if not isinstance(v, dict) or not all(isinstance(k, str) and isinstance(x, int | float) and not isinstance(x, bool)
                                          for k, x in v.items()):
        raise ValueError(f"option {key!r} must map names to numbers")
    return {k: float(x) for k, x in v.items()}


def _opt_range_map(o: Mapping[str, Any], key: str) -> dict[str, tuple[float, float]]:
    v = o.get(key, {})
    if not isinstance(v, dict):
        raise ValueError(f"option {key!r} must map names to [low, high]")
    out = {}
    for k, x in v.items():
        if (not isinstance(x, list | tuple) or len(x) != 2
                or not all(isinstance(y, int | float) and not isinstance(y, bool) for y in x)):
            raise ValueError(f"option {key!r}: {k!r} must be [low, high]")
        out[str(k)] = (float(x[0]), float(x[1]))
    return out


def _numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def observed_columns(data: LoadedData, config: DiscoveryConfiguration) -> tuple[str | None, dict[str, str], list[str]]:
    """Time column, {column: quantity} and the reasons the selection is unusable."""
    reasons: list[str] = []
    frame = data.frame
    if frame is None:
        return None, {}, ["the data have no table"]
    tcol = config.objective.time_column or data.schema.time_column
    if not tcol:
        reasons.append("no time column: calibration needs a time series")
    elif tcol not in frame.columns:
        reasons.append(f"time column {tcol!r} is not in the data")
    elif not _numeric(frame[tcol]):
        reasons.append(f"time column {tcol!r} is not numeric")
    obs = config.options.get("observed")
    mapping: dict[str, str] = {}
    if obs is not None:
        if not isinstance(obs, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in obs.items()):
            reasons.append("option 'observed' must map column names to quantities")
            return tcol, {}, reasons
        mapping = dict(obs)
    else:
        for c in frame.columns:
            q = AUTO_COLUMNS.get(str(c).lower())
            if q is not None and c != tcol:
                mapping[str(c)] = q
        if not mapping:
            reasons.append("no observed column recognised: give the option observed = {column: quantity}")
    for c, q in mapping.items():
        if q not in QUANTITIES:
            reasons.append(f"column {c!r}: unknown quantity {q!r}; known: {list(QUANTITIES)}")
        elif c not in frame.columns:
            reasons.append(f"observed column {c!r} is not in the data")
        elif not _numeric(frame[c]):
            reasons.append(f"observed column {c!r} is not numeric")
        elif float(np.nanmin(frame[c].to_numpy(dtype=float))) < 0 and q != "cumulative":
            reasons.append(f"observed column {c!r} has negative values")
    return tcol, mapping, reasons


def build_model(o: dict[str, Any], root: Path, seed: int, rb: tuple[tuple[float, float], str],
                population: float | None) -> tuple[CalibrationModel, dict[str, Any], float | None,
                                                    list[DiscoveryWarning]]:
    """The calibration model named by the options ``model`` and ``network`` (shared by D22 and D24).

    Returns the model, its network description (empty without a network), the population
    size (the number of nodes of a known network) and the warnings about assumed networks.
    """
    model_opt = opt_str(o, "model", "reference:km-sir")
    net_opt = opt_str(o, "network", "mean-field")
    fixed = _opt_num_map(o, "fixed")
    bounds = _opt_range_map(o, "bounds")
    warnings: list[DiscoveryWarning] = []
    if model_opt.startswith("reference:"):
        return (ReferenceODE(model_opt.split(":", 1)[1], fixed=fixed, bounds=bounds, rate_bounds=rb), {},
                population, warnings)
    if model_opt.startswith("candidate:"):
        stored = CandidateStore(root).get(model_opt.split(":", 1)[1])
        y0 = _opt_num_map(o, "initial_values") or None
        return CandidateODE(stored, y0=y0, fixed=fixed, bounds=bounds), {}, population, warnings
    pm = model_opt.split(":", 1)[1]
    n_real = opt_int(o, "n_realisations", 20, 1, 500)
    initial = opt_int(o, "initial", 10, 1)
    network: Network
    if net_opt.startswith("known:"):
        gid = net_opt.split(":", 1)[1]
        g = DatasetStore(root / "datasets").load(gid)
        if g.kind != "network" or g.graph is None:
            raise ValueError(f"dataset {gid!r} is not a graph")
        network = KnownNetwork(g.graph, source=f"graph dataset {gid}")
        n_nodes = int(g.graph.n_nodes)
        if population is not None and abs(population - n_nodes) > 0.5:
            raise ValueError(f"population {population:g} differs from the {n_nodes} nodes of the known "
                             "network; the latent states are fractions of its nodes")
        population = float(n_nodes)
    elif net_opt.startswith("fitted:"):
        cid = net_opt.split(":", 1)[1]
        cand = CandidateStore(root).get(cid)
        if cand.kind != "graph-generator":
            raise ValueError(f"candidate {cid} is {cand.kind}; network fitted:<id> needs a graph-generator "
                             "candidate (from D16)")
        network = FittedGenerator(dict(cand.generator_spec), seed=seed, source=f"graph-generator candidate {cid}")
        if population is not None and abs(population - network.n) > 0.5:
            raise ValueError(f"population {population:g} differs from the {network.n} nodes of the fitted "
                             "generator")
        population = float(network.n)
        warnings.append(DiscoveryWarning(code="network-assumed", message=(
            f"no observed network: realisations run on seeded draws from the generator fitted in candidate {cid} "
            f"({cand.generator_spec.get('generator')}); the parameters are conditional on that fit, a candidate, "
            "and the network is not identified")))
    else:
        n_nodes = opt_int(o, "n_nodes", int(population or 0), 0)
        if n_nodes < 2:
            raise ValueError("give n_nodes (or population) for a mean-field or graph-family fit")
        population = population or float(n_nodes)
        if net_opt == "mean-field":
            md = o.get("mean_degree")
            if md is not None and (isinstance(md, bool) or not isinstance(md, int | float) or md <= 0):
                raise ValueError("option 'mean_degree' must be a positive number")
            network = MeanField(n_nodes, float(md) if md is not None else None)
            warnings.append(DiscoveryWarning(code="network-assumed", message=(
                "no network given: the well-mixed (mean-field) ODE was fitted instead of the network model; "
                "the network is not identified and per-edge beta is not determined")))
        else:
            gen = net_opt.split(":", 1)[1]
            network = GraphFamily(gen, n_nodes, _opt_range_map(o, "graph_args"), seed=seed)
            warnings.append(DiscoveryWarning(code="network-assumed", message=(
                f"no network given: realisations run on seeded draws from the {gen} family; the parameters "
                "are conditional on that family and the network is not identified")))
    cal_model = UndeStochastic(pm, network, n_realisations=n_real, initial=initial, fixed=fixed,
                               bounds=bounds, rate_bounds=rb)
    return cal_model, network.describe(), population, warnings


def network_option_ok(net: str) -> bool:
    """Whether the option ``network`` has one of the accepted forms."""
    return net == "mean-field" or any(net.startswith(p) and len(net) > len(p)
                                      for p in ("known:", "graph-family:", "fitted:"))


class CalibrationEngine:
    """D22: calibrate one model (reference system, stored candidate or UNDE PM-003/PM-005) to a time series."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Model calibration", package="calibration-and-inference", status="implemented",
            summary="Maximum-likelihood fit of km-sir, km-seir, stored ODE candidates and UNDE PM-003/PM-005 (with a "
                    "known network, mean-field or a graph family) under an explicit observation model, with "
                    "profile-likelihood intervals, an identifiability report, a posterior-predictive band and a "
                    "held-out forecast.",
            data_kinds=["time-series"], backends=["scipy (L-BFGS-B, Nelder-Mead, qmc)", "unde.ensemble"],
            options=dict(OPTIONS), limitations=list(LIMITATIONS),
            status_reason="deterministic and stochastic calibration tested on synthetic epidemics (known network, "
                          "mean-field, early-epidemic identifiability).")

    # ----------------------------------------------------------- compatibility
    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        warnings: list[str] = []
        if config.objective.task != "calibration":
            reasons.append(f"D22 does calibration (task 'calibration'), not {config.objective.task}")
        if data.kind != "time-series":
            reasons.append(f"needs a time series, got {data.kind}")
        unknown = [k for k in config.options if k not in OPTIONS]
        if unknown:
            reasons.append(f"unknown option(s) {unknown}; known: {sorted(OPTIONS)}")
        if data.frame is not None and data.kind == "time-series":
            tcol, _, col_reasons = observed_columns(data, config)
            reasons += col_reasons
            if not col_reasons and tcol is not None:
                n = int(pd.to_numeric(data.frame[tcol], errors="coerce").notna().sum())
                if n < MIN_ROWS:
                    reasons.append(f"needs at least {MIN_ROWS} rows with a time, found {n}")
        try:
            model = opt_str(config.options, "model", "reference:km-sir")
            if model not in MODELS and not model.startswith("candidate:"):
                reasons.append(f"option 'model' must be one of {list(MODELS)} or candidate:<id>")
            net = opt_str(config.options, "network", "mean-field")
            if not network_option_ok(net):
                reasons.append("option 'network' must be known:<id>, fitted:<candidate id>, mean-field or "
                               "graph-family:<generator>")
            if model.startswith("unde:") and net == "mean-field":
                warnings.append("no network given: the well-mixed (mean-field) ODE is fitted, not the network model")
        except ValueError as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        model = str(config.options.get("model", "reference:km-sir"))
        n = 0 if data.frame is None else len(data.frame)
        if model.startswith("unde:") and not str(config.options.get("network", "mean-field")) == "mean-field":
            r = int(config.options.get("n_realisations", 20))
            secs = 1500 * r * 0.003 * (1 + n / 200)
        else:
            secs = 2500 * 0.01 * (1 + n / 200)
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=150.0,
                                notes=["rough: profile likelihoods dominate; turn them off with profiles=false"])

    # ------------------------------------------------------------------- run
    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D22 cannot run on these data: " + "; ".join(comp.reasons))
        o = dict(config.options)
        root = data_root_option(o, ctx)
        assert data.frame is not None
        tcol, mapping, _ = observed_columns(data, config)
        assert tcol is not None
        frame = data.frame
        t_all = pd.to_numeric(frame[tcol], errors="coerce").to_numpy(dtype=float)
        keep = np.isfinite(t_all)
        t = t_all[keep]
        order = np.argsort(t, kind="stable")
        t = t[order]
        if np.any(np.diff(t) <= 0):
            raise ValueError("the time column has repeated values")
        seed = opt_int(o, "seed", config.seed, 0)
        step = opt_float(o, "step", float(np.median(np.diff(t))), 1e-12)
        rb = rate_bounds_from_times(t)
        population: float | None = opt_float(o, "population", 0.0, 0.0) or None
        ctx.report(0.01, "building the model")
        cal_model, net_info, population, warnings = build_model(o, root, seed, rb, population)
        series = self._series(frame, keep, order, t, mapping, o, population, step)
        t0 = o.get("t0")
        if t0 is not None and (isinstance(t0, bool) or not isinstance(t0, int | float)):
            raise ValueError("option 't0' must be a number")
        nd = o.get("n_draws")
        result = calibrate(
            cal_model, series, split=opt_float(o, "split", 0.75, 0.2, 1.0), t0=None if t0 is None else float(t0),
            seed=seed, n_starts=opt_int(o, "n_starts", 3, 1, 20), n_search=opt_int(o, "n_search", 64, 8, 1024),
            n_draws=None if nd is None else opt_int(o, "n_draws", 0, 10, 5000),
            profiles=_opt_bool(o, "profiles", True), ctx=ctx, network_approach=net_info)
        ident = identifiability_report(result)
        for w in result.warnings:
            warnings.append(DiscoveryWarning(code="calibration", message=w))
        if ident.flat:
            warnings.append(DiscoveryWarning(code="non-identifiable", severity="serious", message=(
                "flat profile likelihood for " + ", ".join(ident.flat) + ": the data do not determine "
                + ("it" if len(ident.flat) == 1 else "them") + " (see details.identifiability)")))
        cand = self._candidates(cal_model, result)
        details: dict[str, Any] = {
            "calibration": result.model_dump(mode="json"),
            "identifiability": ident.model_dump(mode="json"),
            "network_approach": net_info or {"approach": "none (the model has no network)"},
            "observation_model": {c: describe(m) for c, m in result.observation_models.items()},
            "predictive": result.predictive, "forecast": result.forecast,
            "bounds": [b.model_dump(mode="json") for b in result.bounds],
            "model": result.model_info,
            "data_root_source": ("experiment store" if ctx.data_root is not None
                                 else "option data_root" if o.get("data_root") else "default"),
        }
        fe = result.forecast.get("error", {})
        metrics = Metrics(rmse_test=fe.get("rmse"), n_train=result.split.get("n_train", 0),
                          n_test=result.split.get("n_test", 0),
                          extra={"nll_train": result.objective_value,
                                 "predictive_coverage_held_out": result.predictive.get("coverage"),
                                 "relative_rmse_test": fe.get("relative_rmse")})
        res_fit = result.forecast.get("residuals_fit")
        residuals = ResidualDiagnostics.model_validate(res_fit) if res_fit else None
        if residuals is not None:
            residuals.notes.append(
                "observed minus expected value on the fitting block of the first observed column; with Poisson or "
                "negative-binomial noise the spread grows with the expected value by design")
        for c in cand:
            c.metrics = metrics
            c.residuals = residuals
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=cand,
            recommended_id=cand[0].id if cand else None, ranking_rule=RANKING_RULE,
            backends=[BackendRun(backend="scipy" if result.deterministic else "unde.ensemble + scipy", status="ok",
                                 seconds=result.runtime_s, n_candidates=len(cand),
                                 message=result.optimiser)],
            warnings=warnings, split_summary=result.split, details=details)

    @staticmethod
    def _series(frame: pd.DataFrame, keep: Any, order: Any, t: Any, mapping: Mapping[str, str],
                o: dict[str, Any], population: float | None, step: float) -> list[ObservedSeries]:
        noise = opt_str(o, "noise", "poisson", {"poisson", "negative-binomial", "gaussian-log", "none"})
        delay = opt_str(o, "delay", "none", {"none", "fixed", "gamma"})
        kw: dict[str, Any] = {
            "population": population, "rho": opt_float(o, "rho", 1.0, 1e-9, 1.0),
            "fit_rho": _opt_bool(o, "fit_rho", False), "delay": delay,
            "delay_lag": opt_float(o, "delay_lag", 0.0, 0.0), "step": step, "noise": noise,
            "fit_dispersion": _opt_bool(o, "fit_dispersion", False), "fit_sd": _opt_bool(o, "fit_sd", False),
        }
        for k in ("delay_mean", "delay_sd", "dispersion", "sd"):
            if o.get(k) is not None:
                kw[k] = opt_float(o, k, 0.0, 1e-12)
        out = []
        for col, q in mapping.items():
            y = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)[keep][order]
            om = ObservationModel(quantity=q, **kw)
            out.append(ObservedSeries(col, om, np.asarray(t, float), y))
        return out

    @staticmethod
    def _candidates(model: CalibrationModel, result: CalibrationResult) -> list[CandidateEquation]:
        params = list(result.parameters)
        trees: dict[str, Any] = {}
        if isinstance(model, ReferenceODE):
            trees = model.system.trees()
        elif isinstance(model, CandidateODE):
            trees = model.candidate.trees()
        elif isinstance(model, UndeStochastic) and isinstance(model.network, MeanField):
            from ...expressions import rename

            trees = {k: rename(v, {"beta": "beta_mf"}) for k, v in ref.get(model.info["reference"]).trees().items()}
        out = []
        if trees:
            for k, (state, e) in enumerate(trees.items()):
                out.append(CandidateEquation(
                    id=f"cal-{k + 1:03d}", expression=to_dict(e), infix=to_infix(e), latex=to_latex(e), lhs=state,
                    complexity=complexity(e), n_constants=0, parameters=params, backend=result.model,
                    recommended=k == 0))
        else:
            name = result.model.replace("unde:", "").replace("-", "_")
            out.append(CandidateEquation(
                id="cal-001", expression=to_dict(Var(name)), infix=f"{result.model} ({model.describe()['name']})",
                latex=r"\text{" + result.model + "}", complexity=1, n_constants=0, parameters=params,
                backend=result.model, recommended=True,
                units_note="placeholder expression naming the stochastic UNDE model (no closed-form equation)"))
        return out


__all__ = ["ENGINE_ID", "MODELS", "OPTIONS", "CalibrationEngine", "build_model", "network_option_ok",
           "observed_columns"]
