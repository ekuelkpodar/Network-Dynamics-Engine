"""D24 simulation-based inference engine: a posterior for a stochastic (or deterministic) model's parameters.

One model is inferred per run (option ``model``, as in D22: ``unde:PM-003``,
``unde:PM-005``, ``reference:km-sir``, ``reference:km-seir`` or ``candidate:<id>``), on
the network named by ``network`` (``known:<dataset>``, ``fitted:<D16 candidate>``,
``graph-family:<generator>`` or ``mean-field``), under the D22 observation options.
Each simulation is ONE stochastic realisation with observation noise, so the posterior
includes the variability between realisations that D22's mean fit ignores.

Methods (option ``method``): ``abc-rejection`` (default) and ``npe`` on a cached,
amortised reference table, or ``abc-smc``. Everything is seeded; the posterior is a
candidate result, never a UNDE model. See ``docs/SIMULATION_BASED_INFERENCE.md``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from ...discovery.base import RunContext, opt_float, opt_int, opt_str
from ...expressions import Var, to_dict
from ...ingestion.readers import LoadedData
from ...observation import describe
from ...schemas import (
    BackendRun,
    CandidateEquation,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    ParameterEstimate,
    ResourceEstimate,
)
from ..calibration.engine import (
    MIN_ROWS,
    MODELS,
    CalibrationEngine,
    _opt_bool,
    build_model,
    network_option_ok,
    observed_columns,
)
from ..calibration.engine import OPTIONS as D22_OPTIONS
from ..calibration.models import UndeStochastic, rate_bounds_from_times
from ..compatibility import data_root_option
from . import npe as npe_mod
from .priors import prior_from_bounds
from .problem import METHODS, SUMMARIES, Problem, diagnose, infer, predictive, table_for
from .sbc import LEVELS

ENGINE_ID = "D24"
TASK = "simulation-based-inference"
EVIDENCE_STATUS = "candidate"
_SHARED = ("model", "network", "graph_args", "n_nodes", "observed", "population", "rho", "noise", "dispersion", "sd",
           "delay", "delay_lag", "delay_mean", "delay_sd", "step", "initial", "initial_values", "fixed", "bounds",
           "seed", "data_root")
OPTIONS: dict[str, str] = {k: D22_OPTIONS[k] for k in _SHARED}
OPTIONS.update({
    "network": D22_OPTIONS["network"] + "; with graph-family or fitted, n_realisations graphs are drawn once and "
               "simulation k runs on graph k mod n_realisations",
    "n_realisations": "graph-family / fitted networks: number of graphs drawn (default 20)",
    "method": f"one of {list(METHODS)} (default abc-rejection)",
    "n_simulations": "reference-table size for abc-rejection and npe, 100 to 200000 (default 20000)",
    "accept_fraction": "abc-rejection: fraction of the table accepted, 0.0005 to 0.5 (default 0.005)",
    "regression_adjust": "abc-rejection: true for the Beaumont et al. (2002) local-linear adjustment (default false)",
    "n_particles": "abc-smc: particles, 50 to 5000 (default 1000)",
    "max_generations": "abc-smc: generations, 2 to 30 (default 10)",
    "max_simulations": "abc-smc: simulation budget, 1000 to 1000000 (default 200000)",
    "summaries": f"one of {list(SUMMARIES)} (default patterns: peak time and value, final size or area, growth "
                 "rate, time to half-peak, the series at 10 times; series: every observation, log(1 + y))",
    "prior": "{parameter: {dist: uniform | log-uniform, low, high}}; default uniform over the search bounds",
    "n_predictive": "posterior-predictive realisations, 20 to 2000 (default 200)",
    "npe_max_epochs": "npe: maximum training epochs, 10 to 5000 (default 500)",
    "forecast_times": "times (from the same start) at which the posterior predictive is also reported, e.g. a "
                      "held-out block (details.forecast)",
})
LIMITATIONS = [
    "The posterior is conditional on the model, the network (known, fitted or a family) and the observation model; "
    "none of them is inferred.",
    "ABC is approximate: with a tolerance above zero and summaries that are not sufficient the posterior is wider "
    "than the exact one (and can be biased); coverage is checked by SBC in the benchmark, not per run.",
    "NPE needs the optional sbi extra (torch); its network is retrained every run (nothing is saved). It failed "
    "the coverage check for beta (intervals too narrow), so prefer ABC rejection where coverage matters.",
    "Observation parameters (rho, dispersion, sd) are held at their given values; they are not inferred.",
    "With a graph family or a fitted generator the graphs are drawn once per run (n_realisations of them), not per "
    "simulation.",
]
RANKING_RULE = ("One model per run; there is no ranking. The reported estimate is the posterior median with the "
                "central 95 % posterior interval.")


class SbiEngine:
    """D24: likelihood-free posterior (ABC rejection, ABC-SMC or NPE) for one model."""

    def metadata(self) -> DiscoveryEngineSpec:
        ok, why = npe_mod.available()
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Simulation-based inference", package="calibration-and-inference",
            status="implemented",
            summary="Posterior distributions for km-sir, km-seir, stored ODE candidates and UNDE PM-003/PM-005 (on a "
                    "known network, a D16 fitted generator, a graph family or mean-field) by ABC rejection, ABC-SMC "
                    "or neural posterior estimation, from single seeded realisations with observation noise; with a "
                    "posterior-predictive check on epidemic patterns.",
            data_kinds=["time-series"],
            backends=["numpy (ABC rejection, ABC-SMC)", "unde.ensemble",
                      "sbi + torch (NPE, optional extra)" + ("" if ok else f" — unavailable: {why}")],
            options=dict(OPTIONS), limitations=list(LIMITATIONS),
            status_reason="ABC rejection passes simulation-based calibration on SIR on a Barabasi-Albert graph "
                          "over 100 datasets; NPE failed it for beta (81 of 100 at 90 %) and its results carry the "
                          "warning npe-coverage-failed (usde bench --sbi; docs/BENCHMARKS_DISCOVERY.md).")

    # ----------------------------------------------------------- compatibility
    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        warnings: list[str] = []
        if config.objective.task != TASK:
            reasons.append(f"D24 does simulation-based inference (task {TASK!r}), not {config.objective.task}")
        if data.kind != "time-series":
            reasons.append(f"needs a time series, got {data.kind}")
        unknown = [k for k in config.options if k not in OPTIONS]
        if unknown:
            reasons.append(f"unknown option(s) {unknown}; known: {sorted(OPTIONS)}")
        if data.frame is not None and data.kind == "time-series":
            tcol, mapping, col_reasons = observed_columns(data, config)
            reasons += col_reasons
            if not col_reasons and tcol is not None:
                n = int(pd.to_numeric(data.frame[tcol], errors="coerce").notna().sum())
                if n < MIN_ROWS:
                    reasons.append(f"needs at least {MIN_ROWS} rows with a time, found {n}")
                for c in mapping:
                    if data.frame[c].isna().any():
                        reasons.append(f"observed column {c!r} has missing values; D24 needs complete columns")
        try:
            o = config.options
            model = opt_str(o, "model", "unde:PM-003")
            if model not in MODELS and not model.startswith("candidate:"):
                reasons.append(f"option 'model' must be one of {list(MODELS)} or candidate:<id>")
            net = opt_str(o, "network", "mean-field")
            if not network_option_ok(net):
                reasons.append("option 'network' must be known:<id>, fitted:<candidate id>, mean-field or "
                               "graph-family:<generator>")
            if model.startswith("unde:") and net == "mean-field":
                warnings.append("no network given: the well-mixed (mean-field) ODE is simulated, not the network "
                                "model")
            method = opt_str(o, "method", "abc-rejection", set(METHODS))
            opt_str(o, "summaries", "patterns", set(SUMMARIES))
            if method == "npe":
                ok, why = npe_mod.available()
                if not ok:
                    warnings.append(f"npe-unavailable: {why}")
        except ValueError as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        o = config.options
        method = str(o.get("method", "abc-rejection"))
        n = int(o.get("n_simulations", 20000)) if method != "abc-smc" else 30 * int(o.get("n_particles", 1000))
        per = 0.01 if str(o.get("model", "unde:PM-003")).startswith("unde:") else 0.003
        secs = n * per + int(o.get("n_predictive", 200)) * per + (90.0 if method == "npe" else 0.0)
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=300.0 if method == "npe" else 150.0,
                                notes=["rough: one simulation takes about 10 ms for SIR on 500 nodes; a cached "
                                       "reference table is not simulated again"])

    # ------------------------------------------------------------------- run
    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        started = time.monotonic()
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D24 cannot run on these data: " + "; ".join(comp.reasons))
        o = dict(config.options)
        o.setdefault("model", "unde:PM-003")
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
        method = opt_str(o, "method", "abc-rejection", set(METHODS))
        summary_kind = opt_str(o, "summaries", "patterns", set(SUMMARIES))
        step = opt_float(o, "step", float(np.median(np.diff(t))), 1e-12)
        population: float | None = opt_float(o, "population", 0.0, 0.0) or None
        rb = rate_bounds_from_times(t)
        ctx.report(0.01, "building the model")
        model, net_info, population, warnings = build_model(o, root, seed, rb, population)
        series = CalibrationEngine._series(frame, keep, order, t, mapping, o, population, step)
        prior_opt = o.get("prior", {})
        if not isinstance(prior_opt, dict):
            raise ValueError("option 'prior' must map parameters to {dist, low, high}")
        prior = prior_from_bounds(model.param_names, model.bounds, model.bound_origin, prior_opt)
        problem = Problem(model, series, prior, summary_kind)
        s_obs = problem.summarise_observed()
        backend = "numpy" + (" + unde.ensemble" if isinstance(model, UndeStochastic) else "")
        base_details: dict[str, Any] = {
            "method": method, "seed": seed, "evidence_status": EVIDENCE_STATUS, "prior": prior.to_dict(),
            "model": model.describe(), "network_approach": net_info or {"approach": "none (the model has no network)"},
            "observation_model": {s.column: describe(s.model) for s in series},
            "summaries": {"kind": summary_kind, "names": problem.summary_names(),
                          "observed": [float(x) for x in s_obs]},
            "assumptions": self._assumptions(problem, method),
            "data_root_source": ("experiment store" if ctx.data_root is not None
                                 else "option data_root" if o.get("data_root") else "default"),
        }
        table = None
        npe_fit = None
        if method == "npe":
            ok, why = npe_mod.available()
            if not ok:
                warnings.append(DiscoveryWarning(code="npe-unavailable", severity="serious", message=why))
                return DiscoveryResult(
                    engine_id=ENGINE_ID, configuration=config, candidates=[], ranking_rule=RANKING_RULE,
                    backends=[BackendRun(backend="sbi", status="unavailable", message=why)], warnings=warnings,
                    details={**base_details, "posterior": None})
        if method in ("abc-rejection", "npe"):
            n_sim = opt_int(o, "n_simulations", 20000, 100, 200_000)
            table = table_for(problem, n_sim, seed=seed, cache_dir=root / "sbi-reference", ctx=ctx)
            base_details["reference_table"] = {"n": table.n, "failed": table.n_failed, "cached": table.cached,
                                               "key": table.key}
            if table.n_failed:
                warnings.append(DiscoveryWarning(code="simulations-failed", message=(
                    f"{table.n_failed} of {table.n + table.n_failed} reference simulations failed and were dropped")))
        if method == "npe":
            assert table is not None
            ctx.report(0.6, "training the neural posterior estimator")
            npe_fit = npe_mod.train(table, seed=seed, max_epochs=opt_int(o, "npe_max_epochs", 500, 10, 5000),
                                    ctx=ctx)
            backend = f"{npe_fit.info['package']} (SNPE-C, MAF)"
            warnings.append(DiscoveryWarning(code="npe-coverage-failed", severity="serious", message=(
                "NPE failed the WP-S4 coverage check (SIR on a Barabasi-Albert graph, 100 datasets): its central "
                "90 % interval covered beta in 81 of 100 datasets, below the 82-97 acceptance region, so its "
                "intervals may be too narrow; ABC rejection passed the same check (docs/BENCHMARKS_DISCOVERY.md)")))
        ctx.report(0.7, f"posterior ({method})")
        post = infer(problem, method, s_obs, table=table, npe_fit=npe_fit,
                     accept_fraction=opt_float(o, "accept_fraction", 0.005, 0.0005, 0.5),
                     adjust=_opt_bool(o, "regression_adjust", False),
                     n_particles=opt_int(o, "n_particles", 1000, 50, 5000),
                     max_generations=opt_int(o, "max_generations", 10, 2, 30),
                     max_simulations=opt_int(o, "max_simulations", 200_000, 1000, 1_000_000), seed=seed, ctx=ctx)
        summ = problem_summary(problem, post, seed)
        ctx.report(0.8, "posterior predictive")
        pred = predictive(problem, post, opt_int(o, "n_predictive", 200, 20, 2000), seed, ctx)
        forecast = None
        ft = o.get("forecast_times")
        if ft is not None:
            if not isinstance(ft, list) or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in ft):
                raise ValueError("option 'forecast_times' must be a list of numbers")
            ctx.report(0.9, "posterior predictive at the forecast times")
            forecast = predictive(problem.at_times(np.asarray(ft, float)), post,
                                  opt_int(o, "n_predictive", 200, 20, 2000), seed + 1, ctx)
        warns, check = diagnose(problem, post, summ, pred)
        warnings += warns
        params = [ParameterEstimate(name=n, value=v["median"], low=v["q2.5"], high=v["q97.5"],
                                    method=f"posterior median and central 95 % interval ({post.method})")
                  for n, v in summ["parameters"].items()]
        params += [ParameterEstimate(name=k, value=v, fixed=True, method="held fixed") for k, v in model.fixed.items()]
        cand = CandidateEquation(
            id="sbi-001", expression=to_dict(Var(model.label.replace(":", "_").replace("-", "_"))),
            infix=f"{model.label} ({model.describe().get('name', '')}) posterior", latex=r"\text{" + model.label + "}",
            complexity=1, n_constants=0, parameters=params, backend=model.label, recommended=True,
            units_note="placeholder expression naming the model; the result is the posterior in details.posterior")
        details = {**base_details,
                   "posterior": summ, "method_info": {"name": post.method, "n_simulations": post.n_simulations,
                                                      "tolerance": post.tolerance, **post.info},
                   "predictive": pred, "predictive_check": check, "forecast": forecast,
                   "coverage_levels": list(LEVELS)}
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=[cand], recommended_id=cand.id,
            ranking_rule=RANKING_RULE,
            backends=[BackendRun(backend=backend, status="ok", n_candidates=1, message=post.method,
                                 seconds=round(time.monotonic() - started, 2))],
            warnings=warnings, details=details)

    @staticmethod
    def _assumptions(problem: Problem, method: str) -> list[str]:
        out = ["each simulation is one seeded stochastic realisation (UNDE models) followed by the observation model's "
               "noise; the posterior is conditional on the model, the network and the observation model",
               "the prior is stated in details.prior; parameters not listed there are held fixed"]
        if method.startswith("abc"):
            out.append("ABC: the posterior given the summaries within a tolerance, not given the full data; it "
                       "approximates the exact posterior")
        else:
            out.append("NPE: a normalising flow approximates the posterior given the summaries; its accuracy "
                       "depends on the reference table and the training")
        return out


def problem_summary(problem: Problem, post: Any, seed: int) -> dict[str, Any]:
    from .abc import summarise

    return summarise(post, problem.prior, seed)


__all__ = ["ENGINE_ID", "EVIDENCE_STATUS", "OPTIONS", "TASK", "SbiEngine"]
