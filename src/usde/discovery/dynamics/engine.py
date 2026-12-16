"""D12 system identification: sparse candidate equations ``dx/dt = f(x)`` from a time series.

The engine estimates time derivatives on the TRAINING block (the first 60 % of the
samples), fits sparse models over a library of candidate terms (with PySINDy or the
built-in STLSQ), ranks every candidate system by FORWARD SIMULATION on the VALIDATION
block (the next 20 %), and scores the recommendation once on the TEST block (the last
20 %). Every result is a *candidate*: a system of equations consistent with these
data, not a law of nature. See ``docs/SYSTEM_IDENTIFICATION.md``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import comb
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ...candidates import CandidateModel, CandidateParameter
from ...derivatives import (
    DerivativeError,
    estimate_derivative,
    is_uniform,
    noise_estimate,
    tv_available,
)
from ...expressions import (
    Binary,
    Const,
    Expr,
    ExpressionError,
    Var,
    complexity,
    free_constants,
    sum_of,
    to_dict,
    to_infix,
    to_latex,
)
from ...ingestion.readers import LoadedData
from ...schemas import (
    BackendRun,
    CandidateEquation,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    Metrics,
    ParameterEstimate,
    ResourceEstimate,
)
from ...simulation.ode import integrate, ode_rhs
from ...validation import pareto_front, split_indices
from ..base import Cancelled, RunContext, opt_float, opt_int, opt_str
from . import builtin, sindy_backend
from .embedding import delay_embed, delay_names
from .library import LIBRARIES, Term, build_library, library_matrix, parameter_name, term_expression

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

ENGINE_ID = "D12"
BACKENDS: tuple[str, ...] = ("sindy", "builtin-stlsq")
DERIVATIVES: tuple[str, ...] = ("savgol", "spline", "fd", "tv")
OPTIMIZERS: tuple[str, ...] = ("stlsq", "sr3")
MIN_ROWS = 30
#: thresholds of the path (scaled units, see builtin.py)
THRESHOLDS: FloatArray = np.geomspace(1e-3, 10.0, 30)
#: recommendation tolerance: relative and absolute slack on the best validation error (the absolute
#: slack, half a percent of each state's training standard deviation, treats errors that small as equal)
REL_TOL = 0.10
ABS_TOL = 0.005
#: chaotic detection: lambda_max * (duration of the validation block) above this
LYAPUNOV_LIMIT = 2.0
#: chaotic ranking: pointwise error over at most this many validation samples
SHORT_HORIZON = 10
#: chaotic ranking: longest invariant-statistics simulation, in samples
INVARIANT_MAX_SAMPLES = 2000
#: warnings
COND_LIMIT = 1e5
CORR_LIMIT = 0.999
SAMPLES_PER_TERM = 10
HIGH_NOISE = 0.10
POOR_FIT = 0.5
#: a simulation stops (as failed) when a state leaves the training range by this many ranges
BLOWUP_RANGES = 10.0
#: a simulation stops (as failed) after this many right-hand-side evaluations
MAX_RHS_CALLS = 50_000

RANKING_RULE = (
    "Every candidate system is simulated forward from the observed state at the first validation sample "
    "and compared with the observed validation block: the validation error is the mean over states of "
    "RMSE(simulated - observed) / sd(state on the training block); a failed or diverging simulation has "
    "infinite error. For a chaotic system (option chaotic=true, or detected: the best candidate under that "
    f"error has a maximal Lyapunov exponent lambda with lambda x (validation duration) > {LYAPUNOV_LIMIT}) "
    f"the validation error is instead the same normalised error over the first {SHORT_HORIZON} validation "
    "samples plus the invariant-statistics error (mean over states of (|difference of means| + |difference "
    "of standard deviations|) / sd on the training block, between a simulation over the training plus "
    "validation span and the data there). The Pareto front is taken over (validation error, number of "
    "active terms). The recommendation is the front member with the fewest active terms whose validation "
    f"error is at most (1 + {REL_TOL}) x the best validation error + {ABS_TOL}; ties go to the lower "
    "validation error. The test block is scored once, for the recommendation only, after this ranking."
)

OPTIONS: dict[str, str] = {
    "backend": "sindy (PySINDy, default when installed) or builtin-stlsq",
    "derivative": "savgol (default), spline, fd or tv: how dx/dt is estimated on the training block",
    "resample": "true to let savgol and tv run on irregular samples by resampling (default false)",
    "library": "polynomial (default), fourier, polynomial+fourier or custom",
    "degree": "largest polynomial degree, 1 to 3 (default 2)",
    "fourier_frequencies": "number of frequencies of the fourier library, 1 to 5 (default 1)",
    "custom_terms": "list of term expressions over the state names, e.g. ['x*sin(y)']; with library "
                    "custom they are the library (plus a constant), otherwise they are added to it",
    "optimizer": "stlsq (default) or sr3 (sindy backend only)",
    "threshold": "one sparsity threshold (scaled units, see the docs); default: a grid of "
                 f"{len(THRESHOLDS)} thresholds from {THRESHOLDS[0]:g} to {THRESHOLDS[-1]:g}, chosen by validation",
    "refine": "true (default) to add the per-state best-subset refinement candidates; ignored with a fixed "
              "threshold or the weak form",
    "ensemble": "true (default) for bootstrap / ensemble-SINDy inclusion probabilities of each term",
    "ensemble_models": "number of bootstrap models, 5 to 200 (default 20)",
    "weak_form": "true for weak-form SINDy (sindy backend, polynomial library, uniform grid; experimental; "
                 "default false)",
    "weak_domains": "number of weak-form subdomains, 10 to 1000 (default 100)",
    "embedding": "Takens delay embedding of a single state: {'dimension': 2..10, 'lag': samples >= 1}",
    "chaotic": "true, false or 'auto' (default): rank on a short horizon plus invariant statistics",
    "seed": "random seed of the ensemble; default the configuration's seed",
}

LIMITATIONS = [
    "Finds candidate systems consistent with these data; it cannot establish that a system is the "
    "mechanism or that it is causal.",
    "Only autonomous systems dx/dt = f(x) with f a sparse sum of library terms; inputs u(t) are not used.",
    "Terms outside the library are never found; a missing state can only be compensated by a delay "
    "embedding, which gives a model of the delay coordinates.",
    "Derivative estimates bias coefficients when the sampling is coarse or the noise high.",
    "Weak-form SINDy is experimental.",
]


@dataclass
class _Data:
    time_column: str
    states: list[str]
    t: FloatArray
    x: FloatArray  # (n, m)
    n_dropped: int
    embedded_from: str | None = None


@dataclass(eq=False)
class _System:
    support: BoolArray  # (n_terms, n_states)
    coef: FloatArray  # (n_terms, n_states)
    origin: str
    rule: tuple[str, float]
    n_active: int = 0
    error: float = float("inf")
    pointwise: float = float("inf")
    details: dict[str, Any] = field(default_factory=dict)


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def _columns(data: LoadedData, config: DiscoveryConfiguration) -> tuple[str | None, list[str], list[str]]:
    """Time column, states and the reasons the selection is unusable."""
    reasons: list[str] = []
    frame = data.frame
    if frame is None:
        return None, [], ["the data have no table"]
    tcol = config.objective.time_column or data.schema.time_column
    if not tcol:
        reasons.append("no time column: D12 needs a time series with a time column")
    elif tcol not in frame.columns:
        reasons.append(f"time column {tcol!r} is not in the data")
    elif not _is_numeric(frame[tcol]):
        reasons.append(f"time column {tcol!r} is not numeric")
    if config.objective.states:
        states = list(config.objective.states)
        for s in states:
            if s not in frame.columns:
                reasons.append(f"state column {s!r} is not in the data")
            elif not _is_numeric(frame[s]):
                reasons.append(f"state column {s!r} is not numeric")
        if tcol in states:
            reasons.append("the time column is also listed as a state")
    else:
        ids = {v.name for v in data.schema.variables if v.role == "id"}
        states = [str(c) for c in frame.columns if c != tcol and c not in ids and _is_numeric(frame[c])]
    if not states:
        reasons.append("no numeric state column")
    for s in states:
        if not s.isidentifier() or s == "t" or s.endswith(("_i", "_j")):
            reasons.append(f"state name {s!r} must be an identifier other than 't' not ending in _i or _j "
                           "(rename the column)")
    if len(set(states)) != len(states):
        reasons.append("a state is listed twice")
    return tcol, states, reasons


def _parse_embedding(o: dict[str, Any]) -> tuple[int, int] | None:
    emb = o.get("embedding")
    if emb is None or emb is False:
        return None
    if not isinstance(emb, dict) or set(emb) - {"dimension", "lag"}:
        raise ValueError("option 'embedding' must be {'dimension': int, 'lag': int}")
    return opt_int(emb, "dimension", 3, 2, 10), opt_int(emb, "lag", 1, 1, 10_000)


def _opt_bool(o: dict[str, Any], key: str, default: bool) -> bool:
    v = o.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"option {key!r} must be true or false")
    return v


@dataclass
class _Options:
    backend: str
    derivative: str
    resample: bool
    library: str
    degree: int
    n_freq: int
    custom_terms: list[str]
    optimizer: str
    threshold: float | None
    refine: bool
    ensemble: bool
    ensemble_models: int
    weak_form: bool
    weak_domains: int
    embedding: tuple[int, int] | None
    chaotic: str
    seed: int


def _options(config: DiscoveryConfiguration) -> _Options:
    o = config.options
    known = set(OPTIONS)
    unknown = sorted(set(o) - known)
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; D12 options: {sorted(known)}")
    sindy_ok, _ = sindy_backend.available()
    default_backend = "sindy" if sindy_ok else "builtin-stlsq"
    if config.backends:
        if len(config.backends) != 1 or config.backends[0] not in BACKENDS:
            raise ValueError(f"D12 runs one backend: one of {list(BACKENDS)}")
        backend = config.backends[0]
    else:
        backend = opt_str(o, "backend", default_backend, set(BACKENDS))
    custom = o.get("custom_terms", [])
    if not isinstance(custom, list) or not all(isinstance(c, str) for c in custom):
        raise ValueError("option 'custom_terms' must be a list of expression texts")
    thr_raw = o.get("threshold")
    threshold = None if thr_raw is None else opt_float(o, "threshold", 0.1, 1e-8, 1e3)
    chaotic_raw = o.get("chaotic", "auto")
    if chaotic_raw is True or chaotic_raw is False:
        chaotic = "true" if chaotic_raw else "false"
    elif chaotic_raw == "auto":
        chaotic = "auto"
    else:
        raise ValueError("option 'chaotic' must be true, false or 'auto'")
    out = _Options(
        backend=backend,
        derivative=opt_str(o, "derivative", "savgol", set(DERIVATIVES)),
        resample=_opt_bool(o, "resample", False),
        library=opt_str(o, "library", "polynomial", set(LIBRARIES)),
        degree=opt_int(o, "degree", 2, 1, 3),
        n_freq=opt_int(o, "fourier_frequencies", 1, 1, 5),
        custom_terms=list(custom),
        optimizer=opt_str(o, "optimizer", "stlsq", set(OPTIMIZERS)),
        threshold=threshold,
        refine=_opt_bool(o, "refine", True),
        ensemble=_opt_bool(o, "ensemble", True),
        ensemble_models=opt_int(o, "ensemble_models", 20, 5, 200),
        weak_form=_opt_bool(o, "weak_form", False),
        weak_domains=opt_int(o, "weak_domains", 100, 10, 1000),
        embedding=_parse_embedding(o),
        chaotic=chaotic,
        seed=opt_int(o, "seed", config.seed, 0, 2**32 - 1),
    )
    if out.library == "custom" and not out.custom_terms:
        raise ValueError("library 'custom' needs custom_terms")
    if out.optimizer == "sr3" and out.backend != "sindy":
        raise ValueError("optimizer 'sr3' needs the sindy backend")
    if out.weak_form and out.backend != "sindy":
        raise ValueError("weak_form needs the sindy backend")
    if out.weak_form and (out.library != "polynomial" or out.custom_terms):
        raise ValueError("weak_form supports the polynomial library only (without custom terms)")
    return out


def recommend(errors: Sequence[float], n_active: Sequence[int]) -> int | None:
    """Index of the recommended candidate under :data:`RANKING_RULE` (``None`` if none is finite)."""
    finite = [i for i, e in enumerate(errors) if np.isfinite(e)]
    if not finite:
        return None
    best = min(errors[i] for i in finite)
    ok = [i for i in finite if errors[i] <= (1.0 + REL_TOL) * best + ABS_TOL]
    return min(ok, key=lambda i: (n_active[i], errors[i], i))


class SystemIdentificationEngine:
    """D12: sparse identification of ``dx/dt = f(x)`` with PySINDy or a built-in STLSQ."""

    def metadata(self) -> DiscoveryEngineSpec:
        ok, _ = sindy_backend.available()
        backends = [f"sindy (PySINDy {sindy_backend.version()}, MIT)" if ok else
                    "sindy (unavailable: pysindy not installed)", "builtin-stlsq"]
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="System identification", package="dynamics", status="implemented",
            summary="Sparse candidate equations dx/dt = f(x) from time series, ranked by forward simulation "
                    "on a held-out block, with a Pareto front of accuracy against the number of terms.",
            data_kinds=["time-series"], backends=backends, options=dict(OPTIONS), limitations=list(LIMITATIONS),
            status_reason="PySINDy and built-in STLSQ backends tested on Lotka-Volterra, SIR and Lorenz-63; "
                          "weak form experimental.")

    # ----------------------------------------------------------- compatibility

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        warnings: list[str] = []
        if data.kind != "time-series":
            if data.kind == "table":
                reasons.append("needs a time series: these data are a table without a time column")
            else:
                reasons.append(f"needs a time series, got {data.kind}")
        if config.objective.task != "dynamics":
            reasons.append(f"D12 does system identification (task 'dynamics'), not {config.objective.task}")
        if data.frame is not None and data.kind == "time-series":
            tcol, states, col_reasons = _columns(data, config)
            reasons += col_reasons
            if not col_reasons and tcol is not None:
                sub = data.frame[[tcol, *states]].apply(pd.to_numeric, errors="coerce")
                n = int(np.all(np.isfinite(sub.to_numpy(dtype=float)), axis=1).sum())
                if n < MIN_ROWS:
                    reasons.append(f"needs at least {MIN_ROWS} complete rows, found {n}")
                elif n < 100:
                    warnings.append(f"only {n} complete rows: the validation and test blocks are short")
        elif data.frame is None and data.kind == "time-series":
            reasons.append("the data have no table")
        try:
            opts = _options(config)
            if opts.backend == "sindy":
                ok, why = sindy_backend.available()
                if not ok:
                    reasons.append(f"backend sindy is unavailable: {why}")
            if opts.derivative == "tv":
                ok, why = tv_available()
                if not ok:
                    reasons.append(f"derivative 'tv' is unavailable: {why}")
            if opts.weak_form:
                warnings.append("weak_form is experimental")
        except ValueError as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n = 0 if data.frame is None else len(data.frame)
        _, states, _ = _columns(data, config) if data.frame is not None else (None, [], [])
        m = max(1, len(states))
        try:
            opts = _options(config)
            n_models = opts.ensemble_models if opts.ensemble else 0
            deg = opts.degree
        except ValueError:
            n_models, deg = 20, 2
        n_terms = comb(m + deg, deg)
        secs = 2.0 + 40 * 0.05 * m * (1 + n / 1000) + n_models * 0.05 * m + 0.6 * n * m * 2e-4
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(80 + n * n_terms * 8 * 30 / 1e6, 1),
                                notes=["rough estimate: forward simulation of each candidate dominates",
                                       "chaotic systems add a long simulation per candidate"])

    # ------------------------------------------------------------------- run

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        opts = _options(config)
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D12 cannot run on these data: " + "; ".join(comp.reasons))
        ctx.report(0.0, "preparing data")
        warnings: list[DiscoveryWarning] = []
        prep = self._prepare(data, config, opts, warnings)
        states = prep.states
        m = len(states)
        n = prep.t.size
        tr, va, te = split_indices(n, "blocked", seed=opts.seed)
        t_tr, x_tr = prep.t[tr], prep.x[tr]
        if opts.weak_form and not is_uniform(prep.t):
            raise ValueError("weak_form needs uniformly spaced samples")
        split_summary: dict[str, Any] = {
            "kind": "blocked", "n_train": int(tr.size), "n_validation": int(va.size), "n_test": int(te.size),
            "rows_used": n, "rows_dropped": prep.n_dropped, "time_column": prep.time_column,
            "train_time": [float(prep.t[tr[0]]), float(prep.t[tr[-1]])],
            "validation_time": [float(prep.t[va[0]]), float(prep.t[va[-1]])],
            "test_time": [float(prep.t[te[0]]), float(prep.t[te[-1]])],
        }
        if config.split != "blocked":
            split_summary["note"] = (f"D12 always uses a blocked time split (first 60 % train, next 20 % "
                                     f"validation, last 20 % test); the configuration's split {config.split!r} "
                                     "is not used")

        # ------------------------------------------- derivatives (train only)
        ctx.report(0.05, "estimating derivatives on the training block")
        deriv_details: dict[str, Any] = {}
        noise = np.zeros(m)
        xdot = np.zeros_like(x_tr)
        for j, s in enumerate(states):
            if opts.weak_form:
                noise[j] = noise_estimate(t_tr, x_tr[:, j])
                deriv_details[s] = {"method": "weak form (no pointwise derivative)", "noise_sd": float(noise[j])}
                continue
            try:
                est = estimate_derivative(t_tr, x_tr[:, j], opts.derivative, resample=opts.resample)
            except DerivativeError as e:
                raise ValueError(f"derivative of {s!r}: {e}") from e
            xdot[:, j] = est.values
            noise[j] = est.noise_sd
            deriv_details[s] = est.summary()
            for w in est.warnings:
                code = "fd-noisy" if w.startswith("finite differences") else "derivative"
                warnings.append(DiscoveryWarning(code=code, message=f"{s}: {w}"))
        sd_tr = np.std(x_tr, axis=0)
        sd_tr = np.where(sd_tr > 0, sd_tr, 1.0)
        noise_ratio = {s: float(noise[j] / sd_tr[j]) for j, s in enumerate(states)}

        # ------------------------------------------------------------ library
        terms = build_library(states, opts.library, opts.degree, opts.n_freq, opts.custom_terms)
        custom = [tm for tm in terms if tm.origin == "custom"]
        env_tr = {s: x_tr[:, j] for j, s in enumerate(states)}
        theta = library_matrix(terms, env_tr, tr.size)
        if not np.all(np.isfinite(theta)):
            raise ValueError("a library term is not finite on the training data (check custom terms)")
        warnings += self._identifiability(theta, terms, tr.size)

        # ------------------------------------------- candidate systems (train only)
        ctx.report(0.15, f"fitting sparse models ({opts.backend})")
        thresholds = [opts.threshold] if opts.threshold is not None else [float(v) for v in THRESHOLDS]
        runs: list[BackendRun] = []
        t0 = time.monotonic()
        sfit: sindy_backend.SindyFit | None = None
        theta_n, y_n, _, sd_dot = builtin.scale(theta, xdot)
        path: list[tuple[float, BoolArray, FloatArray]] = []
        if opts.backend == "sindy":
            sfit = sindy_backend.SindyFit(states, opts.library, opts.degree, opts.n_freq, custom, opts.optimizer)
            for lam in thresholds:
                ctx.check()
                try:
                    coef = (sfit.fit_weak(t_tr, x_tr, lam, opts.weak_domains) if opts.weak_form
                            else sfit.fit(t_tr, x_tr, xdot, sd_dot, lam))
                except Cancelled:
                    raise
                except Exception as e:  # report which backend failed and how
                    raise RuntimeError(f"the PySINDy backend failed at threshold {lam:g}: "
                                       f"{type(e).__name__}: {e}") from e
                path.append((lam, coef != 0.0, coef))
            assert sfit.terms is not None
            if [tm.label for tm in sfit.terms] != [tm.label for tm in terms]:
                terms = sfit.terms  # PySINDy's own order and definitions win
                theta = library_matrix(terms, env_tr, tr.size)
                theta_n, y_n, _, sd_dot = builtin.scale(theta, xdot)
        else:
            for lam, sup in builtin.stlsq_path(theta_n, y_n, thresholds, ctx.check):
                path.append((lam, sup, builtin.refit(theta, xdot, sup)))
        systems: list[_System] = []
        seen: set[bytes] = set()
        name = "PySINDy " + ("SR3" if opts.optimizer == "sr3" else "STLSQ") if opts.backend == "sindy" else "STLSQ"
        for lam, sup, coef in path:
            key = sup.tobytes()
            if key in seen:
                continue
            seen.add(key)
            systems.append(_System(sup, coef, f"{name} threshold {lam:.4g}"
                                   + (" (weak form)" if opts.weak_form else ""), ("threshold", lam)))
        refine = opts.refine and opts.threshold is None and not opts.weak_form
        per_state: list[dict[int, tuple[float, tuple[int, ...]]]] = []
        if refine:
            ctx.report(0.25, "refining supports")
            for j in range(m):
                seeds = {tuple(int(i) for i in np.flatnonzero(s[:, j])) for _, s, _ in path}
                per_state.append(builtin.best_subsets(theta_n, y_n[:, j], seeds, ctx.check))
            for tau, sup in builtin.tolerance_supports(per_state, len(terms)):
                key = sup.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                systems.append(_System(sup, builtin.refit(theta, xdot, sup), f"refinement tolerance {tau:g}",
                                       ("tolerance", tau)))
        runs.append(BackendRun(backend=opts.backend, status="ok", seconds=round(time.monotonic() - t0, 3),
                               n_candidates=len(systems)))
        for sy in systems:
            sy.n_active = int(sy.support.sum())

        # ------------------------------------------------ ranking (validation)
        lo = np.min(x_tr, axis=0)
        hi = np.max(x_tr, axis=0)
        span = np.where(hi - lo > 0, hi - lo, np.abs(hi) + 1.0)
        bounds = (lo - BLOWUP_RANGES * span, hi + BLOWUP_RANGES * span)
        t_va, x_va = prep.t[va], prep.x[va]
        for k, sy in enumerate(systems):
            ctx.report(0.3 + 0.35 * k / max(1, len(systems)), f"simulating candidate {k + 1}/{len(systems)}")
            sim = self._simulate(sy, terms, states, x_va[0], t_va, bounds, sd_tr, ctx)
            sy.pointwise = self._nrmse(sim, x_va, sd_tr)
            sy.error = sy.pointwise
        chaotic_info = self._chaos(opts, systems, terms, states, prep, tr, va, bounds, sd_tr, ctx)
        errors = [sy.error for sy in systems]
        finite = [i for i, e in enumerate(errors) if np.isfinite(e)]
        if not finite:
            warnings.append(DiscoveryWarning(code="no-candidates", severity="serious",
                                             message="no candidate system could be simulated over the "
                                                     "validation block"))
            return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, ranking_rule=RANKING_RULE,
                                   backends=runs, warnings=warnings, split_summary=split_summary,
                                   details={"derivative": deriv_details, "backend": self._backend_info(opts),
                                            "chaotic": chaotic_info})
        front_idx = pareto_front([(sy.error, float(sy.n_active)) for sy in systems])
        rec_f = recommend([systems[i].error for i in front_idx], [systems[i].n_active for i in front_idx])
        assert rec_f is not None
        rec_index = front_idx[rec_f]
        rec = systems[rec_index]

        # ------------------------------------------------------- test (once)
        ctx.report(0.75, "scoring the recommendation on the test block")
        t_te, x_te = prep.t[te], prep.x[te]
        sim_te = self._simulate(rec, terms, states, x_te[0], t_te, bounds, sd_tr, ctx)
        horizon = SHORT_HORIZON if chaotic_info["used"] else None
        test_err = self._nrmse(sim_te, x_te, sd_tr, horizon)
        per_state_test = _per_state(sim_te, x_te, sd_tr, horizon, states)

        # ---------------------------------------------- inclusion probabilities
        inclusion: dict[str, dict[str, float]] = {}
        ens_info: dict[str, Any] = {"enabled": opts.ensemble}
        if opts.ensemble:
            ctx.report(0.8, "ensemble of bootstrap fits")
            boot = self._ensemble(opts, rec, sfit, theta, xdot, t_tr, x_tr, sd_dot, per_state, ctx)
            if boot is not None:
                share = boot.mean(axis=0)
                inclusion = {s: {terms[i].label: float(share[i, j]) for i in range(len(terms))}
                             for j, s in enumerate(states)}
                ens_info.update(n_models=int(boot.shape[0]), rule=f"{rec.rule[0]} {rec.rule[1]:g}",
                                method="PySINDy EnsembleOptimizer (bagging)" if
                                (opts.backend == "sindy" and rec.rule[0] == "threshold")
                                else "bootstrap resamples of the training rows, same selection rule")
            else:
                ens_info["note"] = "not available for the weak form"

        # ------------------------------------------------------- the output
        ctx.report(0.9, "reporting")
        front_set = set(front_idx)
        out: list[CandidateEquation] = []
        sys_rows: list[dict[str, Any]] = []
        rec_ids: list[str] = []
        sim_va_rec = self._simulate(rec, terms, states, x_va[0], t_va, bounds, sd_tr, ctx)
        per_state_val = _per_state(sim_va_rec, x_va, sd_tr, horizon, states)
        for k in sorted(front_set):
            sy = systems[k]
            sid = f"sys-{k + 1:03d}"
            ids: list[str] = []
            for j, s in enumerate(states):
                eid = f"{sid}-{s}"
                expr = self._equation(sy, terms, j)
                params = [ParameterEstimate(name=parameter_name(s, terms[int(i)], set()), value=float(sy.coef[i, j]))
                          for i in np.flatnonzero(sy.support[:, j])]
                pred = theta @ sy.coef[:, j]
                extra: dict[str, float | None] = {
                    "derivative_rmse_train": None if opts.weak_form else
                    float(np.sqrt(np.mean((pred - xdot[:, j]) ** 2))),
                    "system_validation_error": float(sy.error),
                }
                mt = Metrics(rmse_train=extra["derivative_rmse_train"], n_train=int(tr.size),
                             n_validation=int(va.size), n_test=int(te.size), extra=extra)
                if k == rec_index:
                    v_va, v_te = per_state_val[s], per_state_test[s]
                    mt.nrmse_validation = v_va
                    mt.rmse_validation = None if v_va is None else v_va * float(sd_tr[j])
                    mt.rmse_test = None if v_te is None else v_te * float(sd_tr[j])
                    mt.extra["nrmse_test"] = v_te
                out.append(CandidateEquation(
                    id=eid, expression=to_dict(expr), infix=to_infix(expr), latex=to_latex(expr), lhs=f"d{s}/dt",
                    complexity=complexity(expr), n_constants=len(free_constants(expr)), parameters=params,
                    metrics=mt, backend=opts.backend, on_pareto_front=True, recommended=k == rec_index))
                ids.append(eid)
            if k == rec_index:
                rec_ids = ids
            sys_rows.append({"id": sid, "origin": sy.origin, "n_active": sy.n_active,
                             "validation_error": float(sy.error), "pointwise_error": _num(sy.pointwise),
                             "equations": ids, "recommended": k == rec_index, **sy.details})
        pareto = [{"system": f"sys-{k + 1:03d}", "validation_error": float(systems[k].error),
                   "n_active": systems[k].n_active} for k in front_idx]
        all_rows = [{"id": f"sys-{k + 1:03d}", "origin": sy.origin, "n_active": sy.n_active,
                     "validation_error": _num(sy.error), "on_front": k in front_set}
                    for k, sy in enumerate(systems)]

        warnings += self._quality_warnings(opts, states, rec, noise_ratio, tr.size, prep)
        # a constant model (dx/dt = 0) as a yardstick: if it is within the tolerance, validation is blind
        const_err = self._nrmse(np.broadcast_to(x_va[0], x_va.shape), x_va, sd_tr,
                                SHORT_HORIZON if chaotic_info["used"] else None)
        best_err = min(systems[i].error for i in finite)
        if not chaotic_info["used"] and const_err <= (1.0 + REL_TOL) * best_err + ABS_TOL:
            warnings.append(DiscoveryWarning(code="uninformative-validation", severity="serious", message=(
                f"holding the state constant at its first validation value (error {const_err:.3g}) is within the "
                f"recommendation tolerance of the best candidate ({best_err:.3g}): either the validation block "
                "hardly changes (for example a system that has settled), so the ranking cannot tell candidates "
                "apart, or no candidate predicts it. Use data that still change after the first 60 % of the "
                "samples, or more of the system's states.")))
        model = self._candidate_model(rec, terms, states, opts, config, prep)
        ctx.report(1.0, "done")
        details: dict[str, Any] = {
            "states": states, "time_column": prep.time_column,
            "candidate_model": model.model_dump(),
            "recommended_system": f"sys-{rec_index + 1:03d}", "recommended_equations": rec_ids,
            "recommended_terms": {s: {terms[int(i)].label: float(rec.coef[i, j])
                                      for i in np.flatnonzero(rec.support[:, j])} for j, s in enumerate(states)},
            "inclusion_probabilities": inclusion, "ensemble": ens_info,
            "pareto": pareto, "systems": sys_rows, "all_systems": all_rows,
            "derivative": deriv_details, "noise_ratio": noise_ratio,
            "backend": self._backend_info(opts),
            "library": {"kind": opts.library, "degree": opts.degree, "fourier_frequencies": opts.n_freq,
                        "custom_terms": opts.custom_terms, "terms": [tm.label for tm in terms]},
            "thresholds": thresholds, "refinement": refine,
            "chaotic": chaotic_info,
            "test": {"error": _num(test_err), "per_state_nrmse": per_state_test,
                     "policy": "test block scored once, recommendation only, after ranking"},
            "validation": {"per_state_nrmse": per_state_val},
            "ranking_metric": "forward-simulation normalised RMSE on the validation block"
                              + (" (short horizon + invariant statistics)" if chaotic_info["used"] else ""),
        }
        if prep.embedded_from is not None:
            details["embedding"] = {"variable": prep.embedded_from, "dimension": opts.embedding[0]
                                    if opts.embedding else None, "lag": opts.embedding[1] if opts.embedding else None}
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, candidates=out,
                               recommended_id=rec_ids[0] if rec_ids else None, ranking_rule=RANKING_RULE,
                               backends=runs, warnings=warnings, split_summary=split_summary, details=details)

    # ------------------------------------------------------------ stages

    @staticmethod
    def _prepare(data: LoadedData, config: DiscoveryConfiguration, opts: _Options,
                 warnings: list[DiscoveryWarning]) -> _Data:
        tcol, states, reasons = _columns(data, config)
        if reasons or tcol is None or data.frame is None:
            raise ValueError("; ".join(reasons) or "no time column")
        frame = data.frame[[tcol, *states]].apply(pd.to_numeric, errors="coerce").astype(float)
        frame = frame.sort_values(tcol, kind="stable")
        ok = np.all(np.isfinite(frame.to_numpy()), axis=1)
        n_drop = int((~ok).sum())
        frame = frame[ok]
        if n_drop:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info",
                                             message=f"{n_drop} row(s) with missing or non-finite values were "
                                                     "dropped; derivatives are estimated across the gaps"))
        t = frame[tcol].to_numpy(dtype=float)
        if np.any(np.diff(t) <= 0):
            raise ValueError("the time column has repeated values; D12 needs one row per time")
        x = frame[states].to_numpy(dtype=float)
        if opts.embedding is not None:
            if len(states) != 1:
                raise ValueError("a delay embedding needs exactly one state")
            if not is_uniform(t):
                raise ValueError("a delay embedding needs uniformly spaced samples")
            d, lag = opts.embedding
            t, x = delay_embed(t, x[:, 0], d, lag)
            names = delay_names(states[0], d, lag)
            return _Data(tcol, names, t, x, n_drop, embedded_from=states[0])
        if t.size < MIN_ROWS:
            raise ValueError(f"needs at least {MIN_ROWS} complete rows, found {t.size}")
        return _Data(tcol, states, t, x, n_drop)

    @staticmethod
    def _equation(sy: _System, terms: Sequence[Term], j: int) -> Expr:
        parts = [term_expression(float(sy.coef[i, j]), terms[int(i)]) for i in np.flatnonzero(sy.support[:, j])]
        return sum_of(parts)

    def _simulate(self, sy: _System, terms: Sequence[Term], states: Sequence[str], y0: FloatArray,
                  t_eval: FloatArray, bounds: tuple[FloatArray, FloatArray], scale: FloatArray,
                  ctx: RunContext) -> FloatArray | None:
        """States simulated at ``t_eval`` from ``y0`` (``None`` when the simulation fails)."""
        rhs = {s: self._equation(sy, terms, j) for j, s in enumerate(states)}
        try:
            f = ode_rhs(rhs, list(states), {})
        except ExpressionError:
            return None
        lo, hi = bounds
        calls = [0]

        def guarded(t: float, y: FloatArray) -> FloatArray:
            calls[0] += 1
            if calls[0] % 2000 == 0:
                ctx.check()
            if calls[0] > MAX_RHS_CALLS:
                raise FloatingPointError("too many right-hand-side evaluations")
            if np.any(y < lo) or np.any(y > hi):
                raise FloatingPointError("the simulation left the range of the data")
            return f(t, y)

        if t_eval.size < 2:
            return None
        traj = integrate(guarded, np.asarray(y0, dtype=float), t_eval, list(states), method="LSODA",
                         rtol=1e-6, atol=1e-9 * float(np.max(scale)))
        if not traj.success:
            return None
        return traj.matrix()

    @staticmethod
    def _nrmse(sim: FloatArray | None, obs: FloatArray, sd: FloatArray, horizon: int | None = None) -> float:
        if sim is None:
            return float("inf")
        h = obs.shape[0] if horizon is None else min(horizon, obs.shape[0])
        err = np.sqrt(np.mean((sim[:h] - obs[:h]) ** 2, axis=0)) / sd
        v = float(np.mean(err))
        return v if np.isfinite(v) else float("inf")

    def _chaos(self, opts: _Options, systems: list[_System], terms: Sequence[Term], states: Sequence[str],
               prep: _Data, tr: NDArray[np.int64], va: NDArray[np.int64],
               bounds: tuple[FloatArray, FloatArray], sd: FloatArray, ctx: RunContext) -> dict[str, Any]:
        """Decide whether to rank as a chaotic system; if so, replace each candidate's error."""
        info: dict[str, Any] = {"option": opts.chaotic, "used": False}
        t_va = prep.t[va]
        duration = float(t_va[-1] - t_va[0])
        if opts.chaotic == "false":
            return info
        if opts.chaotic == "auto":
            finite = [sy for sy in systems if np.isfinite(sy.error)]
            if not finite:
                return info
            best = min(finite, key=lambda s: (s.error, s.n_active))
            lyap = self._lyapunov(best, terms, states, prep.x[va[0]], duration, bounds, sd, ctx)
            info.update(detection="maximal Lyapunov exponent of the best candidate under the pointwise error",
                        lyapunov=_num(lyap), validation_duration=duration, limit=LYAPUNOV_LIMIT)
            if lyap is None or lyap * duration <= LYAPUNOV_LIMIT:
                return info
        info["used"] = True
        # invariant statistics of the data over training + validation
        idx = np.concatenate([tr, va])
        t_all = prep.t[idx]
        if t_all.size > INVARIANT_MAX_SAMPLES:
            t_all = t_all[:INVARIANT_MAX_SAMPLES]
        data_x = prep.x[idx][: t_all.size]
        mean_d, sd_d = data_x.mean(axis=0), data_x.std(axis=0)
        info.update(short_horizon=SHORT_HORIZON, invariant_samples=int(t_all.size))
        x_va = prep.x[va]
        for k, sy in enumerate(systems):
            ctx.report(0.6 + 0.1 * k / max(1, len(systems)), f"invariant statistics {k + 1}/{len(systems)}")
            if not np.isfinite(sy.pointwise):
                sy.error = float("inf")
                continue
            sim_short = self._simulate(sy, terms, states, x_va[0], prep.t[va][: SHORT_HORIZON], bounds, sd, ctx)
            short = self._nrmse(sim_short, x_va, sd, SHORT_HORIZON)
            sim_long = self._simulate(sy, terms, states, data_x[0], t_all, bounds, sd, ctx)
            if sim_long is None:
                sy.error = float("inf")
                continue
            inv = float(np.mean((np.abs(sim_long.mean(axis=0) - mean_d) + np.abs(sim_long.std(axis=0) - sd_d)) / sd))
            sy.error = short + inv
            sy.details = {"short_horizon_error": _num(short), "invariant_error": _num(inv)}
        return info

    def _lyapunov(self, sy: _System, terms: Sequence[Term], states: Sequence[str], y0: FloatArray,
                  duration: float, bounds: tuple[FloatArray, FloatArray], sd: FloatArray,
                  ctx: RunContext) -> float | None:
        """Largest Lyapunov exponent of a candidate by two-trajectory renormalisation (Benettin)."""
        n_seg = 10
        dt = duration / n_seg
        if dt <= 0:
            return None
        d0 = 1e-7 * float(np.max(sd))
        rng = np.random.default_rng(0)
        direction = rng.normal(size=y0.size)
        a = np.asarray(y0, dtype=float)
        b = a + d0 * direction / np.linalg.norm(direction)
        total = 0.0
        for _ in range(n_seg):
            ta = self._simulate(sy, terms, states, a, np.array([0.0, dt]), bounds, sd, ctx)
            tb = self._simulate(sy, terms, states, b, np.array([0.0, dt]), bounds, sd, ctx)
            if ta is None or tb is None:
                return None
            a, b = ta[-1], tb[-1]
            d = float(np.linalg.norm(b - a))
            if not np.isfinite(d) or d == 0:
                return None
            total += float(np.log(d / d0))
            b = a + (b - a) * (d0 / d)
        return total / duration

    def _ensemble(self, opts: _Options, rec: _System, sfit: sindy_backend.SindyFit | None, theta: FloatArray,
                  xdot: FloatArray, t_tr: FloatArray, x_tr: FloatArray, sd_dot: FloatArray,
                  per_state: list[dict[int, tuple[float, tuple[int, ...]]]], ctx: RunContext) -> BoolArray | None:
        kind, value = rec.rule
        if opts.weak_form:
            return None
        if kind == "threshold" and opts.backend == "sindy" and sfit is not None:
            return sfit.ensemble(t_tr, x_tr, xdot, sd_dot, value, opts.ensemble_models, opts.seed)

        def rule(th: FloatArray, xd: FloatArray) -> BoolArray:
            th_n, y_n, _, _ = builtin.scale(th, xd)
            if kind == "threshold":
                return builtin.stlsq_path(th_n, y_n, [value])[0][1]
            per = [builtin.best_subsets(th_n, y_n[:, j], [tuple(int(i) for i in np.flatnonzero(rec.support[:, j]))])
                   for j in range(xd.shape[1])]
            return builtin.tolerance_supports(per, th.shape[1], [value])[0][1]

        return builtin.bootstrap_supports(theta, xdot, rule, opts.ensemble_models, opts.seed, ctx.check)

    @staticmethod
    def _identifiability(theta: FloatArray, terms: Sequence[Term], n: int) -> list[DiscoveryWarning]:
        out: list[DiscoveryWarning] = []
        rms = np.sqrt(np.mean(theta * theta, axis=0))
        zero = [terms[int(i)].label for i in np.flatnonzero(rms == 0)]
        th = theta / np.where(rms > 0, rms, 1.0)
        sv = np.linalg.svd(th, compute_uv=False)
        cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        pairs: list[str] = []
        nonconst = [i for i in range(theta.shape[1]) if terms[i].origin != "bias" and np.std(theta[:, i]) > 0]
        if len(nonconst) > 1:
            c = np.atleast_2d(np.asarray(np.corrcoef(theta[:, nonconst].T), dtype=float))
            for a in range(len(nonconst)):
                for b in range(a + 1, len(nonconst)):
                    if abs(c[a, b]) > CORR_LIMIT:
                        pairs.append(f"{terms[nonconst[a]].label} ~ {terms[nonconst[b]].label} (r = {c[a, b]:.4f})")
        if cond > COND_LIMIT or pairs or zero:
            msg = (f"the library is nearly collinear on the training block: condition number "
                   f"{cond:.3g} of the unit-RMS library (warning above {COND_LIMIT:g})")
            if pairs:
                shown = "; ".join(pairs[:8]) + (f"; and {len(pairs) - 8} more" if len(pairs) > 8 else "")
                msg += f"; highly correlated term pairs (|r| > {CORR_LIMIT}): {shown}"
            if zero:
                msg += f"; terms identically zero: {zero}"
            msg += (". Different combinations of these terms fit the derivatives almost equally well, so the "
                    "selected terms and their coefficients are not uniquely determined by these data (a "
                    "conserved quantity, such as a constant sum of states, has this effect).")
            out.append(DiscoveryWarning(code="non-identifiable", message=msg))
        del n
        return out

    @staticmethod
    def _quality_warnings(opts: _Options, states: Sequence[str], rec: _System, noise_ratio: dict[str, float],
                          n_train: int, prep: _Data) -> list[DiscoveryWarning]:
        w: list[DiscoveryWarning] = []
        if len(states) == 1 and opts.embedding is None:
            w.append(DiscoveryWarning(code="partial-observation", message=(
                "only one state is observed and no delay embedding is used: if the system has unobserved "
                "states, no equation dx/dt = f(x) in this variable alone describes it. Consider option "
                "embedding, or observing more variables.")))
        elif np.isfinite(rec.pointwise) and rec.pointwise > POOR_FIT:
            w.append(DiscoveryWarning(code="partial-observation", message=(
                f"the recommended system's forward simulation is poor (validation error {rec.pointwise:.3g}, "
                f"warning above {POOR_FIT}): states may be unobserved, or the library may lack the right terms")))
        if rec.n_active and n_train / rec.n_active < SAMPLES_PER_TERM:
            w.append(DiscoveryWarning(code="few-samples-per-term", message=(
                f"{n_train} training samples for {rec.n_active} active terms ({n_train / rec.n_active:.1f} per "
                f"term; warning below {SAMPLES_PER_TERM}): coefficients are poorly determined")))
        noisy = {s: r for s, r in noise_ratio.items() if r > HIGH_NOISE}
        if noisy:
            w.append(DiscoveryWarning(code="high-noise", message=(
                "estimated noise standard deviation relative to the state's standard deviation is above "
                f"{HIGH_NOISE:.0%} for " + ", ".join(f"{s} ({r:.1%})" for s, r in noisy.items())
                + ": derivative estimates, and hence the selected terms, are unreliable")))
        if opts.weak_form:
            w.append(DiscoveryWarning(code="experimental", severity="info",
                                      message="weak-form SINDy is experimental in USDE"))
        if prep.embedded_from is not None:
            w.append(DiscoveryWarning(code="embedding", severity="info", message=(
                f"the states are delay coordinates of {prep.embedded_from!r}; the equations describe these "
                "coordinates, not the unobserved states of the original system")))
        return w

    @staticmethod
    def _backend_info(opts: _Options) -> dict[str, Any]:
        if opts.backend == "sindy":
            return {"name": "sindy", "package": "pysindy", "version": sindy_backend.version(),
                    "licence": sindy_backend.LICENCE, "optimizer": opts.optimizer,
                    "weak_form": opts.weak_form}
        return {"name": "builtin-stlsq", "package": "usde", "version": "builtin", "licence": "project licence",
                "optimizer": "stlsq", "ridge_per_row": builtin.RIDGE}

    @staticmethod
    def _candidate_model(rec: _System, terms: Sequence[Term], states: Sequence[str], opts: _Options,
                         config: DiscoveryConfiguration, prep: _Data) -> CandidateModel:
        used: set[str] = set(states)
        params: list[CandidateParameter] = []
        eqs: dict[str, dict[str, Any]] = {}
        for j, s in enumerate(states):
            parts: list[Expr] = []
            for i in (int(v) for v in np.flatnonzero(rec.support[:, j])):
                pname = parameter_name(s, terms[i], used)
                params.append(CandidateParameter(name=pname, value=float(rec.coef[i, j]),
                                                 note=f"coefficient of {terms[i].label} in d{s}/dt"))
                parts.append(Var(pname) if terms[i].origin == "bias" else Binary("mul", Var(pname), terms[i].expr))
            eqs[s] = to_dict(sum_of(parts) if parts else Const(0.0, True))
        return CandidateModel(
            id="cand-d12-recommended", name="D12 recommended system: " + ", ".join(f"d{s}/dt" for s in states),
            kind="ode", states=list(states), equations=eqs, parameters=params,
            provenance={"engine": ENGINE_ID, "backend": opts.backend, "derivative": opts.derivative,
                        "library": opts.library, "degree": opts.degree, "origin": rec.origin,
                        "dataset": config.dataset.model_dump(), "time_column": prep.time_column,
                        "embedded_from": prep.embedded_from})


def _num(v: float | None) -> float | None:
    return None if v is None or not np.isfinite(v) else float(v)


def _per_state(sim: FloatArray | None, obs: FloatArray, sd: FloatArray, horizon: int | None,
               states: Sequence[str]) -> dict[str, float | None]:
    if sim is None:
        return {s: None for s in states}
    h = obs.shape[0] if horizon is None else min(horizon, obs.shape[0])
    err = np.sqrt(np.mean((sim[:h] - obs[:h]) ** 2, axis=0)) / sd
    return {s: _num(float(e)) for s, e in zip(states, err, strict=True)}


__all__ = ["OPTIONS", "RANKING_RULE", "SystemIdentificationEngine", "recommend"]

