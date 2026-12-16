"""D11 symbolic regression: closed-form candidate equations ``y = f(x)`` from a table.

The engine runs several backends on the TRAINING rows only, refits and simplifies
every candidate they propose, ranks the candidates on VALIDATION rows, and scores the
Pareto-front members once on TEST rows after the ranking is fixed. Every result is a
*candidate*: an equation that fits these data, not a law of nature. See
``docs/SYMBOLIC_REGRESSION.md`` and ``docs/SCIENTIFIC_VALIDATION.md``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ...expressions import (
    Dims,
    Expr,
    ExpressionError,
    Unary,
    canonical,
    check_units,
    complexity,
    free_constants,
    parse_unit,
    snap_exponents,
    sum_of,
    terms,
    to_dict,
    to_infix,
    to_latex,
    walk,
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
    ResidualDiagnostics,
    ResourceEstimate,
)
from ...validation import pareto_front, residual_diagnostics, split_indices
from ..base import Cancelled, RunContext, opt_int, opt_list
from . import gplearn_backend, pysr_backend
from .common import Candidate, fit_constants, predict, rmse
from .sparse import fit_sparse
from .templates import fit_templates

FloatArray = NDArray[np.float64]
Env = dict[str, FloatArray]

ENGINE_ID = "D11"
ALL_BACKENDS: tuple[str, ...] = ("templates", "sparse", "gplearn", "pysr")
DEFAULT_BACKENDS: list[str] = ["templates", "sparse", "gplearn"]
MIN_ROWS = 20

RANKING_RULE = (
    "Candidates are ranked on the validation rows only. The Pareto front is the set of candidates "
    "not beaten on both validation RMSE and complexity (number of expression nodes; at equal node "
    "count, fewer free constants is simpler). The recommendation is the simplest front member "
    "whose validation RMSE is within 5 % of the best validation RMSE on the front (or within "
    "1e-9 x sd(y) of it, sd of the training target); ties go to fewer free constants, then to lower "
    "validation RMSE. Test rows are scored once, only for "
    "front members, after this ranking, and never change it."
)

OPTIONS: dict[str, str] = {
    "backends": "list of backends to run (templates, sparse, gplearn, pysr); "
                "default templates, sparse, gplearn. Overridden by the configuration's backends field.",
    "max_complexity": "largest expression (number of nodes) kept as a candidate; default 40",
    "n_bootstrap": "bootstrap resamples of the training rows for constant intervals and "
                   "selection rates; default 50, 0 turns the bootstrap off",
    "gplearn_population": "gplearn population size; default 500",
    "gplearn_generations": "gplearn generations; default 20",
    "pysr_iterations": "PySR iterations (only with USDE_ENABLE_PYSR=1); default 40",
    "max_candidates": "how many candidates off the Pareto front are reported, best validation "
                      "RMSE first; default 30",
    "seed": "random seed for the split, gplearn and the bootstrap; default the configuration's seed",
    "units": "mapping of column name to unit text (e.g. {'v': 'm/s'}) for the units check",
}

LIMITATIONS = [
    "Finds candidate equations that fit these data; it cannot establish that an equation is a law "
    "or causal.",
    "Templates cover a fixed list of families; laws outside them (for example a*x**b*exp(-c*x)) "
    "are found only if gplearn or PySR finds them.",
    "gplearn's protected division and logarithm are converted to plain division and log(abs(x)), "
    "so converted programs can differ from gplearn's own near a zero denominator.",
    "One target at a time; inputs must be numeric. Rows with missing values are dropped.",
    "PySR is off unless USDE_ENABLE_PYSR=1 (it needs Julia; see Enabling PySR in docs/SYMBOLIC_REGRESSION.md).",
]


@dataclass
class _Prepared:
    target: str
    inputs: list[str]
    env: Env
    y: FloatArray
    n_dropped: int
    ordered: bool
    positive: set[str] = field(default_factory=set)
    nonzero: set[str] = field(default_factory=set)


@dataclass
class _Scored:
    expr: Expr
    backend: str
    note: str
    canon: str
    complexity: int
    n_const: int
    rmse_train: float
    rmse_val: float


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def _columns(data: LoadedData, config: DiscoveryConfiguration) -> tuple[str | None, list[str], list[str]]:
    """Target, inputs and reasons the selection is unusable."""
    reasons: list[str] = []
    frame = data.frame
    target = config.objective.target
    if frame is None:
        return target, [], ["the data have no table"]
    if not target:
        reasons.append("no target column was chosen")
    elif target not in frame.columns:
        reasons.append(f"target column {target!r} is not in the data")
    elif not _is_numeric(frame[target]):
        reasons.append(f"target column {target!r} is not numeric")
    if config.objective.inputs:
        inputs = list(config.objective.inputs)
        for n in inputs:
            if n not in frame.columns:
                reasons.append(f"input column {n!r} is not in the data")
            elif not _is_numeric(frame[n]):
                reasons.append(f"input column {n!r} is not numeric")
        if target in inputs:
            reasons.append("the target is also listed as an input")
    else:
        ids = {v.name for v in data.schema.variables if v.role == "id"}
        inputs = [str(c) for c in frame.columns if c != target and c not in ids and _is_numeric(frame[c])]
    if not inputs:
        reasons.append("no numeric input column")
    return target, inputs, reasons


def _prepare(data: LoadedData, config: DiscoveryConfiguration) -> _Prepared:
    target, inputs, reasons = _columns(data, config)
    if reasons or target is None or data.frame is None:
        raise ValueError("; ".join(reasons) or "no target")
    frame = data.frame
    tcol = data.schema.time_column or config.objective.time_column
    if data.kind == "time-series" and tcol and tcol in frame.columns:
        frame = frame.sort_values(tcol, kind="stable")
    sub = frame[[target, *inputs]].apply(pd.to_numeric, errors="coerce").astype(float)
    ok = np.all(np.isfinite(sub.to_numpy()), axis=1)
    sub = sub[ok]
    env = {n: sub[n].to_numpy(dtype=float).copy() for n in inputs}
    prep = _Prepared(target=target, inputs=inputs, env=env, y=sub[target].to_numpy(dtype=float).copy(),
                     n_dropped=int((~ok).sum()),
                     ordered=config.split == "blocked" or data.kind == "time-series")
    prep.positive = {n for n in inputs if np.all(env[n] > 0)}
    prep.nonzero = {n for n in inputs if np.all(env[n] != 0)}
    return prep


def _take(env: Env, idx: NDArray[np.int64]) -> Env:
    return {k: v[idx] for k, v in env.items()}


def recommend(rmses: Sequence[float], complexities: Sequence[int], n_consts: Sequence[int],
              sd_y: float) -> int | None:
    """Index of the recommended candidate under :data:`RANKING_RULE` (``None`` if none is finite)."""
    finite = [i for i, r in enumerate(rmses) if np.isfinite(r)]
    if not finite:
        return None
    best = min(rmses[i] for i in finite)
    ok = [i for i in finite if rmses[i] <= 1.05 * best or rmses[i] - best <= 1e-9 * sd_y]
    return min(ok, key=lambda i: (complexities[i], n_consts[i], rmses[i], i))


def _degenerate_periodic(expr: Expr, env: Env, n: int) -> bool:
    """True if a ``sin`` or ``cos`` in ``expr`` sees less than half a period on the training rows.

    Such a term is not identifiable as periodic: with a large amplitude and an offset it
    imitates a low-order polynomial (a sine near its extremum is a parabola), and it
    would be recommended for the wrong reason. These candidates are dropped.
    """
    for node in walk(expr):
        if isinstance(node, Unary) and node.op in ("sin", "cos"):
            arg = predict(node.arg, env, n)
            if not np.all(np.isfinite(arg)) or float(np.ptp(arg)) < np.pi:
                return True
    return False


def _r2(pred: FloatArray, y: FloatArray) -> float | None:
    if y.size < 2 or not np.all(np.isfinite(pred)):
        return None
    sst = float(np.sum((y - y.mean()) ** 2))
    return None if sst == 0 else 1.0 - float(np.sum((y - pred) ** 2)) / sst


class SymbolicRegressionEngine:
    """D11: symbolic regression with templates, sparse regression, gplearn and (optionally) PySR."""

    def metadata(self) -> DiscoveryEngineSpec:
        backends = ["templates", "sparse"]
        ok, _ = gplearn_backend.available()
        backends.append("gplearn" if ok else "gplearn (unavailable: not installed)")
        ok, _ = pysr_backend.available()
        backends.append("pysr" if ok else "pysr (off: set USDE_ENABLE_PYSR=1; needs Julia)")
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Symbolic regression", package="equations", status="implemented",
            summary="Closed-form candidate equations y = f(x) from tabular data, ranked on held-out "
                    "rows with a Pareto front of accuracy against complexity.",
            data_kinds=["table", "time-series"], backends=backends, options=dict(OPTIONS),
            limitations=list(LIMITATIONS),
            status_reason="templates, sparse and gplearn backends tested; PySR backend tested by the pysr integration test (needs Julia).")

    # ----------------------------------------------------------- compatibility

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        warnings: list[str] = []
        if data.kind not in ("table", "time-series"):
            reasons.append(f"needs a table or time series, got {data.kind}")
        if config.objective.task != "symbolic-regression":
            reasons.append(f"D11 does symbolic regression, not {config.objective.task}")
        if data.frame is None:
            reasons.append("the data have no table")
        else:
            target, inputs, col_reasons = _columns(data, config)
            reasons += col_reasons
            if not col_reasons and target is not None:
                sub = data.frame[[target, *inputs]].apply(pd.to_numeric, errors="coerce")
                n = int(np.all(np.isfinite(sub.to_numpy(dtype=float)), axis=1).sum())
                if n < MIN_ROWS:
                    reasons.append(f"needs at least {MIN_ROWS} complete rows, found {n}")
                elif n < 100:
                    warnings.append(f"only {n} complete rows: validation and test sets are small")
            if config.split == "extrapolate":
                if not config.split_variable:
                    reasons.append("an extrapolation split needs split_variable (one input)")
                elif config.split_variable not in inputs:
                    reasons.append(f"split_variable {config.split_variable!r} is not an input")
        try:
            backends = self._backends(config)
            for b in backends:
                ok, why = self._available(b)
                if not ok:
                    warnings.append(f"backend {b} will be skipped: {why}")
        except ValueError as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n = 0 if data.frame is None else len(data.frame)
        _, inputs, _ = _columns(data, config)
        k = max(1, len(inputs))
        o = config.options
        try:
            backends = self._backends(config)
            n_boot = opt_int(o, "n_bootstrap", 50, 0, 1000)
            pop = opt_int(o, "gplearn_population", 500, 10, 100_000)
            gens = opt_int(o, "gplearn_generations", 20, 1, 1000)
        except ValueError:
            backends, n_boot, pop, gens = DEFAULT_BACKENDS, 50, 500, 20
        rows = 0.6 * n
        secs = 1.0
        notes = []
        if "templates" in backends:
            secs += k * (1.0 + rows * 2e-3)
        if "sparse" in backends:
            secs += 0.5 + rows * k * k * 1e-4
        if "gplearn" in backends:
            secs += pop * gens * rows * 1.5e-6 + 1.0
            notes.append("gplearn dominates the run time; lower gplearn_population/generations to speed up")
        if "pysr" in backends:
            secs += 120.0
            notes.append("PySR needs Julia start-up time (minutes on a first run)")
        secs += n_boot * 0.05
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(50 + n * k * 8 * 20 / 1e6, 1),
                                notes=["rough estimate from rows x backends", *notes])

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _backends(config: DiscoveryConfiguration) -> list[str]:
        if config.backends:
            bad = [b for b in config.backends if b not in ALL_BACKENDS]
            if bad:
                raise ValueError(f"unknown backend(s) {bad}; allowed: {list(ALL_BACKENDS)}")
            return list(config.backends)
        return opt_list(config.options, "backends", DEFAULT_BACKENDS, set(ALL_BACKENDS))

    @staticmethod
    def _available(backend: str) -> tuple[bool, str]:
        if backend == "gplearn":
            return gplearn_backend.available()
        if backend == "pysr":
            return pysr_backend.available()
        return True, ""

    # ------------------------------------------------------------------- run

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        o = config.options
        backends = self._backends(config)
        max_cx = opt_int(o, "max_complexity", 40, 3, 500)
        n_boot = opt_int(o, "n_bootstrap", 50, 0, 1000)
        pop = opt_int(o, "gplearn_population", 500, 10, 100_000)
        gens = opt_int(o, "gplearn_generations", 20, 1, 1000)
        pysr_iter = opt_int(o, "pysr_iterations", 40, 1, 10_000)
        max_cands = opt_int(o, "max_candidates", 30, 0, 10_000)
        seed = opt_int(o, "seed", config.seed, 0, 2**32 - 1)
        units_opt = o.get("units")
        if units_opt is not None and (not isinstance(units_opt, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in units_opt.items())):
            raise ValueError("option 'units' must map column names to unit text")

        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D11 cannot run on these data: " + "; ".join(comp.reasons))
        ctx.report(0.0, "preparing data")
        prep = _prepare(data, config)
        warnings: list[DiscoveryWarning] = []
        if prep.n_dropped:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info",
                                             message=f"{prep.n_dropped} row(s) with missing or "
                                                     "non-finite values were dropped"))
        n = prep.y.size
        split_values = prep.env[config.split_variable] if config.split == "extrapolate" and \
            config.split_variable else None
        tr, va, te = split_indices(n, config.split, seed=seed, values=split_values)
        env_tr, env_va, env_te = _take(prep.env, tr), _take(prep.env, va), _take(prep.env, te)
        y_tr, y_va, y_te = prep.y[tr], prep.y[va], prep.y[te]
        sd_y = float(np.std(y_tr))
        split_summary: dict[str, Any] = {
            "kind": config.split, "seed": seed, "n_train": int(tr.size), "n_validation": int(va.size),
            "n_test": int(te.size), "ordered": prep.ordered, "rows_used": n, "rows_dropped": prep.n_dropped,
        }
        if split_values is not None:
            split_summary["variable"] = config.split_variable
            split_summary["test_threshold"] = float(np.min(split_values[te]))

        warnings += self._leakage(prep, env_tr, y_tr)

        # -------------------------------------------------- backends (train only)
        runs: list[BackendRun] = []
        proposals: list[Candidate] = []
        for bi, b in enumerate(backends):
            ctx.report(0.05 + 0.4 * bi / max(1, len(backends)), f"backend {b}")
            ok, why = self._available(b)
            if not ok:
                runs.append(BackendRun(backend=b, status="unavailable", message=why))
                continue
            t0 = time.monotonic()
            try:
                cands = self._run_backend(b, prep, env_tr, y_tr, seed, pop, gens, pysr_iter, ctx.check)
            except Cancelled:
                raise
            except Exception as e:  # a failing backend must not sink the others
                runs.append(BackendRun(backend=b, status="failed", seconds=round(time.monotonic() - t0, 3),
                                       message=f"{type(e).__name__}: {e}"))
                continue
            runs.append(BackendRun(backend=b, status="ok", seconds=round(time.monotonic() - t0, 3),
                                   n_candidates=len(cands)))
            proposals += cands

        # ------------------------------------- refit, prune, snap (train only)
        ctx.report(0.5, "refitting, pruning and snapping candidates")
        merged: dict[str, _Scored] = {}
        n_considered = 0
        for k, cand in enumerate(proposals):
            if k % 20 == 0:
                ctx.check()
            if complexity(cand.expr) > max_cx:
                continue
            for expr, note in self._variants(cand, env_tr, y_tr):
                n_considered += 1
                s = self._score(expr, cand.backend, note, env_tr, y_tr, env_va, y_va)
                if s is None or s.complexity > max_cx:
                    continue
                old = merged.get(s.canon)
                if old is None or s.rmse_val < old.rmse_val:
                    merged[s.canon] = s

        pool = sorted(merged.values(), key=lambda s: (s.complexity, s.rmse_val, s.canon))
        if not pool:
            warnings.append(DiscoveryWarning(code="no-candidates", severity="serious",
                                             message="no backend produced a candidate with finite "
                                                     "validation error"))
            return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, ranking_rule=RANKING_RULE,
                                   backends=runs, warnings=warnings, split_summary=split_summary)

        # --------------------------------------------- Pareto front and ranking
        ctx.report(0.6, "ranking on validation rows")
        # complexity key: node count, then free constants (an exponent snapped to a fixed value
        # is simpler than the same tree with that exponent fitted)
        front_idx = pareto_front([(s.rmse_val, s.complexity + 1e-3 * s.n_const) for s in pool])
        front = [pool[i] for i in front_idx]
        rec_f = recommend([s.rmse_val for s in front], [s.complexity for s in front],
                          [s.n_const for s in front], sd_y)
        assert rec_f is not None
        rec = front[rec_f]

        # ----------------------------------------------------------- bootstrap
        boot = self._bootstrap(front, env_tr, y_tr, n_boot, seed, sd_y, ctx)

        # ---------------------------------------------- report the candidates
        ctx.report(0.9, "diagnostics and test scores")
        others = sorted((s for i, s in enumerate(pool) if i not in set(front_idx)),
                        key=lambda s: (s.rmse_val, s.complexity, s.canon))[:max_cands]
        report = sorted([*front, *others], key=lambda s: (s.complexity, s.rmse_val, s.canon))
        front_ids = {id(s) for s in front}
        units_dims, units_warn = self._units(units_opt, prep)
        if units_warn:
            warnings.append(units_warn)
        out: list[CandidateEquation] = []
        rec_id: str | None = None
        rec_diag: ResidualDiagnostics | None = None
        for i, s in enumerate(report):
            cid = f"eq-{i + 1:03d}"
            on_front = id(s) in front_ids
            pred_va = predict(s.expr, env_va, va.size)
            m = Metrics(rmse_train=s.rmse_train, rmse_validation=s.rmse_val, r2_validation=_r2(pred_va, y_va),
                        nrmse_validation=(s.rmse_val / float(np.std(y_va))) if np.std(y_va) > 0 else None,
                        n_train=int(tr.size), n_validation=int(va.size), n_test=int(te.size))
            consts = free_constants(s.expr)
            params = [ParameterEstimate(name=f"c{j + 1}", value=v) for j, v in enumerate(consts)]
            diag = None
            sel = None
            if on_front:
                fi = front.index(s)
                # test rows: scored once, only for front members, after the ranking above
                pred_te = predict(s.expr, env_te, te.size)
                m.rmse_test = rmse(pred_te, y_te)
                m.r2_test = _r2(pred_te, y_te)
                diag = residual_diagnostics(y_va - pred_va, pred_va, ordered=prep.ordered)
                if boot is not None:
                    sel = boot["selection_rate"][fi]
                    lo, hi = boot["low"][fi], boot["high"][fi]
                    for j, p in enumerate(params):
                        p.low, p.high, p.method = lo[j], hi[j], "bootstrap"
            consistent, note = self._check_units(s.expr, units_dims, prep)
            eq = CandidateEquation(
                id=cid, expression=to_dict(s.expr), infix=to_infix(s.expr), latex=to_latex(s.expr),
                complexity=s.complexity, n_constants=s.n_const, parameters=params, metrics=m,
                backend=s.backend, on_pareto_front=on_front, recommended=s is rec, selection_rate=sel,
                residuals=diag, units_consistent=consistent, units_note=note)
            if s is rec:
                rec_id, rec_diag = cid, diag
            out.append(eq)

        id_of = {id(s): out[i].id for i, s in enumerate(report)}
        rec_eq = next(e for e in out if e.id == rec_id)
        by_id = {e.id: e for e in out}
        warnings += self._quality_warnings(rec, rec_eq, rec_diag, prep, sd_y, boot,
                                           [by_id[id_of[id(s)]] for s in front])
        extrapolation = self._extrapolation(rec, prep, env_tr, env_te, y_te, sd_y, config.split)
        ctx.report(1.0, "done")
        details: dict[str, Any] = {
            "target": prep.target, "inputs": prep.inputs,
            "n_proposed": len(proposals), "n_considered": n_considered, "n_distinct": len(pool),
            "n_reported": len(out), "front": [id_of[id(s)] for s in front],
            "test_policy": "test rows scored once, front members only, after ranking",
            "candidate_notes": {id_of[id(s)]: s.note for s in report},
        }
        if boot is not None:
            details["bootstrap"] = {"n_resamples": n_boot, "n_valid": boot["n_valid"],
                                    "selected_counts": {id_of[id(s)]: int(c) for s, c in
                                                        zip(front, boot["counts"], strict=True)}}
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, candidates=out, recommended_id=rec_id,
                               ranking_rule=RANKING_RULE, backends=runs, warnings=warnings,
                               split_summary=split_summary, extrapolation=extrapolation, details=details)

    # ------------------------------------------------------------ stages

    @staticmethod
    def _run_backend(b: str, prep: _Prepared, env: Env, y: FloatArray, seed: int, pop: int, gens: int,
                     pysr_iter: int, check: Callable[[], None]) -> list[Candidate]:
        if b == "templates":
            return fit_templates(env, y, prep.inputs, prep.positive, prep.nonzero, check=check)
        if b == "sparse":
            return fit_sparse(env, y, prep.inputs, prep.positive, prep.nonzero, check=check)
        if b == "gplearn":
            return gplearn_backend.fit_gplearn(env, y, prep.inputs, seed, pop, gens, check=check)
        if b == "pysr":
            return pysr_backend.fit_pysr(env, y, prep.inputs, seed, pysr_iter, check=check)
        raise ValueError(f"unknown backend {b!r}")

    @staticmethod
    def _variants(cand: Candidate, env: Env, y: FloatArray) -> list[tuple[Expr, str]]:
        """The refitted candidate, each one-term-removed variant and the exponent-snapped variant,
        all refitted on the training rows."""
        base = fit_constants(cand.expr, env, y)
        out: list[tuple[Expr, str]] = [(base, cand.note)]
        ts = terms(base)
        if len(ts) > 1:
            for i in range(len(ts)):
                pruned = sum_of(ts[:i] + ts[i + 1:])
                out.append((fit_constants(pruned, env, y), f"{cand.note}; term {i + 1} removed"))
        snapped = snap_exponents(base)
        if canonical(snapped) != canonical(base):
            out.append((fit_constants(snapped, env, y), f"{cand.note}; exponents snapped"))
        return out

    @staticmethod
    def _score(expr: Expr, backend: str, note: str, env_tr: Env, y_tr: FloatArray, env_va: Env,
               y_va: FloatArray) -> _Scored | None:
        try:
            p_tr = predict(expr, env_tr, y_tr.size)
            p_va = predict(expr, env_va, y_va.size)
        except (ExpressionError, ValueError):
            return None
        r_tr, r_va = rmse(p_tr, y_tr), rmse(p_va, y_va)
        if not (np.isfinite(r_tr) and np.isfinite(r_va)) or _degenerate_periodic(expr, env_tr, y_tr.size):
            return None
        return _Scored(expr=expr, backend=backend, note=note, canon=canonical(expr), complexity=complexity(expr),
                       n_const=len(free_constants(expr)), rmse_train=r_tr, rmse_val=r_va)

    @staticmethod
    def _bootstrap(front: list[_Scored], env: Env, y: FloatArray, n_boot: int, seed: int, sd_y: float,
                   ctx: RunContext) -> dict[str, Any] | None:
        """Resample the training rows: refit each front member's constants, score it out of bag,
        and count how often each would be recommended."""
        if n_boot <= 0:
            return None
        rng = np.random.default_rng([seed, 1])
        n = y.size
        counts = np.zeros(len(front), dtype=int)
        consts: list[list[list[float]]] = [[] for _ in front]
        n_valid = 0
        for b in range(n_boot):
            ctx.report(0.65 + 0.25 * b / n_boot, f"bootstrap {b + 1}/{n_boot}")
            idx = rng.integers(0, n, n)
            oob = np.setdiff1d(np.arange(n), idx)
            if oob.size == 0:
                continue
            e_in, e_out = _take(env, idx), _take(env, oob)
            errs: list[float] = []
            for k, s in enumerate(front):
                refit = fit_constants(s.expr, e_in, y[idx], max_nfev=50)
                c = free_constants(refit)
                if c:
                    consts[k].append(c)
                errs.append(rmse(predict(refit, e_out, oob.size), y[oob]))
            r = recommend(errs, [s.complexity for s in front], [s.n_const for s in front], sd_y)
            if r is not None:
                counts[r] += 1
                n_valid += 1
        low: list[list[float | None]] = []
        high: list[list[float | None]] = []
        for k, s in enumerate(front):
            arr = np.asarray(consts[k], dtype=float).reshape(-1, s.n_const) if s.n_const else np.zeros((0, 0))
            if arr.shape[0] >= 2:
                low.append([float(v) for v in np.percentile(arr, 2.5, axis=0)])
                high.append([float(v) for v in np.percentile(arr, 97.5, axis=0)])
            else:
                low.append([None] * s.n_const)
                high.append([None] * s.n_const)
        rates = [float(c) / n_valid if n_valid else None for c in counts]
        return {"counts": counts.tolist(), "n_valid": n_valid, "selection_rate": rates, "low": low, "high": high}

    @staticmethod
    def _leakage(prep: _Prepared, env: Env, y: FloatArray) -> list[DiscoveryWarning]:
        out = []
        for n in prep.inputs:
            x = env[n]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            if abs(r) > 0.999:
                out.append(DiscoveryWarning(
                    code="leakage", severity="serious",
                    message=f"input {n!r} is almost perfectly correlated with the target (r = {r:.5f}). "
                            "If it is a copy, rescaling or later measurement of the target, the equation "
                            "is trivial; remove it from the inputs."))
        return out

    @staticmethod
    def _units(units_opt: dict[str, str] | None, prep: _Prepared) -> tuple[dict[str, Dims] | None,
                                                                         DiscoveryWarning | None]:
        if not units_opt:
            return None, None
        dims: dict[str, Dims] = {}
        bad = []
        for k, v in units_opt.items():
            try:
                dims[k] = parse_unit(v)
            except ValueError as e:
                bad.append(f"{k}: {e}")
        if prep.target not in dims or not any(n in dims for n in prep.inputs):
            return None, DiscoveryWarning(code="units-incomplete", severity="info",
                                          message="units check skipped: units are needed for the target "
                                                  "and at least one input" + (f" ({'; '.join(bad)})" if bad else ""))
        warn = None
        if bad:
            warn = DiscoveryWarning(code="units-unreadable", severity="info",
                                    message="some units could not be read: " + "; ".join(bad))
        return dims, warn

    @staticmethod
    def _check_units(expr: Expr, dims: dict[str, Dims] | None, prep: _Prepared) -> tuple[bool | None, str]:
        if dims is None:
            return None, ""
        verdict, note = check_units(expr, {k: v for k, v in dims.items() if k != prep.target},
                                    dims.get(prep.target))
        return {"consistent": True, "inconsistent": False}.get(verdict), f"{verdict}: {note}"

    @staticmethod
    def _quality_warnings(rec: _Scored, rec_eq: CandidateEquation, diag: ResidualDiagnostics | None,
                          prep: _Prepared, sd_y: float, boot: dict[str, Any] | None,
                          front: list[CandidateEquation]) -> list[DiscoveryWarning]:
        w: list[DiscoveryWarning] = []
        # residuals at rounding level (an exact fit) have no meaningful pattern
        if rec.rmse_val <= 1e-9 * sd_y:
            diag = None
        if rec.rmse_val > 1.5 * rec.rmse_train and rec.rmse_val > 1e-6 * sd_y:
            w.append(DiscoveryWarning(code="overfitting", message=(
                f"the recommended equation's validation RMSE ({rec.rmse_val:.4g}) is more than 1.5 times its "
                f"training RMSE ({rec.rmse_train:.4g}); it may be fitted to noise")))
        if diag is not None and diag.lag1_autocorrelation is not None and abs(diag.lag1_autocorrelation) > 0.5:
            w.append(DiscoveryWarning(code="autocorrelated-residuals", message=(
                f"validation residuals of the recommendation have lag-1 autocorrelation "
                f"{diag.lag1_autocorrelation:.3f}: errors are not independent, so error estimates are "
                "optimistic and a dynamic term may be missing")))
        if diag is not None and diag.heteroscedasticity_p is not None and diag.heteroscedasticity_p < 0.01:
            hint = (" Consider modelling log(target)." if np.all(prep.y > 0) else
                    " Consider a variance-stabilising transform of the target.")
            w.append(DiscoveryWarning(code="heteroscedasticity", message=(
                f"the size of the validation residuals changes with the prediction (Spearman rho = "
                f"{diag.heteroscedasticity_rho:.3f}, p = {diag.heteroscedasticity_p:.2g}).{hint}")))
        if boot is not None and rec_eq.selection_rate is not None:
            rates = boot["selection_rate"]
            best = max(range(len(front)), key=lambda i: (rates[i] or 0.0, -i))
            if front[best].id != rec_eq.id and (rates[best] or 0.0) > rec_eq.selection_rate:
                other = front[best]
                w.append(DiscoveryWarning(code="unstable-recommendation", message=(
                    f"on bootstrap resamples another front member ({other.id}: {other.infix}) was recommended "
                    f"more often ({rates[best]:.0%}) than the recommendation ({rec_eq.selection_rate:.0%})")))
        return w

    @staticmethod
    def _extrapolation(rec: _Scored, prep: _Prepared, env_tr: Env, env_te: Env, y_te: FloatArray, sd_y: float,
                       split: str) -> dict[str, Any]:
        """Training range of each input, and the recommendation's test NRMSE inside vs beyond it."""
        n_te = y_te.size
        pred = predict(rec.expr, env_te, n_te) if n_te else np.zeros(0)

        def nrmse(mask: NDArray[np.bool_]) -> float | None:
            if not mask.any() or sd_y == 0:
                return None
            v = rmse(pred[mask], y_te[mask]) / sd_y
            return v if np.isfinite(v) else None

        per: dict[str, Any] = {}
        inside_all = np.ones(n_te, dtype=bool)
        for n in prep.inputs:
            lo, hi = float(np.min(env_tr[n])), float(np.max(env_tr[n]))
            inside = (env_te[n] >= lo) & (env_te[n] <= hi)
            inside_all &= inside
            per[n] = {"train_min": lo, "train_max": hi, "n_test_inside": int(inside.sum()),
                      "n_test_beyond": int((~inside).sum()), "nrmse_inside": nrmse(inside),
                      "nrmse_beyond": nrmse(~inside)}
        return {
            "split": split, "normalised_by": "sd of the training target", "inputs": per,
            "recommended": {"n_inside": int(inside_all.sum()), "n_beyond": int((~inside_all).sum()),
                            "nrmse_inside": nrmse(inside_all), "nrmse_beyond": nrmse(~inside_all)},
            "note": ("the test rows lie beyond the training range of the split variable"
                     if split == "extrapolate" else
                     "test rows are drawn like the training rows; 'beyond' counts only chance edge rows"),
        }


__all__ = ["RANKING_RULE", "SymbolicRegressionEngine", "recommend"]
