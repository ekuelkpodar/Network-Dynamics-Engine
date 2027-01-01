"""D27 model arena: models of different kinds, one split, one stated metric, no composite score.

The arena answers one question about one observed column (the *target*) of a time
series: which model, fitted to the first part of the series, predicts the rest best?

* **Split.** Blocked by time, the rule of D22: the first ``split`` fraction of the
  distinct observation times (rounded up) is the fitting block; every observation after
  the last fitting time ``t_split`` is held out. Every contestant is fitted on the
  fitting block only and predicts the target at the held-out times.
* **Metric.** Root-mean-square error of the target on the held-out block. Contestants
  are ranked by it, lowest first. Two contestants whose RMSEs differ by less than
  :data:`TIE` (relative to the lower) are reported as *not distinguishable by this
  metric*. The number of fitted parameters, the fitting-block RMSE and each engine's
  warnings are shown next to the metric and are **not** combined with it: there is no
  composite score.
* **Contestants** (option ``contestants``):

  - ``d11``: symbolic regression (D11, templates and sparse backends) of the target on
    time; the recommended equation is evaluated at the held-out times.
  - ``d12``: system identification (D12, default configuration) of the states in
    option ``d12_states`` (default: the target alone); the recommended system is
    simulated from the first observed state over the whole span.
  - ``reference:km-sir``, ``reference:km-seir``, ``unde:PM-003``, ``unde:PM-005``,
    ``candidate:<id>``: calibrated by D22 with the options in ``calibration``
    (observation model, network approach, ...) and the arena's split; the expected
    target at the held-out times is D22's forecast.

  A contestant that fails or cannot predict is listed with the reason and not ranked.
* A ranking on one held-out block of one dataset is not evidence that a model is
  correct; the report says so.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .discovery.base import Cancelled, RunContext, opt_float
from .ingestion.readers import LoadedData
from .schemas import (
    BackendRun,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryObjective,
    DiscoveryResult,
    DiscoveryWarning,
    ResourceEstimate,
)

FloatArray = NDArray[np.float64]

ENGINE_ID = "D27"
#: relative RMSE difference below which two contestants are reported as not distinguishable
TIE = 0.05
DEFAULT_CONTESTANTS = ("d11", "d12", "reference:km-sir", "unde:PM-003")
CALIBRATED_PREFIXES = ("reference:", "unde:", "candidate:")
MIN_HELD_OUT = 3
MAX_WINDOWS = 10

RANKING_RULE = (
    "Blocked split by time: every contestant is fitted on observations up to t_split (the first `split` "
    "fraction of the distinct observation times) and predicts the target after it. Ranked by RMSE of the "
    f"target on the held-out block, lowest first; RMSEs within {TIE:.0%} of each other (relative to the lower) "
    "are reported as not distinguishable by this metric. Parameter counts, fitting-block RMSE and warnings are "
    "shown beside the metric and never combined with it (no composite score). Contestants that fail are listed "
    "with the reason and not ranked.")

OPTIONS: dict[str, str] = {
    "contestants": f"list of contestants (default {list(DEFAULT_CONTESTANTS)}): d11, d12, reference:km-sir, "
                   "reference:km-seir, unde:PM-003, unde:PM-005, candidate:<id>",
    "split": "fraction of the distinct observation times in the fitting block (default 0.75, 0.3 to 0.95)",
    "calibration": "options passed to D22 for the calibrated contestants (observed, population, noise, network, "
                   "n_realisations, ...)",
    "d12_states": "states for the D12 contestant (default: the target alone)",
    "d12_options": "options passed to D12 (default: none, i.e. D12's default configuration)",
    "windows": "number of expanding windows (default 1: the single split). With W > 1 the ranking is still made "
               "on the single split; W - 1 earlier windows, each stepping back by one held-out block, are added "
               "with every contestant refitted on its own fitting block and its RMSE reported per window",
}


def _split_time(t: FloatArray, split: float) -> float:
    """The last fitting time under D22's rule (``ceil(split * n)`` distinct times, at least 2)."""
    tu = np.unique(t[np.isfinite(t)])
    n = max(2, int(np.ceil(split * tu.size)))
    return float(tu[min(n, tu.size) - 1])


def _window_cuts(t: FloatArray, split: float, n_windows: int) -> list[tuple[int, int]]:
    """Expanding windows as (fit count, fit + test count) of distinct times. The last window is the
    single split; each earlier one steps back by the length of its held-out block."""
    tu = np.unique(t[np.isfinite(t)])
    first = max(2, int(np.ceil(split * tu.size)))
    block = tu.size - first
    cuts = [first - block * (n_windows - 1 - k) for k in range(n_windows)]
    if block < MIN_HELD_OUT or cuts[0] < 3:
        raise ValueError(f"{n_windows} windows of {block} held-out times do not fit {tu.size} distinct times")
    return [(c, c + block) for c in cuts]


def _subset(data: LoadedData, mask: NDArray[np.bool_]) -> LoadedData:
    assert data.frame is not None
    frame = data.frame.loc[mask].reset_index(drop=True)
    schema = data.schema.model_copy(update={"n_rows": len(frame)})
    return LoadedData(kind=data.kind, frame=frame, schema=schema)


def _rmse(a: FloatArray, b: FloatArray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return None
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


class ModelArenaEngine:
    """D27: compare contestants of different kinds on one blocked split with one metric."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Model arena", package="model-selection", status="implemented",
            summary="Fit symbolic-regression, system-identification and calibrated mechanistic models on the same "
                    "fitting block and rank them by one stated metric on the held-out block.",
            data_kinds=["time-series"], backends=["d11", "d12", "d22"], options=dict(OPTIONS),
            limitations=["one held-out block of one dataset; a ranking is not evidence that a model is correct",
                         "calibrated stochastic models are scored by their expected value, not their spread"],
            status_reason="tested on a synthetic network epidemic with all four default contestants.")

    # ------------------------------------------------------------- checks
    def _options(self, config: DiscoveryConfiguration) -> dict[str, Any]:
        o = dict(config.options)
        unknown = sorted(set(o) - set(OPTIONS))
        if unknown:
            raise ValueError(f"unknown option(s) {unknown}; known: {sorted(OPTIONS)}")
        cont = o.get("contestants", list(DEFAULT_CONTESTANTS))
        if not isinstance(cont, list) or not cont or not all(isinstance(c, str) for c in cont):
            raise ValueError("option 'contestants' must be a non-empty list of names")
        for c in cont:
            if c not in ("d11", "d12") and not c.startswith(CALIBRATED_PREFIXES):
                raise ValueError(f"unknown contestant {c!r}")
        if len(set(cont)) != len(cont):
            raise ValueError("a contestant is listed twice")
        split = opt_float(o, "split", 0.75, 0.3, 0.95)
        cal = o.get("calibration", {})
        if not isinstance(cal, dict):
            raise ValueError("option 'calibration' must be an object")
        if "split" in cal:
            raise ValueError("give the split once, as the arena option 'split'")
        d12o = o.get("d12_options", {})
        if not isinstance(d12o, dict):
            raise ValueError("option 'd12_options' must be an object")
        st = o.get("d12_states")
        if st is not None and (not isinstance(st, list) or not all(isinstance(s, str) for s in st)):
            raise ValueError("option 'd12_states' must be a list of column names")
        w = o.get("windows", 1)
        if not isinstance(w, int) or isinstance(w, bool) or not 1 <= w <= MAX_WINDOWS:
            raise ValueError(f"option 'windows' must be an integer from 1 to {MAX_WINDOWS}")
        return {"contestants": cont, "split": split, "calibration": cal, "d12_options": d12o, "d12_states": st,
                "windows": w}

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        frame = data.frame
        tcol = config.objective.time_column or data.schema.time_column
        target = config.objective.target
        if frame is None:
            reasons.append("the arena needs a table")
        else:
            if not tcol or tcol not in frame.columns:
                reasons.append("no time column: the arena compares forecasts of a time series")
            if not target or target not in frame.columns:
                reasons.append("give the target column (objective.target)")
            for c in (tcol, target):
                if c and c in frame.columns and not pd.api.types.is_numeric_dtype(frame[c]):
                    reasons.append(f"column {c!r} is not numeric")
        try:
            o = self._options(config)
            if frame is not None and tcol and tcol in frame.columns and not reasons:
                t = frame[tcol].to_numpy(dtype=float)
                n_out = int(np.sum(t > _split_time(t, o["split"])))
                if n_out < MIN_HELD_OUT:
                    reasons.append(f"only {n_out} held-out observations (need {MIN_HELD_OUT})")
                elif o["windows"] > 1:
                    _window_cuts(t, o["split"], o["windows"])
        except ValueError as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n = 0 if data.frame is None else len(data.frame)
        return ResourceEstimate(seconds=round(30.0 + n * 0.01, 1), memory_mb=300.0,
                                notes=["the sum of the contestants' own runs; calibrated stochastic models dominate"])

    # ------------------------------------------------------------- contestants
    def _d11(self, data: LoadedData, config: DiscoveryConfiguration, tcol: str, target: str,
             fit_mask: NDArray[np.bool_], ctx: RunContext) -> dict[str, Any]:
        from .discovery.symbolic.engine import SymbolicRegressionEngine
        from .expressions import from_dict
        from .expressions.evaluate import evaluate

        sub = _subset(data, fit_mask)
        cfg = DiscoveryConfiguration(engine_id="D11", dataset=config.dataset,
                                     objective=DiscoveryObjective(task="symbolic-regression", target=target,
                                                                  inputs=[tcol]),
                                     backends=["templates", "sparse"], split="random", seed=config.seed,
                                     time_limit_s=config.time_limit_s)
        res = SymbolicRegressionEngine().run(sub, cfg, ctx)
        rec = next((c for c in res.candidates if c.id == res.recommended_id), None)
        if rec is None:
            raise RuntimeError("D11 made no recommendation")
        assert data.frame is not None
        t = data.frame[tcol].to_numpy(dtype=float)
        pred = np.broadcast_to(np.asarray(evaluate(from_dict(rec.expression), {tcol: t}), float), t.shape)
        return {"pred": np.asarray(pred, float), "model": f"{target} = {rec.infix}", "n_params": rec.n_constants,
                "warnings": [w.code for w in res.warnings]}

    def _d12(self, data: LoadedData, config: DiscoveryConfiguration, tcol: str, target: str,
             fit_mask: NDArray[np.bool_], states: list[str], d12_options: dict[str, Any],
             ctx: RunContext) -> dict[str, Any]:
        from .candidates import CandidateModel
        from .discovery.dynamics.engine import SystemIdentificationEngine
        from .simulation.candidate import simulate_candidate

        if target not in states:
            raise ValueError("the D12 states must include the target")
        sub = _subset(data, fit_mask)
        cfg = DiscoveryConfiguration(engine_id="D12", dataset=config.dataset,
                                     objective=DiscoveryObjective(task="dynamics", time_column=tcol, states=states),
                                     split="blocked", seed=config.seed, time_limit_s=config.time_limit_s,
                                     options=dict(d12_options))
        res = SystemIdentificationEngine().run(sub, cfg, ctx)
        raw = res.details.get("candidate_model")
        if not raw:
            raise RuntimeError("D12 made no recommendation")
        model = CandidateModel.model_validate(raw)
        assert data.frame is not None
        t = data.frame[tcol].to_numpy(dtype=float)
        order = np.argsort(t, kind="stable")
        ts = t[order]
        y0 = {s: float(data.frame[s].to_numpy(dtype=float)[order][0]) for s in model.states}
        uniq, inv = np.unique(ts, return_inverse=True)
        sim = simulate_candidate(model, uniq, y0=y0)
        pred_sorted = np.asarray(sim.series[target], float)[inv]
        pred = np.empty_like(t)
        pred[order] = pred_sorted
        eqs = "; ".join(f"{k} = {v}" for k, v in model.describe().items())
        return {"pred": pred, "model": eqs, "n_params": len(model.parameters),
                "warnings": [w.code for w in res.warnings],
                "note": "" if sim.success else f"simulation stopped early: {sim.message}"}

    def _d22(self, name: str, data: LoadedData, config: DiscoveryConfiguration, tcol: str, target: str,
             split: float, cal: dict[str, Any], ctx: RunContext) -> dict[str, Any]:
        from .inference.calibration.engine import CalibrationEngine

        opts = {**cal, "model": name, "split": split}
        cfg = DiscoveryConfiguration(engine_id="D22", dataset=config.dataset,
                                     objective=DiscoveryObjective(task="calibration", time_column=tcol),
                                     seed=config.seed, time_limit_s=config.time_limit_s, options=opts)
        eng = CalibrationEngine()
        comp = eng.check_compatibility(data, cfg)
        if not comp.compatible:
            raise ValueError("; ".join(comp.reasons))
        res = eng.run(data, cfg, ctx)
        fc = res.details.get("forecast", {})
        cols = fc.get("columns", {})
        if target not in cols:
            raise ValueError(f"the target {target!r} is not one of D22's observed columns {sorted(cols)}; "
                             "map it in calibration.observed")
        col = cols[target]
        assert data.frame is not None
        t = data.frame[tcol].to_numpy(dtype=float)
        pred = np.full(t.shape, np.nan)
        lookup = dict(zip((float(x) for x in col["t"]), (np.nan if v is None else float(v)
                                                       for v in col["predicted"]), strict=True))
        # D22 reports the expected values at the fitting times ("fitted") and at the held-out times
        fit_t = [float(x) for x in t[t <= float(fc.get("t_split", np.inf))]]
        fitted = col.get("fitted", [])
        if len(fitted) == len(np.unique(fit_t)):
            for ti, v in zip(np.unique(fit_t), fitted, strict=True):
                lookup.setdefault(float(ti), np.nan if v is None else float(v))
        for i, ti in enumerate(t):
            if float(ti) in lookup:
                pred[i] = lookup[float(ti)]
        calib = res.details.get("calibration", {})
        params = calib.get("parameters", []) if isinstance(calib, dict) else []
        est = {p["name"]: p["value"] for p in params if isinstance(p, dict) and "name" in p}
        approach = res.details.get("network_approach")
        model_txt = ", ".join(f"{k} = {v:.4g}" for k, v in est.items() if isinstance(v, int | float))
        return {"pred": pred, "model": f"{name}: {model_txt}" if model_txt else name, "n_params": len(est),
                "warnings": [w.code for w in res.warnings],
                "note": (approach.get("approach", "") if isinstance(approach, dict) else str(approach or "")),
                "fit_rmse_from_engine": col.get("error", {})}

    def _predict(self, name: str, data: LoadedData, config: DiscoveryConfiguration, tcol: str, target: str,
                 fit_mask: NDArray[np.bool_], split: float, o: dict[str, Any], ctx: RunContext) -> dict[str, Any]:
        if name == "d11":
            return self._d11(data, config, tcol, target, fit_mask, ctx)
        if name == "d12":
            return self._d12(data, config, tcol, target, fit_mask, o["d12_states"] or [target],
                             o["d12_options"], ctx)
        return self._d22(name, data, config, tcol, target, split, o["calibration"], ctx)

    def _earlier_windows(self, data: LoadedData, config: DiscoveryConfiguration, tcol: str, target: str,
                         t: FloatArray, y: FloatArray, o: dict[str, Any], ctx: RunContext) -> list[dict[str, Any]]:
        """Per-window held-out RMSE of every contestant on the windows before the single split."""
        tu = np.unique(t[np.isfinite(t)])
        out: list[dict[str, Any]] = []
        cuts = _window_cuts(t, o["split"], o["windows"])
        for k, (fit_n, end_n) in enumerate(cuts[:-1]):
            t_fit, t_end = float(tu[fit_n - 1]), float(tu[end_n - 1])
            fit_mask = t <= t_fit
            test_mask = (t > t_fit) & (t <= t_end)
            # D22 applies its own split rule to the data it is given: give it the rows up to the
            # window's end and the fraction whose ceil gives exactly fit_n of those end_n times
            split_k = (fit_n - 0.5) / end_n
            upto = t <= t_end
            rows = []
            for name in o["contestants"]:
                ctx.check()
                try:
                    if name.startswith(CALIBRATED_PREFIXES):
                        if not 0.3 <= split_k <= 0.95:
                            raise ValueError(f"window split {split_k:.3f} is outside D22's range 0.3 to 0.95")
                        part = self._predict(name, _subset(data, upto), config, tcol, target, fit_mask[upto],
                                             split_k, o, ctx)["pred"]
                        pred = np.full(t.shape, np.nan)
                        pred[upto] = part
                    else:
                        pred = self._predict(name, data, config, tcol, target, fit_mask, o["split"], o, ctx)["pred"]
                    rmse = _rmse(pred[test_mask], y[test_mask])
                    rows.append({"contestant": name, "status": "ok" if rmse is not None else "failed",
                                 "rmse_held_out": rmse})
                except Cancelled:
                    raise
                except Exception as e:  # listed with its reason, like the single split
                    rows.append({"contestant": name, "status": "failed", "error": f"{type(e).__name__}: {e}"})
            out.append({"window": k + 1, "t_fit_end": t_fit, "t_test_end": t_end,
                        "n_fit": int(fit_mask.sum()), "n_held_out": int(test_mask.sum()), "rows": rows})
        return out

    # ------------------------------------------------------------- run
    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D27 cannot run on these data: " + "; ".join(comp.reasons))
        o = self._options(config)
        assert data.frame is not None
        tcol = config.objective.time_column or data.schema.time_column
        target = config.objective.target
        assert tcol and target
        t = data.frame[tcol].to_numpy(dtype=float)
        y = data.frame[target].to_numpy(dtype=float)
        t_split = _split_time(t, o["split"])
        fit_mask = t <= t_split
        test_mask = t > t_split
        rows: list[dict[str, Any]] = []
        runs: list[BackendRun] = []
        conts: list[str] = o["contestants"]
        for k, name in enumerate(conts):
            ctx.check()
            ctx.report(k / len(conts), f"contestant {name}")
            t0 = time.monotonic()
            try:
                out = self._predict(name, data, config, tcol, target, fit_mask, o["split"], o, ctx)
                pred = out.pop("pred")
                row = {"contestant": name, "status": "ok", **out,
                       "rmse_held_out": _rmse(pred[test_mask], y[test_mask]),
                       "rmse_fit": _rmse(pred[fit_mask], y[fit_mask]),
                       "n_held_out": int(np.sum(test_mask & np.isfinite(pred) & np.isfinite(y))),
                       "t": t[test_mask].tolist(),
                       "predicted": [None if not np.isfinite(v) else float(v) for v in pred[test_mask]]}
                if row["rmse_held_out"] is None:
                    row["status"] = "failed"
                    row["error"] = ("no finite prediction on the held-out block"
                                    + (f" ({row['note']})" if row.get("note") else ""))
                runs.append(BackendRun(backend=name, status="ok" if row["status"] == "ok" else "failed",
                                       seconds=round(time.monotonic() - t0, 2), n_candidates=1))
            except Cancelled:
                raise
            except Exception as e:  # a failed contestant is a result, listed with its reason
                row = {"contestant": name, "status": "failed", "error": f"{type(e).__name__}: {e}"}
                runs.append(BackendRun(backend=name, status="failed", seconds=round(time.monotonic() - t0, 2),
                                       message=row["error"][:300]))
            rows.append(row)

        ranked = sorted((r for r in rows if r["status"] == "ok"), key=lambda r: r["rmse_held_out"])
        best = ranked[0]["rmse_held_out"] if ranked else None
        for i, r in enumerate(ranked):
            r["rank"] = i + 1
            r["tied_with_best"] = bool(best is not None and best > 0
                                       and (r["rmse_held_out"] - best) / best < TIE) or r["rmse_held_out"] == best
        warnings: list[DiscoveryWarning] = []
        if len(ranked) >= 2 and ranked[1]["tied_with_best"]:
            names = [r["contestant"] for r in ranked if r["tied_with_best"]]
            warnings.append(DiscoveryWarning(code="not-distinguishable", severity="info",
                                             message=f"{', '.join(names)}: held-out RMSEs within {TIE:.0%}; this "
                                                     "metric does not tell them apart."))
        failed = [r["contestant"] for r in rows if r["status"] != "ok"]
        if failed:
            warnings.append(DiscoveryWarning(code="contestant-failed", severity="warning",
                                             message=f"not ranked (failed): {', '.join(failed)}"))
        warnings.append(DiscoveryWarning(code="one-dataset", severity="info",
                                         message="A ranking on one held-out block of one dataset is not evidence "
                                                 "that a model is correct."))
        extra: dict[str, Any] = {}
        if o["windows"] > 1:
            tu = np.unique(t[np.isfinite(t)])
            ctx.report(0.99, "earlier windows")
            windows = self._earlier_windows(data, config, tcol, target, t, y, o, ctx)
            windows.append({"window": o["windows"], "t_fit_end": t_split, "t_test_end": float(tu[-1]),
                            "n_fit": int(fit_mask.sum()), "n_held_out": int(test_mask.sum()),
                            "rows": [{"contestant": r["contestant"], "status": r["status"],
                                      **({"rmse_held_out": r["rmse_held_out"]} if r["status"] == "ok"
                                         else {"error": r.get("error", "")})} for r in rows]})
            extra["windows"] = windows
            warnings.append(DiscoveryWarning(code="windows-not-ranked", severity="info",
                                             message="The ranking uses the single split (the last window); "
                                                     "earlier windows are reported per window and not combined."))
        ctx.report(1.0, "done")
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, ranking_rule=RANKING_RULE, backends=runs, warnings=warnings,
            split_summary={"kind": "blocked", "t_split": t_split, "n_fit": int(fit_mask.sum()),
                           "n_held_out": int(test_mask.sum())},
            details={"arena": {"target": target, "time_column": tcol, "metric": "RMSE of the target on the held-out "
                               "block", "t_split": t_split, "tie": TIE, "rows": rows,
                               "observed": {"t": t[test_mask].tolist(),
                                            "y": [None if not np.isfinite(v) else float(v) for v in y[test_mask]]},
                               "winner": ranked[0]["contestant"] if ranked else None, **extra}})
