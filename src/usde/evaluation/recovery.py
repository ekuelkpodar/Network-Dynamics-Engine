"""A5 recovery benchmark: a known power law and a held-out predictive comparison.

Synthetic data: period T = r^1.5 (Kepler's third law in dimensionless units), positive
radii, optional multiplicative log-normal noise. The oracle for the exponent is the slope of
log T on log r (ordinary least squares). Predictive evaluation uses *independent unseen
radii*: the fitting radii lie in ``train_range`` and the test radii in ``test_range``. This is
radius extrapolation, not forecasting: the rows have no time order and are never passed to a
chronological split.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from unde.toolkit.result import ToolResult, rng, timed

Arr = NDArray[np.float64]
EXPONENT = 1.5


def kepler_data(n: int, lo: float, hi: float, *, seed: int, noise: float = 0.0, stream: int = 381) -> tuple[Arr, Arr]:
    if not 0 < lo < hi or n < 3:
        raise ValueError("need 0 < lo < hi and n >= 3")
    g = rng(seed, stream)
    r = np.sort(g.uniform(lo, hi, n))
    T = r ** EXPONENT * (np.exp(g.normal(0, noise, n)) if noise else 1.0)
    return r, T


def log_slope(r: Arr, T: Arr) -> tuple[float, float, float]:
    """(exponent, prefactor, standard error of the exponent) of T = c r^k by log-log OLS."""
    if np.any(r <= 0) or np.any(T <= 0):
        raise ValueError("log-log fit needs positive inputs")
    x, y = np.log(r), np.log(T)
    A = np.column_stack([x, np.ones_like(x)])
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = max(len(x) - 2, 1)
    s2 = float(res[0]) / dof if res.size else 0.0
    se = float(np.sqrt(s2 / np.sum((x - x.mean()) ** 2)))
    return float(coef[0]), float(np.exp(coef[1])), se


def benchmark(*, seed: int = 0, n_train: int = 40, n_test: int = 20, noise: float = 0.02,
              train_range: tuple[float, float] = (0.4, 2.0), test_range: tuple[float, float] = (2.5, 6.0),
              use_d11: bool = False) -> ToolResult:
    with timed() as elapsed:
        r_tr, T_tr = kepler_data(n_train, *train_range, seed=seed, noise=noise, stream=381)
        r_te, T_te = kepler_data(n_test, *test_range, seed=seed, noise=noise, stream=382)
        k, c, se = log_slope(r_tr, T_tr)
        lin = np.polyfit(r_tr, T_tr, 1)
        pred_pow = c * r_te ** k
        pred_lin = np.polyval(lin, r_te)

        def rmse(p: NDArray[np.floating[Any]]) -> float:
            return float(np.sqrt(np.mean((p - T_te) ** 2)))

        values: dict[str, Any] = {"exponent": k, "exponent_se": se, "prefactor": c,
                                  "linear_coefficients": lin.tolist(),
                                  "rmse_power_law_test": rmse(pred_pow), "rmse_linear_test": rmse(pred_lin)}
        if use_d11:
            values["d11"] = _run_d11(r_tr, T_tr, r_te, T_te, seed)
    return ToolResult(method="power-law-recovery", seed=seed,
                      parameters={"n_train": n_train, "n_test": n_test, "noise": noise,
                                  "train_range": train_range, "test_range": test_range, "true_exponent": EXPONENT},
                      units={"r": "dimensionless", "T": "dimensionless"},
                      values=values, errors={"exponent_error": abs(k - EXPONENT)},
                      warnings=["held-out rows are unseen radii (extrapolation), not a forecast"],
                      runtime_s=elapsed())


def _run_d11(r_tr: Arr, T_tr: Arr, r_te: Arr, T_te: Arr, seed: int) -> dict[str, Any]:
    """Run D11 (templates and sparse backends) on the training radii only and score the
    recommended equation on the unseen radii."""
    import pandas as pd

    from ..discovery.base import RunContext
    from ..discovery.symbolic.engine import SymbolicRegressionEngine
    from ..ingestion.readers import LoadedData
    from ..schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    frame = pd.DataFrame({"r": r_tr, "T": T_tr})
    data = LoadedData(kind="table", schema=DataSchema(kind="table", n_rows=len(frame)), frame=frame)
    cfg = DiscoveryConfiguration(engine_id="D11", dataset=DatasetRef(dataset_id="kepler", version="synthetic"),
                                 objective=DiscoveryObjective(task="symbolic-regression", target="T", inputs=["r"]),
                                 backends=["templates", "sparse"], split="random", seed=seed,
                                 options={"n_bootstrap": 5})
    res = SymbolicRegressionEngine().run(data, cfg, RunContext())
    rec = next(c for c in res.candidates if c.recommended)
    from ..expressions import evaluate, from_dict

    pred = np.asarray(evaluate(from_dict(rec.expression), {"r": r_te}), dtype=np.float64)
    return {"equation": rec.infix, "evidence_status": rec.evidence_status,
            "rmse_test": float(np.sqrt(np.mean((pred - T_te) ** 2)))}
