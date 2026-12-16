"""D22 deterministic calibration: km-sir and an ODE candidate recover known parameters.

Tolerances are stated before running: with daily incidence of a population of 1e5 and
Poisson noise, beta and gamma within 3 % relative error, the 95 % profile intervals
contain the truth, and the 90 % predictive band covers at least 75 % of the held-out
days. Fixed seeds throughout.
"""

from __future__ import annotations

import numpy as np
import pytest

from usde.candidates import CandidateModel, CandidateParameter
from usde.discovery.base import Cancelled, RunContext
from usde.expressions import parse, to_dict
from usde.inference.calibration import (
    CalibrationResult,
    CandidateODE,
    ObservedSeries,
    ReferenceODE,
    calibrate,
    rate_bounds_from_times,
)
from usde.inference.calibration.identifiability import identifiability_report
from usde.observation import ObservationModel, observe

TRUTH = {"beta": 0.5, "gamma": 0.2, "i0": 1e-3}
N = 1e5
REL_TOL = 0.03


def _data(seed: int = 1) -> tuple[np.ndarray, np.ndarray, ObservationModel]:
    grid = np.linspace(0.0, 80.0, 81)
    lat = ReferenceODE("km-sir").simulate(TRUTH, grid, 0)
    om = ObservationModel(quantity="incidence", population=N, noise="poisson")
    t = grid[1:]
    return t, observe(lat, grid, om, np.random.default_rng(seed), t_obs=t), om


@pytest.fixture(scope="module")
def km_sir_fit() -> CalibrationResult:
    t, y, om = _data()
    model = ReferenceODE("km-sir", rate_bounds=rate_bounds_from_times(t))
    return calibrate(model, [ObservedSeries("cases", om, t, y)], seed=0, n_draws=100)


def test_usde_calibration_km_sir_recovers_beta_gamma(km_sir_fit: CalibrationResult) -> None:
    res = km_sir_fit
    for k in ("beta", "gamma"):
        est = res.estimate(k)
        assert est is not None and abs(est - TRUTH[k]) / TRUTH[k] < REL_TOL, (k, est)
        lo, hi = res.interval(k)
        assert lo is not None and hi is not None and lo <= TRUTH[k] <= hi, (k, lo, hi)
        assert res.profile(k).flat is False
    r = res.estimate("growth_rate")
    assert r is not None and abs(r - (0.5 * (1 - 1e-3) - 0.2)) / 0.3 < REL_TOL
    assert res.deterministic and res.n_realisations is None
    assert "profile likelihood" in res.interval_method
    rep = identifiability_report(res)
    assert {"beta", "gamma", "i0"} <= set(rep.identified) and not rep.flat
    assert "No network" in rep.network["statement"]


def test_usde_calibration_predictive_band_and_forecast(km_sir_fit: CalibrationResult) -> None:
    pred, fc = km_sir_fit.predictive, km_sir_fit.forecast
    assert pred["level"] == 0.9 and pred["n_draws"] == 100
    assert pred["coverage"] is not None and pred["coverage"] >= 0.75
    lo, hi = np.array(pred["lo"], float), np.array(pred["hi"], float)
    assert np.all(lo <= hi)
    assert km_sir_fit.split["n_test"] == len(fc["t"]) == 20
    assert fc["error"]["rmse"] is not None and fc["error"]["n"] == 20
    assert set(km_sir_fit.seeds) >= {"seed", "crn_seed", "predictive_seed"}


def test_usde_calibration_bounds_origin_and_observation_model(km_sir_fit: CalibrationResult) -> None:
    by = {b.name: b for b in km_sir_fit.bounds}
    assert by["beta"].origin.startswith("data-derived") and by["beta"].transform == "log"
    assert by["i0"].origin.startswith("stated default")
    om = km_sir_fit.observation_models["cases"]
    assert om.quantity == "incidence" and om.population == N and om.noise == "poisson"


def test_usde_calibration_candidate_ode() -> None:
    names = {"S", "I", "R", "b", "g"}
    cand = CandidateModel(
        id="cand-sir-test", kind="ode", states=["S", "I", "R"],
        equations={"S": to_dict(parse("-b*S*I", variables=names)), "I": to_dict(parse("b*S*I - g*I", variables=names)),
                   "R": to_dict(parse("g*I", variables=names))},
        parameters=[CandidateParameter(name="b", value=0.3), CandidateParameter(name="g", value=0.3)])
    t, y, om = _data(seed=2)
    model = CandidateODE(cand)
    assert model.param_names == ["b", "g", "i0"]
    assert model.bound_origin["b"].startswith("stored value")
    res = calibrate(model, [ObservedSeries("cases", om, t, y)], seed=0, profiles=False, n_draws=20)
    assert abs(res.estimate("b") - 0.5) / 0.5 < REL_TOL  # type: ignore[operator]
    assert abs(res.estimate("g") - 0.2) / 0.2 < REL_TOL  # type: ignore[operator]
    assert res.model == "candidate:cand-sir-test"


def test_usde_calibration_is_deterministic_and_fixed_parameters() -> None:
    t, y, om = _data(seed=3)
    runs = [calibrate(ReferenceODE("km-sir", fixed={"i0": 1e-3}), [ObservedSeries("cases", om, t, y)], seed=4,
                      profiles=False, n_draws=20, n_starts=1) for _ in range(2)]
    a, b = (r.model_dump(exclude={"runtime_s"}) for r in runs)
    assert a == b
    fixed = [p for p in runs[0].parameters if p.fixed]
    assert [(p.name, p.value) for p in fixed] == [("i0", 1e-3)]


def test_usde_calibration_cancellation() -> None:
    t, y, om = _data()
    calls = [0]

    def cancelled() -> bool:
        calls[0] += 1
        return calls[0] > 5

    with pytest.raises(Cancelled):
        calibrate(ReferenceODE("km-sir"), [ObservedSeries("cases", om, t, y)], ctx=RunContext(cancelled=cancelled))


def test_usde_calibration_rejects_bad_input() -> None:
    t, y, om = _data()
    with pytest.raises(ValueError, match="unknown parameter"):
        ReferenceODE("km-sir", fixed={"delta": 1.0})
    with pytest.raises(ValueError, match="bounds"):
        ReferenceODE("km-sir", bounds={"beta": [1.0, 0.5]})
    with pytest.raises(ValueError, match="cannot be calibrated"):
        ReferenceODE("lorenz-63")
    with pytest.raises(ValueError, match="split"):
        calibrate(ReferenceODE("km-sir"), [ObservedSeries("cases", om, t, y)], split=0.05)
