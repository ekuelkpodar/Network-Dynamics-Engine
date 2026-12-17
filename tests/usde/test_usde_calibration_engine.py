"""D22 engine interface: options, details keys, stored candidates, bounds origins, sbi interface, no synthetic imports."""

from __future__ import annotations

import ast
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import usde
from usde.candidates import CandidateModel, CandidateParameter, CandidateStore
from usde.datasets import DatasetStore
from usde.discovery.base import RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.experiments import ExperimentStore
from usde.expressions import parse, to_dict
from usde.inference.calibration import (
    GraphFamily,
    KnownNetwork,
    MeanField,
    ReferenceODE,
    UndeStochastic,
)
from usde.inference.calibration.engine import CalibrationEngine
from usde.inference.sbi import STATUS, Simulator
from usde.observation import ObservationModel, observe
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective, ReaderConfig

DETAIL_KEYS = {"calibration", "identifiability", "network_approach", "observation_model", "predictive", "forecast",
               "bounds"}


def _store_sir(root: Path, dataset_id: str = "sir-cases", drop_time: bool = False) -> DatasetStore:
    grid = np.linspace(0.0, 60.0, 61)
    lat = ReferenceODE("km-sir").simulate({"beta": 0.6, "gamma": 0.2, "i0": 1e-3}, grid, 0)
    om = ObservationModel(quantity="incidence", population=1e4, noise="poisson")
    y = observe(lat, grid, om, np.random.default_rng(0), t_obs=grid[1:])
    frame = pd.DataFrame({"t": grid[1:], "cases": y})
    if drop_time:
        frame = frame.drop(columns="t")
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    store = DatasetStore(root / "datasets")
    store.import_bytes(buf.getvalue().encode(), f"{dataset_id}.csv", dataset_id=dataset_id,
                       reader=ReaderConfig(time_column=None if drop_time else "t", no_time_column=drop_time))
    return store


def _cfg(dataset_id: str, root: Path, **options: object) -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D22", dataset=DatasetRef(dataset_id=dataset_id),
                                  objective=DiscoveryObjective(task="calibration", time_column="t"), seed=0,
                                  options={"population": 1e4, "data_root": str(root), **options})


def test_usde_calibration_engine_through_an_experiment(tmp_path: Path) -> None:
    store = _store_sir(tmp_path)
    assert spec("D22").status == "implemented"
    exps = ExperimentStore(tmp_path, store)
    exp = exps.create(_cfg("sir-cases", tmp_path, profiles=False, n_draws=20, n_starts=1))
    done = exps.execute(exp.id)
    assert done.status == "succeeded", done.error
    res = exps.result(exp.id)
    assert DETAIL_KEYS <= set(res.details)
    cal = res.details["calibration"]
    est = {p["name"]: p["value"] for p in cal["parameters"]}
    assert abs(est["beta"] - 0.6) / 0.6 < 0.1 and abs(est["gamma"] - 0.2) / 0.2 < 0.1
    assert res.details["observation_model"]["cases"]["quantity"] == "incidence"
    assert "text" in res.details["observation_model"]["cases"]
    assert res.details["network_approach"]["approach"].startswith("none")
    assert {"t", "median", "lo", "hi", "coverage"} <= set(res.details["predictive"])
    assert {"t", "observed", "predicted", "error"} <= set(res.details["forecast"])
    assert all("origin" in b for b in res.details["bounds"])
    assert [c.lhs for c in res.candidates] == ["S", "I", "R"]
    assert res.recommended_id == "cal-001" and all(c.evidence_status == "candidate" for c in res.candidates)
    assert res.candidates[0].parameters and res.candidates[0].metrics.n_test > 0
    # residuals on the fitting block (MVP item 14)
    r = res.candidates[0].residuals
    assert r is not None and r.lag1_autocorrelation is not None and r.shapiro_p is not None
    assert any("fitting block" in n for n in r.notes)
    assert "residuals_fit" in res.details["forecast"]["columns"]["cases"]


def test_usde_calibration_engine_compatibility(tmp_path: Path) -> None:
    store = _store_sir(tmp_path)
    _store_sir(tmp_path, "no-time", drop_time=True)
    eng = get_engine("D22")
    assert isinstance(eng, CalibrationEngine)
    data = store.load("sir-cases")
    assert eng.check_compatibility(data, _cfg("sir-cases", tmp_path)).compatible
    assert not eng.check_compatibility(data, _cfg("sir-cases", tmp_path, colour="red")).compatible
    bad = _cfg("sir-cases", tmp_path, observed={"cases": "deaths"})
    assert any("unknown quantity" in r for r in eng.check_compatibility(data, bad).reasons)
    assert not eng.check_compatibility(data, _cfg("sir-cases", tmp_path, model="unde:PM-999")).compatible
    wrong_task = _cfg("sir-cases", tmp_path).model_copy(update={"objective": DiscoveryObjective(task="dynamics")})
    assert not eng.check_compatibility(data, wrong_task).compatible
    nt = store.load("no-time")
    cfg = _cfg("no-time", tmp_path).model_copy(update={"objective": DiscoveryObjective(task="calibration")})
    assert not eng.check_compatibility(nt, cfg).compatible
    mf = eng.check_compatibility(data, _cfg("sir-cases", tmp_path, model="unde:PM-003"))
    assert mf.compatible and any("mean-field" in w for w in mf.warnings)


def test_usde_calibration_engine_loads_a_stored_candidate(tmp_path: Path) -> None:
    store = _store_sir(tmp_path)
    names = {"S", "I", "R", "b", "g"}
    CandidateStore(tmp_path).save(CandidateModel(
        id="cand-sir-engine", kind="ode", states=["S", "I", "R"],
        equations={"S": to_dict(parse("-b*S*I", variables=names)), "I": to_dict(parse("b*S*I - g*I", variables=names)),
                   "R": to_dict(parse("g*I", variables=names))},
        parameters=[CandidateParameter(name="b", value=0.3), CandidateParameter(name="g", value=0.3)]))
    res = CalibrationEngine().run(store.load("sir-cases"),
                                  _cfg("sir-cases", tmp_path, model="candidate:cand-sir-engine", profiles=False,
                                       n_draws=20, n_starts=1), RunContext())
    est = {p["name"]: p["value"] for p in res.details["calibration"]["parameters"]}
    assert set(est) == {"b", "g", "i0"}
    assert res.details["model"]["kind"] == "candidate"


def test_usde_calibration_unde_bounds_record_their_origin() -> None:
    import unde

    t = np.arange(1.0, 61.0)
    from usde.inference.calibration import rate_bounds_from_times

    rb = rate_bounds_from_times(t)
    m = UndeStochastic("PM-003", KnownNetwork(unde.graphs.erdos_renyi(200, 6.0, seed=1)), n_realisations=4,
                       rate_bounds=rb)
    assert m.param_names == ["beta", "gamma"] and not m.deterministic
    for p in ("beta", "gamma"):
        assert "UNDE ParamSpec has no upper bound" in m.bound_origin[p]
        assert "data-derived" in m.bound_origin[p]
        assert m.bounds[p] == pytest.approx(rb[0])
    # common random numbers: the same seed gives the same mean trajectory
    grid = np.linspace(0.0, 30.0, 31)
    a = m.simulate({"beta": 0.1, "gamma": 0.2}, grid, 7)
    b = m.simulate({"beta": 0.1, "gamma": 0.2}, grid, 7)
    np.testing.assert_array_equal(a["I"], b["I"])
    assert abs(a["S"][0] + a["I"][0] + a["R"][0] - 1.0) < 1e-12
    mf = UndeStochastic("PM-003", MeanField(500, mean_degree=6.0))
    assert mf.param_names == ["beta_mf", "gamma"] and mf.deterministic
    assert "not identified" in mf.describe()["network"]["assumes"]
    gf = UndeStochastic("PM-005", GraphFamily("erdos_renyi", 150, {"mean_degree": (4.0, 8.0)}, seed=3),
                        n_realisations=3)
    args = gf.describe()["graph_args"]
    assert len(args) == 3 and all(4.0 <= a["mean_degree"] <= 8.0 for a in args)
    assert args == UndeStochastic("PM-005", GraphFamily("erdos_renyi", 150, {"mean_degree": (4.0, 8.0)}, seed=3),
                                  n_realisations=3).describe()["graph_args"]
    with pytest.raises(ValueError):
        GraphFamily("erdos_renyi", 100, {"m": (1, 2)})


def test_usde_calibration_sbi_simulator_interface() -> None:
    assert STATUS == "implemented"
    grid = np.linspace(0.0, 40.0, 41)
    om = ObservationModel(quantity="incidence", population=1e4, noise="poisson")
    sim = Simulator(ReferenceODE("km-sir", fixed={"i0": 1e-3}), {"cases": (om, grid[1:])}, grid)
    assert sim.param_names == ["beta", "gamma"]
    clean = sim([0.5, 0.2])
    lat = ReferenceODE("km-sir").simulate({"beta": 0.5, "gamma": 0.2, "i0": 1e-3}, grid, 0)
    np.testing.assert_allclose(clean, observe(lat, grid, om, t_obs=grid[1:]))
    np.testing.assert_array_equal(sim({"beta": 0.5, "gamma": 0.2}, seed=3), sim([0.5, 0.2], seed=3))
    assert not np.array_equal(sim([0.5, 0.2], seed=3), sim([0.5, 0.2], seed=4))
    with pytest.raises(ValueError):
        sim([0.5])
    doc = (Path(__file__).resolve().parents[2] / "docs" / "SIMULATION_BASED_INFERENCE.md").read_text()
    assert "(D24): implemented" in doc and "(D23): proposed" in doc and "not built" in doc


def test_usde_calibration_engines_never_import_the_synthetic_factory() -> None:
    """Engines (everything under usde.inference and usde.observation except the demos) never import usde.synthetic."""
    base = Path(usde.__file__).parent
    files = [p for d in ("inference", "observation") for p in (base / d).rglob("*.py") if p.name != "demos.py"]
    assert files
    for path in files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                continue
            for mod in mods:
                assert "synthetic" not in mod, f"{path} imports {mod}"
