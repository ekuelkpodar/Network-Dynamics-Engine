"""Candidate models: schema validation, safe simulation, store, never in the verified catalogue."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import unde
from usde.candidates import (
    CANDIDATE_LABEL,
    CandidateModel,
    CandidateParameter,
    CandidateStore,
    new_id,
)
from usde.expressions import ExpressionError, parse, to_dict
from usde.reference import get, simulate
from usde.simulation.candidate import simulate_candidate


def _lv() -> CandidateModel:
    s = get("lotka-volterra")
    return CandidateModel(id=new_id(), name="LV", kind="ode", states=["x", "y"],
                          equations={k: to_dict(v) for k, v in s.trees().items()},
                          parameters=[CandidateParameter(name=k, value=v) for k, v in s.params.items()])


def test_usde_candidate_reproduces_reference_trajectory() -> None:
    ref = simulate("lotka-volterra", n_points=301)
    c = _lv()
    tr = simulate_candidate(c, ref.t, y0=get("lotka-volterra").y0, rtol=1e-10, atol=1e-12)
    assert tr.success and tr.provenance["label"] == CANDIDATE_LABEL
    for s in ("x", "y"):
        assert np.max(np.abs(tr.series[s] - ref.series[s])) < 1e-6


def test_usde_candidate_malformed_trees_are_rejected() -> None:
    eq = to_dict(parse("a*x"))
    with pytest.raises((ValidationError, ExpressionError)):
        CandidateModel(id=new_id(), kind="ode", states=["x"], equations={"x": {"type": "unary", "op": "system",
                                                                              "arg": eq}})
    with pytest.raises((ValidationError, ExpressionError)):  # unknown name
        CandidateModel(id=new_id(), kind="ode", states=["x"], equations={"x": to_dict(parse("a*x + b"))},
                       parameters=[CandidateParameter(name="a", value=1.0)])
    with pytest.raises((ValidationError, ExpressionError)):  # missing equation
        CandidateModel(id=new_id(), kind="ode", states=["x", "y"], equations={"x": eq},
                       parameters=[CandidateParameter(name="a", value=1.0)])
    with pytest.raises((ValidationError, ExpressionError)):
        CandidateModel(id="../evil", kind="ode", states=["x"], equations={"x": eq},
                       parameters=[CandidateParameter(name="a", value=1.0)])
    with pytest.raises(ValidationError):  # the status cannot be anything but "candidate"
        CandidateModel(id=new_id(), kind="ode", states=["x"], equations={"x": eq},
                       parameters=[CandidateParameter(name="a", value=1.0)],
                       evidence_status="verified")  # type: ignore[arg-type]


def test_usde_candidate_network_ode_on_a_ring_matches_hand_derivative() -> None:
    g = unde.graphs.ring(6)
    c = CandidateModel(id=new_id(), kind="network-ode", states=["x"],
                       node_terms={"x": to_dict(parse("-a*x"))},
                       coupling_terms={"x": to_dict(parse("k*sin(x_j - x_i)"))},
                       parameters=[CandidateParameter(name="a", value=0.3), CandidateParameter(name="k", value=1.5)])
    from usde.simulation.ode import NetworkTerms, network_rhs

    x = np.array([0.1, 0.5, -0.2, 0.9, 0.0, -0.7])
    f = network_rhs({"x": NetworkTerms(c.node_trees()["x"], c.coupling_trees()["x"])}, ["x"], c.param_values(), g)
    hand = np.array([-0.3 * x[i] + 1.5 * (np.sin(x[(i + 1) % 6] - x[i]) + np.sin(x[(i - 1) % 6] - x[i]))
                     for i in range(6)])
    assert np.allclose(f(0.0, x), hand, atol=1e-14)
    tr = simulate_candidate(c, np.linspace(0, 1, 11), y0={"x": x}, graph=g)
    assert tr.success and tr.series["x"].shape == (11, 6)


def test_usde_candidate_algebraic_evaluation() -> None:
    c = CandidateModel(id=new_id(), kind="algebraic", states=["y"], inputs=["x"],
                       equations={"y": to_dict(parse("c0*x**2 + c1"))},
                       parameters=[CandidateParameter(name="c0", value=2.5), CandidateParameter(name="c1", value=-1.0)])
    x = np.linspace(-1, 1, 5)
    tr = simulate_candidate(c, np.arange(5.0), inputs={"x": x})
    assert np.allclose(tr.series["y"], 2.5 * x**2 - 1)


def test_usde_candidate_store_round_trip_and_never_in_unde(tmp_path: Path) -> None:
    store = CandidateStore(tmp_path)
    c = store.save(_lv())
    assert store.get(c.id) == c and [x.id for x in store.list()] == [c.id]
    spec_ids = {s.id for s in unde.models.catalogue.SPECS}
    assert c.id not in spec_ids
    assert len(unde.models.catalogue.SPECS) + len(unde.models.catalogue.BLOCKED) >= 221
    reg = unde.load_registry()
    assert len(reg.models) == 323 and c.id not in {m.id for m in reg.models}
    path = store.root / f"{c.id}.json"
    path.write_text(path.read_text().replace('"op": "mul"', '"op": "system"', 1))
    with pytest.raises((ValidationError, ExpressionError)):
        store.get(c.id)


def test_usde_candidate_api_round_trip(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from unde.api import create_app

    client = TestClient(create_app(data_dir=tmp_path))
    store = CandidateStore(tmp_path / "usde")
    c = store.save(_lv())
    listed = client.get("/api/usde/candidates").json()
    assert [x["id"] for x in listed] == [c.id] and listed[0]["label"] == CANDIDATE_LABEL
    assert "dx/dt" in client.get(f"/api/usde/candidates/{c.id}").json()["equations_text"]
    sim = client.post(f"/api/usde/candidates/{c.id}/simulate",
                      json={"t_end": 5.0, "n_points": 51, "y0": {"x": 4.0, "y": 2.0}}).json()
    assert sim["success"] and len(sim["t"]) == 51 and sim["label"] == CANDIDATE_LABEL
    ref = simulate("lotka-volterra", np.asarray(sim["t"]))
    assert np.max(np.abs(np.asarray(sim["series"]["x"]) - ref.series["x"])) < 1e-5
    assert client.post(f"/api/usde/candidates/{c.id}/simulate", json={"t_end": 5.0}).status_code == 422
    assert client.get("/api/usde/candidates/cand-000000000000").status_code == 404


def test_usde_candidate_from_symbolic_experiment(tmp_path: Path) -> None:
    from usde.datasets import DatasetStore
    from usde.experiments import ExperimentStore
    from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    x = np.linspace(-2, 2, 120)
    csv = "x,y\n" + "".join(f"{a},{2.5 * a * a - 1}\n" for a in x)
    DatasetStore(tmp_path / "datasets").import_bytes(csv.encode(), "q.csv", dataset_id="quad-data")
    exps = ExperimentStore(tmp_path)
    cfg = DiscoveryConfiguration(engine_id="D11", dataset=DatasetRef(dataset_id="quad-data"),
                                 objective=DiscoveryObjective(task="symbolic-regression", target="y", inputs=["x"]),
                                 backends=["templates", "sparse"])
    exp = exps.execute(exps.create(cfg).id)
    assert exp.status == "succeeded", exp.error
    c = CandidateStore(tmp_path).from_experiment(exps, exp.id)
    assert c.kind == "algebraic" and c.source_experiment == exp.id and c.evidence_status == "candidate"
    tr = simulate_candidate(c, np.arange(len(x), dtype=float), inputs={"x": x})
    assert np.max(np.abs(tr.series["y"] - (2.5 * x**2 - 1))) < 1e-3
