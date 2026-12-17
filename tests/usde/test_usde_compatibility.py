"""D21 model compatibility: the four rules, reasons on every entry, and no registry row changed."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from usde.candidates import CandidateModel, CandidateParameter, CandidateStore
from usde.datasets import DatasetStore
from usde.discovery.base import RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.expressions import parse, to_dict
from usde.inference.compatibility import RULES, CompatibilityEngine, compatibility
from usde.ingestion.readers import read
from usde.profiling import profile
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective, ReaderConfig


def _load(frame: pd.DataFrame, time_column: str | None = "t") -> object:
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    cfg = ReaderConfig(time_column=time_column) if time_column else ReaderConfig(no_time_column=True)
    return read(buf.getvalue().encode(), "data.csv", cfg)


def _sir_counts() -> pd.DataFrame:
    t = np.arange(0, 60)
    i = (200 * np.exp(-((t - 25) / 8.0) ** 2)).round().astype(int)
    cases = (40 * np.exp(-((t - 22) / 8.0) ** 2)).round().astype(int)
    return pd.DataFrame({"t": t, "cases": cases, "I": i})


def _report(frame: pd.DataFrame, time_column: str | None = "t", **kw: object):  # type: ignore[no-untyped-def]
    data = _load(frame, time_column)
    return compatibility(profile(data), data.schema, **kw)  # type: ignore[attr-defined, arg-type]


def test_usde_compatibility_sir_counts_fit_pm003_and_km_sir() -> None:
    rep = _report(_sir_counts())
    for eid in ("PM-003", "PM-005", "km-sir", "km-seir"):
        e = rep.entry(eid)
        assert e.compatible, (eid, e.failed_rule)
        assert e.failed_rule == ""
        assert [r[:2] for r in e.reasons][:3] == ["R1", "R2", "R3"]
        assert e.calibratable and e.rank is not None
    pm3 = rep.entry("PM-003")
    assert any("no graph dataset given" in n for n in pm3.notes)
    assert pm3.recorded["state_type"] == "Multi-state" and pm3.recorded["time"] == "Continuous"
    # D22-calibratable entries come first
    ranks = [e.id for e in rep.compatible()]
    assert set(ranks[:4]) == {"PM-003", "PM-005", "km-sir", "km-seir"}
    # every entry has either reasons (compatible) or the first failing rule
    for e in rep.entries:
        assert (e.compatible and e.reasons) or (not e.compatible and e.failed_rule[:2] in ("R1", "R2", "R3", "R4"))
    assert len(rep.rules) == len(RULES) == 4
    assert "not evidence of fit" in rep.note


def test_usde_compatibility_a_table_without_time_is_not_compatible() -> None:
    frame = _sir_counts().drop(columns="t")
    rep = _report(frame, time_column=None)
    assert rep.data.time_column is None
    for eid in ("PM-003", "km-sir"):
        e = rep.entry(eid)
        assert not e.compatible
        assert e.failed_rule.startswith("R1 time: the data have no time column")
    assert not rep.compatible() or all(e.kind == "candidate" for e in rep.compatible())


def test_usde_compatibility_values_substrates_and_static_models() -> None:
    frame = _sir_counts().astype({"cases": float})
    frame["cases"] = frame["cases"] - 20.0  # negative values
    rep = _report(frame)
    e = rep.entry("PM-003")
    assert not e.compatible and e.failed_rule.startswith("R3 values")
    # a continuous-state model without a network (Bass diffusion) accepts real values
    assert rep.entry("PM-024").compatible
    # a static model has no trajectory; a multilayer-only model needs a substrate USDE cannot read
    rep2 = _report(_sir_counts())
    assert rep2.entry("PM-073").failed_rule.startswith("R1 time: the model has no time evolution")
    assert rep2.entry("PM-080").failed_rule.startswith("R4 substrate")
    # a graph dataset makes R4 "available"
    rep3 = _report(_sir_counts(), graph_available=True)
    assert any("graph dataset is available" in r for r in rep3.entry("PM-003").reasons)


def test_usde_compatibility_candidates() -> None:
    ode = CandidateModel(id="cand-ode-sir", kind="ode", states=["S", "I"],
                         equations={"S": to_dict(parse("-b*S*I", variables={"S", "I", "b"})),
                                    "I": to_dict(parse("b*S*I - g*I", variables={"S", "I", "b", "g"}))},
                         parameters=[CandidateParameter(name="b", value=0.5), CandidateParameter(name="g", value=0.2)])
    alg = CandidateModel(id="cand-alg", kind="algebraic", states=["y"], inputs=["x"],
                         equations={"y": to_dict(parse("a*x", variables={"x", "a"}))},
                         parameters=[CandidateParameter(name="a", value=1.0)])
    rep = _report(_sir_counts(), candidates=[ode, alg])
    assert rep.entry("cand-ode-sir").compatible and rep.entry("cand-ode-sir").calibratable
    assert rep.entry("cand-alg").failed_rule.startswith("R1 time: an algebraic candidate")


def test_usde_compatibility_never_changes_the_registry() -> None:
    import unde
    from unde.models.catalogue import SPECS

    reg = unde.load_registry()
    before = [r.model_dump() for r in reg.models]
    specs_before = [s.model_dump() for s in SPECS]
    _report(_sir_counts(), registry=reg)
    assert [r.model_dump() for r in reg.models] == before
    assert [s.model_dump() for s in SPECS] == specs_before
    assert [r.model_dump() for r in unde.load_registry().models] == before


def test_usde_compatibility_engine(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path / "datasets")
    buf = io.StringIO()
    _sir_counts().to_csv(buf, index=False)
    store.import_bytes(buf.getvalue().encode(), "sir.csv", dataset_id="sir-counts", reader=ReaderConfig(time_column="t"))
    CandidateStore(tmp_path).save(CandidateModel(
        id="cand-ode-x", kind="ode", states=["x"], equations={"x": to_dict(parse("-k*x", variables={"x", "k"}))},
        parameters=[CandidateParameter(name="k", value=1.0)]))
    data = store.load("sir-counts")
    cfg = DiscoveryConfiguration(engine_id="D21", dataset=DatasetRef(dataset_id="sir-counts"),
                                 objective=DiscoveryObjective(task="compatibility"),
                                 options={"data_root": str(tmp_path)})
    eng = get_engine("D21")
    assert isinstance(eng, CompatibilityEngine)
    assert spec("D21").status == "implemented"
    assert eng.check_compatibility(data, cfg).compatible
    res = eng.run(data, cfg, RunContext())
    assert res.candidates and all(c.evidence_status == "candidate" for c in res.candidates)
    assert res.recommended_id is None
    ids = [e["id"] for e in sorted((e for e in res.details["report"]["entries"] if e["compatible"]),
                                   key=lambda e: e["rank"])]
    assert ids[:2] == ["PM-003", "PM-005"]
    assert "cand-ode-x" in ids
    assert res.candidates[0].infix.startswith("PM-003")
    assert any(w.code == "filter-not-fit" for w in res.warnings)
    bad = cfg.model_copy(update={"objective": DiscoveryObjective(task="dynamics")})
    assert not eng.check_compatibility(data, bad).compatible
    with pytest.raises(ValueError):
        eng.run(data, bad, RunContext())


def test_usde_compatibility_fitted_graph_stands_in_for_an_observed_graph(tmp_path: Path) -> None:
    rep = _report(_sir_counts(), fitted_graph="cand-fitted")
    pm3 = rep.entry("PM-003")
    assert pm3.compatible
    assert any("fitted graph from candidate cand-fitted (a generator fit, not the observed network)" in r
               for r in pm3.reasons)
    assert any("network fitted:cand-fitted" in n for n in pm3.notes)
    assert not any("no graph dataset given" in n for n in pm3.notes)
    assert any("D24 gives a posterior" in n for n in pm3.notes)
    assert rep.data.fitted_graph == "cand-fitted" and not rep.data.graph_available
    # an observed graph wins over a fitted one
    both = _report(_sir_counts(), graph_available=True, fitted_graph="cand-fitted").entry("PM-003")
    assert any("a graph dataset is available" in r for r in both.reasons)
    # the engine option
    store = DatasetStore(tmp_path / "datasets")
    buf = io.StringIO()
    _sir_counts().to_csv(buf, index=False)
    store.import_bytes(buf.getvalue().encode(), "sir.csv", dataset_id="sir-counts", reader=ReaderConfig(time_column="t"))
    cs = CandidateStore(tmp_path)
    cs.save(CandidateModel(id="cand-fitted", kind="graph-generator", states=[],
                           generator_spec={"generator": "barabasi_albert", "args": {"n": 200, "m": 3}, "seed": 1}))
    cs.save(CandidateModel(id="cand-ode-y", kind="ode", states=["x"],
                           equations={"x": to_dict(parse("-k*x", variables={"x", "k"}))},
                           parameters=[CandidateParameter(name="k", value=1.0)]))
    cfg = DiscoveryConfiguration(engine_id="D21", dataset=DatasetRef(dataset_id="sir-counts"),
                                 objective=DiscoveryObjective(task="compatibility"),
                                 options={"data_root": str(tmp_path), "graph_candidate": "cand-fitted"})
    res = CompatibilityEngine().run(store.load("sir-counts"), cfg, RunContext())
    assert "fitted-graph" in {w.code for w in res.warnings}
    pm3_d = next(e for e in res.details["report"]["entries"] if e["id"] == "PM-003")
    assert any("fitted graph from candidate cand-fitted" in r for r in pm3_d["reasons"])
    with pytest.raises(ValueError, match="graph-generator"):
        CompatibilityEngine().run(store.load("sir-counts"),
                                  cfg.model_copy(update={"options": {"data_root": str(tmp_path),
                                                                     "graph_candidate": "cand-ode-y"}}), RunContext())
