"""Explanations generated from specs, and the result store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import unde
from unde.cli import app
from unde.models.catalogue import SPECS
from unde.run.store import ResultStore
from unde.spec import Contact


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.id)
def test_every_model_explains_itself_from_its_rule(spec: unde.models.ModelSpec) -> None:  # type: ignore[name-defined]
    for variant in (None, *spec.variants):
        e = unde.explain(spec, variant=variant)
        text = str(e)
        assert spec.name in text and e.steps and e.watch
        rule = spec.rule_for(variant)
        # every parameter that the rule uses is named in the steps by its symbol
        used = {getattr(t, "rate", None) for t in getattr(rule, "transitions", ())}
        used |= {getattr(rule, k, None) for k in ("probability", "threshold_param", "rate", "restart")}
        # a rate written as a product names each of its factors
        for name in {part for full in used - {None} for part in str(full).split("*")}:
            assert spec.param(name).symbol in " ".join(e.steps), (spec.id, name)
        for t in getattr(rule, "transitions", ()):
            if isinstance(t, Contact):
                assert "neighbour" in " ".join(e.steps)
        assert len(e.parameters) == len(spec.params)


def test_threshold_statement_follows_the_parameters() -> None:
    g = unde.graphs.erdos_renyi(2000, 8, seed=1)
    below = unde.explain("SIR", g, beta=0.05).thresholds[0]
    above = unde.explain("SIR", g, beta=0.5).thresholds[0]
    assert "below" in below and "above" in above
    assert unde.explain("SIR", g).thresholds == []  # beta has no default


def test_store_roundtrip(tmp_path: Path) -> None:
    g = unde.graphs.ring(50)
    store = ResultStore(tmp_path / "r")
    assert store.list() == []
    ens = unde.ensemble("SIR", g, beta=1.0, n=20, seed=1)
    run = unde.simulate("SIR", g, beta=1.0, seed=1)
    a = store.save(ens, model_name="SIR", network="ring", n_nodes=50)
    b = store.save(run, name="one", model_name="SIR")
    assert {m["id"] for m in store.list()} == {a["id"], b["id"]}
    back = store.load(a["id"])
    assert isinstance(back, unde.EnsembleResult)
    assert np.array_equal(back.scalars["cascade_size"], ens.scalars["cascade_size"])
    one = store.load(b["id"])
    assert isinstance(one, unde.RunResult) and one.scalars["cascade_size"] == run.scalars["cascade_size"]
    assert store.rename(b["id"], "renamed")["name"] == "renamed"
    store.delete(a["id"])
    assert [m["id"] for m in store.list()] == [b["id"]]
    for bad in ("../x", "zzzzzzzzzzzz", a["id"]):
        with pytest.raises(KeyError):
            store.load(bad)


def test_cli_explain_tail_rare(tmp_path: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["explain", "SIR", "--graph", "erdos_renyi:n=500,mean_degree=6",
                            "-p", "beta=0.4", "--graph-seed", "1"])
    assert r.exit_code == 0, r.output
    assert "How it works" in r.output and "epidemic threshold" in r.output

    g = unde.graphs.erdos_renyi(500, 6, seed=1)
    unde.ensemble("SIR", g, beta=0.2, n=2000, seed=1).save(tmp_path / "ens")
    r = runner.invoke(app, ["tail", str(tmp_path / "ens"), "--boot", "20"])
    assert r.exit_code == 0, r.output
    assert "power-law tail: exponent" in r.output and "1-in-1,000 level" in r.output

    r = runner.invoke(app, ["rare", "SIS", "--graph", "complete:n=30", "-p", "beta=0.02", "-p", "mu=1",
                            "--target", "10", "-n", "200", "--repeats", "4"])
    assert r.exit_code == 0, r.output
    assert "probability:" in r.output
