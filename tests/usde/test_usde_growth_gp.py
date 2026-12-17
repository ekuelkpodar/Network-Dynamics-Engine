"""Genetic programming of growth rules (WP-S5, D-25)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from usde.discovery.base import Cancelled, RunContext
from usde.expressions import Binary, Const, Var
from usde.structure.growth import GrowthRule, simulate
from usde.structure.growth_gp import (
    Evaluated,
    GPSettings,
    _front,
    _get,
    _paths,
    _replace,
    graph_stats,
    search,
    stat_distances,
    tree_key,
)
from usde.structure.growth_select import classify, probe_states

SMALL = GPSettings(population=30, generations=6, patience=3, realisations=2)


@pytest.fixture(scope="module")
def pa_graph():  # type: ignore[no-untyped-def]
    return simulate(GrowthRule("growth", Var("deg"), 150, 2), 123)


def test_usde_growth_gp_stats_and_distances(pa_graph) -> None:  # type: ignore[no-untyped-def]
    s = graph_stats(pa_graph, 0)
    assert set(s) == {"degree", "clustering", "distance", "neighbour_degree"}
    assert s["degree"].size == 150 and s["degree"].sum() == 2 * pa_graph.n_edges
    assert all(v == 0.0 for v in stat_distances(s, s).values())
    other = graph_stats(simulate(GrowthRule("edge", Const(1.0), 150, pa_graph.n_edges), 1), 0)
    d = stat_distances(s, other)
    assert d["degree"] > 0.1 and all(math.isfinite(v) for v in d.values())


def test_usde_growth_gp_tree_tools() -> None:
    e = Binary("add", Var("deg"), Binary("mul", Const(2.0), Var("age")))
    assert tree_key(e) == tree_key(Binary("add", Binary("mul", Var("age"), Const(2.0)), Var("deg")))
    assert tree_key(e) != tree_key(Binary("add", Var("deg"), Binary("mul", Const(3.0), Var("age"))))
    paths = _paths(e)
    assert len(paths) == 5 and _get(e, (1, 1)) == Var("age")
    assert _replace(e, (1,), Var("dist")) == Binary("add", Var("deg"), Var("dist"))
    ev = [Evaluated(Var("deg"), 0.5, {}, 1), Evaluated(e, 0.4, {}, 5), Evaluated(e, 0.6, {}, 3),
          Evaluated(Const(1.0), math.inf, {}, 1)]
    assert [x.size for x in _front(ev)] == [1, 5]


def test_usde_growth_gp_finds_preferential_attachment_on_a_small_graph(pa_graph) -> None:  # type: ignore[no-untyped-def]
    res = search(pa_graph, "growth", settings=SMALL, seed=0)
    assert res.size == 2 and res.n == 150 and res.n_simulations == 2 * res.n_evaluations
    assert res.best.fitness <= res.lowest.fitness * 1.02 and res.best.size <= res.lowest.size
    assert res.best in res.near and res.history == sorted(res.history, reverse=True)
    c = classify(res.rule(), probe_states(res.rule(), 0))
    assert c["form"] in ("linear preferential attachment", "power preferential attachment"), c
    # the same seed gives the same search, in one process or in two
    again = search(pa_graph, "growth", settings=SMALL, seed=0)
    assert tree_key(again.best.tree) == tree_key(res.best.tree) and again.history == res.history


def test_usde_growth_gp_jobs_do_not_change_the_result(pa_graph) -> None:  # type: ignore[no-untyped-def]
    s = GPSettings(population=16, generations=2, patience=2, realisations=1)
    one = search(pa_graph, "edge", settings=s, seed=3, jobs=1)
    two = search(pa_graph, "edge", settings=s, seed=3, jobs=2)
    assert tree_key(one.best.tree) == tree_key(two.best.tree) and one.history == two.history
    assert one.n_evaluations == two.n_evaluations


def test_usde_growth_gp_variables_cancellation_and_refusals(pa_graph) -> None:  # type: ignore[no-untyped-def]
    res = search(pa_graph, "growth", settings=GPSettings(population=12, generations=2, variables=("age",)), seed=1)
    assert all(v in ("age",) for v in res.settings["variables"])
    from usde.expressions import variables

    assert variables(res.best.tree) <= {"age"}
    with pytest.raises(ValueError, match="none of the chosen variables"):
        search(pa_graph, "edge", settings=GPSettings(variables=("age",)), seed=1)
    with pytest.raises(ValueError, match="unknown growth process"):
        search(pa_graph, "copy", seed=1)
    with pytest.raises(Cancelled):
        search(pa_graph, "growth", settings=SMALL, seed=0, ctx=RunContext(cancelled=lambda: True))
    assert np.isfinite(res.best.fitness)
