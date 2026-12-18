"""Verification of PM-562, Lipton and Snyder's take-grant protection system
(Yale Research Report #72, 1976; J. ACM 24, 455-464, 1977)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from unde import simulate
from unde.analytic_take_grant import (
    tg_call,
    tg_can,
    tg_can_by_rules,
    tg_closure,
    tg_connected,
    tg_create,
    tg_grant,
    tg_remove,
    tg_take,
)
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-562")
LABELS = ["r", "w", "c", "rw", "rc", "wc", "rwc"]


def _random_graph(rng: random.Random) -> tuple[int, dict[tuple[int, int], str]]:
    n = rng.randint(2, 7)
    arcs: dict[tuple[int, int], str] = {}
    for _ in range(rng.randint(1, 8)):
        u, v = rng.sample(range(n), 2)
        arcs[(u, v)] = rng.choice(LABELS)
    return n, arcs


def test_rules_of_section_one() -> None:
    """Take, grant, create, call and remove as defined on pp. 3-5, with the
    conditions each needs."""
    x, y, z = 0, 1, 2
    g = {(x, y): "r", (y, z): "wc"}
    assert tg_take(g, x, y, z, "w")[(x, z)] == "w"
    with pytest.raises(ValueError):
        tg_take({(x, y): "w", (y, z): "r"}, x, y, z, "r")  # take needs r on x -> y
    g = {(x, y): "w", (x, z): "rc"}
    assert tg_grant(g, x, y, z, "rc")[(y, z)] == "rc"
    with pytest.raises(ValueError):
        tg_grant({(x, y): "r", (x, z): "r"}, x, y, z, "r")  # grant needs w on x -> y
    n, g = tg_create(3, {}, x)
    assert n == 4 and g[(x, 3)] == "rwc"
    # x calls program z with parameters y: the process N reads z and holds alpha over y
    n, g = tg_call(3, {(x, z): "c", (x, y): "rw"}, x, y, z, "w")
    assert n == 4 and g[(3, y)] == "w" and g[(3, z)] == "r"
    with pytest.raises(ValueError):
        tg_call(3, {(x, z): "r", (x, y): "rw"}, x, y, z, "w")
    assert tg_remove({(x, y): "rw"}, x, y, "r") == {(x, y): "w"}
    assert tg_remove({(x, y): "r"}, x, y, "r") == {}
    with pytest.raises(ValueError):
        tg_take({(x, y): "r", (y, x): "r"}, x, y, x, "r")  # the vertices must be distinct


def test_example_needs_create() -> None:
    """pp. 6-7: x -r-> z and x -r-> y.  Without create, y cannot r z; with
    it, y creates N, x takes rwc over N, x grants N r over z, and y takes it."""
    x, y, z = 0, 1, 2
    g = {(x, z): "r", (x, y): "r"}
    assert not tg_can_by_rules(3, g, y, z, "r", create=False)
    n, g1 = tg_create(3, g, y)
    nn = n - 1
    g2 = tg_take(g1, x, y, nn, "rwc")
    g3 = tg_grant(g2, x, nn, z, "r")
    g4 = tg_take(g3, y, nn, z, "r")
    assert "r" in g4[(y, z)]
    assert tg_can_by_rules(3, g, y, z, "r") and tg_can(3, g, y, z, "r")
    # the closure takes four rounds: create, take, grant, take
    _, final, hist = tg_closure(3, g)
    assert "r" in final[(y, z)] and len(hist) >= 5


def test_lemma_two_call_gives_read() -> None:
    """Lemma 2 (p. 10): x -c-> y implies x can r y, by x create, x call,
    N2 grant, x take; and the condition {r, c} meets B for alpha = r."""
    x, y = 0, 1
    g = {(x, y): "c"}
    n, g = tg_create(2, g, x)
    n1 = n - 1
    n, g = tg_call(n, g, x, n1, y, "rwc")
    n2 = n - 1
    assert g[(n2, y)] == "r" and g[(n2, n1)] == "rwc"
    g = tg_grant(g, n2, n1, y, "r")
    g = tg_take(g, x, n1, y, "r")
    assert g[(x, y)] == "rc"
    assert tg_can(2, {(x, y): "c"}, x, y, "r") and tg_can_by_rules(2, {(x, y): "c"}, x, y, "r")
    assert not tg_can(2, {(x, y): "c"}, x, y, "w")


def test_closure_agrees_with_the_theorem() -> None:
    """Lemma 1 (necessity) and the theorem (sufficiency): on 400 random
    protection graphs, the rule closure gives p right a over q for exactly
    the (p, q, a) that satisfy conditions 1 and 2."""
    total = positive = 0
    for trial in range(400):
        n, g = _random_graph(random.Random(trial))
        _, final, _ = tg_closure(n, g)
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                for a in "rwc":
                    want = tg_can(n, g, p, q, a)
                    assert (a in final.get((p, q), "")) == want, (trial, g, p, q, a)
                    total += 1
                    positive += want
    assert total > 10_000 and 0.2 < positive / total < 0.5
    # condition 1 fails across components; condition 2 fails without an enabling arc into q
    g = {(0, 1): "rwc", (2, 3): "rwc"}
    assert not tg_connected(4, g, 0, 3) and not tg_can(4, g, 0, 3, "r")
    assert not tg_can(3, {(0, 1): "w", (2, 1): "r"}, 0, 1, "c")
    assert tg_can(3, {(1, 0): "r", (2, 1): "w"}, 0, 1, "w")


def _graph(n: int, rng: np.random.Generator, m: int) -> StaticGraph:
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < m:
        u, v = (int(a) for a in rng.choice(n, 2, replace=False))
        pairs.add((min(u, v), max(u, v)))
    e = np.asarray(sorted(pairs), np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1])


def test_engine_ends_where_the_theorem_says() -> None:
    """The engine's end state among the given vertices equals the theorem's
    prediction, rights never shrink, and the run stops when a round adds nothing."""
    rng = np.random.default_rng(2)
    for seed in range(6):
        g = _graph(24, rng, 26)
        r = simulate(M, g, {"rho": 0.4}, seed=seed)
        s = r.scalars
        assert s["matches_theorem"], seed
        for a in "rwc":
            assert s[f"{a}_rights"] == s[f"{a}_rights_theorem"] >= s[f"{a}_rights_start"]
        assert s["created_vertices"] == 24
        assert r.stop_reason == "absorbed"
        reads = np.asarray(r.series["read rights"])
        assert np.all(np.diff(reads) >= 0)
    # the per-node counts add up to the totals
    assert int(r.node["can_read"].sum()) == s["r_rights"] == int(r.node["readable_by"].sum())


def test_take_and_grant_alone_fall_short() -> None:
    """Without create and call the rights reached are a subset of the
    theorem's, and usually a strict one (the point of the example of p. 6)."""
    rng = np.random.default_rng(5)
    short = 0
    for seed in range(6):
        g = _graph(24, rng, 26)
        r = simulate(M, g, {"rho": 0.4}, seed=seed, variant="take-grant")
        s = r.scalars
        assert s["created_vertices"] == 0 and s["processes"] == 0
        for a in "rwc":
            assert s[f"{a}_rights"] <= s[f"{a}_rights_theorem"]
        short += not s["matches_theorem"]
    assert short >= 5
