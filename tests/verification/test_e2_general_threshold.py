"""PM-017, the general threshold model of Kempe, Kleinberg and Tardos (Sec. 4).

The engine runs the threshold form (one uniform threshold per node).  The
checks are independent of it: probabilities worked out by hand, the exact
distribution of the final active set computed with the source's equivalent
cascade form, the two special cases the source names (compared with the
catalogue's Linear Threshold and Independent Cascade models), and two
constructions from the source's proofs whose outcome is certain.

Tolerances of the simulated checks: a frequency or a mean must lie within 4
standard errors of its exact value (probability of a false alarm about
6e-5 per comparison), and a distribution over final sets must pass a
chi-square test at the 0.001 level; the seeds are fixed.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy import stats

import unde
from unde import analytic
from unde.engines import engine_for
from unde.run.config import StopSpec

MODEL = "PM-017"
FUNCTIONS = ("linear", "independent", "any-neighbour", "all-neighbours", "by-count")

# a directed network of six nodes with a cycle (1 -> 2 -> 3 -> 1), a node with three
# in-links (4) and a node at the end (5); the values into every node sum to at most 1
SRC = [0, 0, 1, 2, 3, 1, 2, 3, 4, 0]
DST = [1, 2, 2, 3, 1, 4, 4, 4, 5, 5]
VAL = [0.5, 0.3, 0.4, 0.6, 0.2, 0.3, 0.25, 0.35, 0.7, 0.2]
LEVEL = [0.0, 0.6, 0.5, 0.8, 0.4, 0.7]
TABLE = (0.0, 0.3, 0.8)


def final_sets(model: str, graph: Any, params: dict[str, Any], start: list[int], runs: int,
               first_seed: int = 0) -> dict[frozenset[int], int]:
    """How often each final active set occurs in ``runs`` runs of the engine."""
    spec = unde.models.get(model)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, graph, spec.resolve_params(params))
    init = unde.InitSpec(mode="nodes", nodes=start)
    seen: dict[frozenset[int], int] = {}
    for seed in range(first_seed, first_seed + runs):
        state = engine.initialise(compiled, init, seed)
        assert engine.advance(state, StopSpec()) == "absorbed"
        key = frozenset(np.flatnonzero(state.codes).tolist())
        seen[key] = seen.get(key, 0) + 1
    return seen


def assert_same_distribution(seen: dict[frozenset[int], int], exact: dict[frozenset[int], float],
                             runs: int) -> None:
    """Chi-square test of the observed final sets against exact probabilities
    (cells with an expected count below 5 are pooled); no set outside the
    exact support may occur."""
    assert math.isclose(sum(exact.values()), 1.0, abs_tol=1e-12)
    assert set(seen) <= {s for s, p in exact.items() if p > 0.0}, "a final set that cannot occur"
    keys = sorted(exact, key=lambda s: -exact[s])
    expected = np.array([exact[k] * runs for k in keys])
    observed = np.array([seen.get(k, 0) for k in keys], float)
    big = expected >= 5.0
    if not big.all():
        expected = np.append(expected[big], expected[~big].sum())
        observed = np.append(observed[big], observed[~big].sum())
    if len(keys) == 1:  # nothing is random: every run must end in the one possible set
        assert seen == {keys[0]: runs}
        return
    assert expected.size >= 2
    assert stats.chisquare(observed, expected).pvalue > 1e-3


def frequency_ok(hits: int, runs: int, p: float) -> bool:
    if p in (0.0, 1.0):
        return hits == round(p * runs)
    return abs(hits / runs - p) <= 4.0 * math.sqrt(p * (1.0 - p) / runs)


def network() -> Any:
    return unde.StaticGraph.from_edges(6, SRC, DST, VAL, directed=True)


def params(function: str) -> dict[str, Any]:
    return {"threshold_function": function, "weights": "edge-weights", "level": LEVEL,
            "levels": list(TABLE)}


def test_one_node_with_two_active_neighbours_follows_each_function() -> None:
    """Node 2 has the in-neighbours 0 (link value 0.3) and 1 (0.4).  With the
    threshold uniform on [0, 1] it becomes active with probability f(S):
    by hand, for S = {0, 1} and S = {0}."""
    g = unde.StaticGraph.from_edges(3, [0, 1], [2, 2], [0.3, 0.4], directed=True)
    runs = 20_000
    by_hand = {  # function: (both neighbours active, only node 0 active)
        "linear": (0.3 + 0.4, 0.3),
        "independent": (1.0 - 0.7 * 0.6, 0.3),
        "any-neighbour": (0.25, 0.25),
        "all-neighbours": (1.0, 0.0),
        "by-count": (0.9, 0.2),
    }
    for function, (both, one) in by_hand.items():
        p = {"threshold_function": function, "weights": "edge-weights", "level": 0.25,
             "levels": [0.0, 0.2, 0.9]}
        for start, prob in (([0, 1], both), ([0], one)):
            seen = final_sets(MODEL, g, p, start, runs)
            hits = sum(k for s, k in seen.items() if 2 in s)
            assert frequency_ok(hits, runs, prob), (function, start, hits / runs, prob)


@pytest.mark.parametrize("function", FUNCTIONS)
def test_final_sets_match_the_exact_cascade_form(function: str) -> None:
    """The whole distribution of the final active set on the six-node network
    equals the one computed with the source's cascade form, in which one more
    active neighbour u succeeds with (f(S + u) - f(S)) / (1 - f(S))."""
    runs = 40_000
    for start in ([0], [0, 3]):
        exact = analytic.general_threshold_distribution(6, SRC, DST, VAL, function, start,
                                                        level=LEVEL, levels=TABLE)
        seen = final_sets(MODEL, network(), params(function), start, runs)
        assert_same_distribution(seen, exact, runs)
        mean = sum(len(s) * k for s, k in seen.items()) / runs
        var = sum(len(s) ** 2 * p for s, p in exact.items()) - analytic.expected_spread(exact) ** 2
        assert abs(mean - analytic.expected_spread(exact)) <= 4.0 * math.sqrt(var / runs) + 1e-12


def test_linear_function_is_the_linear_threshold_model() -> None:
    """Sec. 4: 'the Linear Threshold Model is the special case in which each
    threshold function has the form f_v(S) = sum of b_{v,u}'.  The mean
    cascade size equals that of the catalogue's Linear Threshold model
    (PM-019, a different kernel), with weights 1/in-degree and with link
    weights."""
    init = unde.InitSpec(mode="random", count=5)
    g = unde.graphs.directed_random(300, 4.0, seed=11)
    # the same links with weights that sum to 0.9 into every node
    weighted = unde.StaticGraph.from_edges(
        300, np.repeat(np.arange(300), np.diff(g.indptr)), g.indices,
        0.9 / np.asarray(g.in_degree, float)[g.indices], directed=True)
    for graph, ours, theirs in ((g, {}, {}),
                                (weighted, {"weights": "edge-weights"}, {"weights": "edge-weight"})):
        a = unde.ensemble(MODEL, graph, {"threshold_function": "linear", **ours}, n=3000, seed=1,
                          initial=init).scalars["cascade_size"]
        b = unde.ensemble("PM-019", graph, theirs, n=20_000, seed=2, initial=init).scalars["cascade_size"]
        se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
        assert abs(a.mean() - b.mean()) <= 4.0 * se, (a.mean(), b.mean(), se)
        assert a.mean() > 5.5  # the cascades are not trivial


def test_independent_function_is_the_independent_cascade_model() -> None:
    """Sec. 4: a cascade model with constant success probabilities p_{u,v}
    has the threshold function f_v(S) = 1 - prod (1 - p_{u,v}).  The mean
    cascade size equals that of the catalogue's Independent Cascade model
    (PM-015, a different kernel that tosses a coin per attempt)."""
    init = unde.InitSpec(mode="random", count=5)
    g = unde.graphs.directed_random(300, 4.0, seed=12)
    for p in (0.1, 0.3):
        a = unde.ensemble(MODEL, g, {"threshold_function": "independent", "weights": "uniform", "p": p},
                          n=3000, seed=3, initial=init).scalars["cascade_size"]
        b = unde.ensemble("PM-015", g, {"p": p}, n=20_000, seed=4, initial=init).scalars["cascade_size"]
        se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
        assert abs(a.mean() - b.mean()) <= 4.0 * se, (p, a.mean(), b.mean(), se)
        assert a.mean() > 5.5


def test_set_cover_instance_of_theorem_2_4() -> None:
    """Proof of Theorem 2.4: a node per set, a node per element, a link with
    probability 1 from a set to each of its elements.  Activation is then
    deterministic: k set nodes activate exactly the elements they cover, and
    reach n + k active nodes if and only if they are a cover."""
    sets = [{0, 1, 2}, {2, 3}, {3, 4, 5}, {0, 5}, {1, 4}]
    n_elements, m = 6, len(sets)
    src = [i for i, s in enumerate(sets) for _ in s]
    dst = [m + u for s in sets for u in sorted(s)]
    g = unde.StaticGraph.from_edges(m + n_elements, src, dst, directed=True)
    for function, extra in (("independent", {"weights": "uniform", "p": 1.0}), ("any-neighbour", {"level": 1.0})):
        for chosen in ([0, 2], [0, 1], [1, 3, 4], [3, 4]):
            covered = set().union(*(sets[i] for i in chosen))
            for seed in range(5):
                r = unde.simulate(MODEL, g, {"threshold_function": function, **extra}, seed=seed,
                                  initial=unde.InitSpec(mode="nodes", nodes=chosen))
                assert r.scalars["cascade_size"] == len(chosen) + len(covered)
                assert (r.scalars["cascade_size"] == n_elements + len(chosen)) == (len(covered) == n_elements)
                assert r.scalars["duration"] == 1 and r.stop_reason == "absorbed"


def test_instance_of_theorem_4_1_is_not_submodular() -> None:
    """The proof of Theorem 4.1 uses nodes that become 'active only when all
    of' their neighbours are: with such nodes the influence is not
    submodular.  Smallest case: a and b both point to x, x points to three
    further nodes.  Nothing is random.  With 'all-neighbours', σ({a}) =
    σ({b}) = 1 and σ({a, b}) = 6: adding b to {a} gains 5, adding b to the
    empty set gains 1.  With the table (0, 0, 1), which asks for two active
    neighbours, x follows a and b but the three nodes behind x have only one
    in-neighbour and stay inactive: σ({a, b}) = 3, a gain of 2 against 1."""
    g = unde.StaticGraph.from_edges(6, [0, 1, 2, 2, 2], [2, 2, 3, 4, 5], directed=True)
    for function, together in (("all-neighbours", 6), ("by-count", 3)):  # by-count: the default table
        size = {}
        for start in ([0], [1], [0, 1]):
            got = {unde.simulate(MODEL, g, {"threshold_function": function}, seed=s,
                                 initial=unde.InitSpec(mode="nodes", nodes=start)).scalars["cascade_size"]
                   for s in range(10)}
            assert len(got) == 1
            size[tuple(start)] = got.pop()
        assert size == {(0,): 1, (1,): 1, (0, 1): together}
        assert size[0, 1] - size[0,] > size[1,] - 0  # the gain of b grows with the set it joins
        exact = analytic.general_threshold_distribution(6, [0, 1, 2, 2, 2], [2, 2, 3, 4, 5], 1.0,
                                                        function, [0, 1], levels=(0.0, 0.0, 1.0))
        assert exact == {frozenset(range(together)): 1.0}


def test_conversions_between_threshold_and_cascade_form() -> None:
    """Sec. 4: p_v(u, S) = (f(S + u) - f(S)) / (1 - f(S)) and, back,
    f(S) = 1 - prod (1 - p_v(u_i, S_{i-1})) whatever the order of the u_i.
    For the linear function the first is b_u / (1 - sum of b over S) (the
    expression in the proof of Claim 2.6); for the independent function it
    is the constant p_u (the Independent Cascade Model)."""
    values = [0.2, 0.35, 0.15, 0.25]
    for function in ("linear", "independent", "by-count", "any-neighbour"):
        def f(members: tuple[int, ...], function: str = function) -> float:
            return analytic.threshold_function_value(function, [values[i] for i in members], 4,
                                                     level=0.4, levels=(0.0, 0.1, 0.5, 0.6, 1.0))
        for order in ((0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 1, 0)):
            steps = []
            for i in range(4):
                before, after = f(order[:i]), f(order[:i + 1])
                if before < 1.0:
                    steps.append(analytic.general_cascade_probability(before, after))
                    if function == "linear":
                        assert steps[-1] == pytest.approx(values[order[i]] / (1.0 - sum(values[j] for j in order[:i])))
                    if function == "independent":
                        assert steps[-1] == pytest.approx(values[order[i]])
            assert analytic.threshold_from_cascade(steps) == pytest.approx(f(order))
    assert f(()) == 0.0
    with pytest.raises(ValueError, match="already active"):
        analytic.general_cascade_probability(1.0, 1.0)
