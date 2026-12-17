"""Verification of PM-417 Emperor's dilemma (false-enforcement rule of engine
E1).

Source: Centola, Willer, Macy, 'The Emperor's Dilemma: A Computational Model
of Self-Enforcing Norms', American Journal of Sociology 110, 1009-1040
(2005).  Compliance Eq. 1, enforcement Eq. 2, need for enforcement Eq. 3;
K = .125, disbelievers' convictions uniform on (0, .38], true believers
S = 1; 1,000 agents on a 40 x 25 torus with Moore neighbourhoods.
"""

from __future__ import annotations

import numpy as np

from unde import analytic, ensemble, simulate
from unde.substrates import complete, watts_strogatz
from unde.substrates.static import StaticGraph

W, H = 40, 25


def _moore(w: int = W, h: int = H) -> StaticGraph:
    src, dst = [], []
    for x in range(w):
        for y in range(h):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if (dx, dy) != (0, 0):
                        src.append(x * h + y)
                        dst.append(((x + dx) % w) * h + (y + dy) % h)
    return StaticGraph.from_edges(w * h, src, dst)


def _block(x0: int, y0: int, size: int) -> list[int]:
    return [x * H + y for x in range(x0, x0 + size) for y in range(y0, y0 + size)]


def _reference(g: StaticGraph, belief: np.ndarray, conviction: np.ndarray, steps: int,
               k: float = 0.125) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 1 to 3 applied to every agent at once, from C = B, E = 0."""
    comply = belief.copy()
    enforce = np.zeros_like(belief)
    for _ in range(steps):
        new = [analytic.enforcement_decision(int(belief[i]), float(conviction[i]), k,
                                             comply[g.indices[g.indptr[i]:g.indptr[i + 1]]].tolist(),
                                             enforce[g.indices[g.indptr[i]:g.indptr[i + 1]]].tolist())
               for i in range(g.n_nodes)]
        comply = np.array([c for c, _ in new])
        enforce = np.array([e for _, e in new])
    return comply, enforce


def test_synchronous_updates_follow_equations_1_to_3() -> None:
    g = _moore(16, 12)
    for seed, believers in ((1, [30, 31, 43]), (2, [5, 77, 100, 101, 112])):
        for steps in (1, 2, 4, 9):
            r = simulate("PM-417", g, initial=believers, seed=seed, max_steps=steps, variant="synchronous")
            b, s = r.node["belief"], r.node["conviction"]
            assert set(np.flatnonzero(b > 0).tolist()) == set(believers)
            assert np.all(s[b > 0] == 1.0) and np.all((s[b < 0] > 0) & (s[b < 0] <= 0.38))
            comply, enforce = _reference(g, b, s, int(r.scalars["steps"]))
            assert np.array_equal(comply, r.node["comply"]) and np.array_equal(enforce, r.node["enforce"])


def test_asynchronous_runs_end_at_a_fixed_point() -> None:
    """The source's default: agents decide one at a time in random order.  A run
    that ends has reached a state that no agent's decision changes."""
    g = _moore()
    for seed, init in ((1, _block(10, 10, 3)), (2, 20)):
        r = simulate("PM-417", g, initial=init, seed=seed, max_steps=500)
        assert r.stop_reason == "absorbed"
        b, s, c, e = (r.node[x] for x in ("belief", "conviction", "comply", "enforce"))
        for i in range(g.n_nodes):
            nb = g.indices[g.indptr[i]:g.indptr[i + 1]]
            assert analytic.enforcement_decision(int(b[i]), float(s[i]), 0.125, c[nb].tolist(),
                                                 e[nb].tolist()) == (c[i], e[i])
        # agents enforce only what they do themselves (n. 9)
        assert np.all((e == 0) | (e == c))


def test_clustered_believers_ignite_a_cascade_scattered_ones_do_not() -> None:
    """Experiment 1 and Fig. 1: on the 40 x 25 Moore torus, five randomly placed
    true believers mostly leave the disbelievers deviant, while a small cluster
    (here a 3 x 3 block, 0.9% of the population) usually sets off a cascade of
    near-universal false compliance; with many random believers (5%) a
    critical mass forms by chance.  Experiment 3: rewiring the lattice into a
    random network stops the clustered cascade."""
    g = _moore()
    few = ensemble("PM-417", g, n=100, seed=1, initial={"mode": "random", "count": 5}, max_steps=300)
    v = few.scalars["disbeliever_compliance"]
    assert np.median(v) < 0.05 and np.mean(v > 0.9) < 0.2  # chance adjacency: REGISTRY_ISSUES 26.B.8
    block = ensemble("PM-417", g, n=40, seed=2, initial=_block(10, 10, 3), max_steps=300)
    assert np.mean(block.scalars["disbeliever_compliance"] > 0.9) > 0.8
    many = ensemble("PM-417", g, n=20, seed=3, initial={"mode": "random", "count": 50}, max_steps=300)
    assert many.scalars["disbeliever_compliance"].mean() > 0.9
    rand = watts_strogatz(1000, 8, 1.0, seed=4)
    cut = ensemble("PM-417", rand, n=40, seed=2, initial=list(range(9)), max_steps=300)
    assert cut.scalars["disbeliever_compliance"].mean() < 0.1


def test_a_fully_connected_population_resists_a_few_believers() -> None:
    """Fig. 1, thin line: with global information five true believers sway
    almost nobody (only disbelievers with conviction below 5/999), about
    one-third believers trigger universal compliance, and beyond that the
    effect falls again (the U shape)."""
    g = complete(1000)
    def dis(count: int) -> float:
        return float(np.mean([simulate("PM-417", g, seed=s, initial=count, max_steps=300)
                              .scalars["disbeliever_compliance"] for s in range(3)]))
    low, third, high = dis(5), dis(333), dis(600)
    assert low < 0.05 and third > 0.95 and high < third


def test_threshold_shares_of_the_model_section() -> None:
    """With eight neighbours, net 2, 3, 4 more enforcing compliance than
    deviance make about one-third, two-thirds and just under 99% of
    disbelievers falsely enforce (K = .125, S uniform on (0, .38])."""
    for net, share in ((2, 1 / 3), (3, 2 / 3), (4, 0.99)):
        got = analytic.enforcement_threshold_share(net / 8, 0.38, 0.125)
        assert abs(got - share) < 0.01, (net, got)
    assert analytic.enforcement_threshold_share(4 / 8, 0.38, 0.125) < 1.0
    # a disbeliever with minimal conviction complies with net one enforcer of 8
    assert analytic.enforcement_decision(-1, 1e-6, 0.125, [-1] * 8, [1] + [0] * 7) == (1, 0)
    # the convictions the engine draws are uniform on (0, .38]
    r = simulate("PM-417", _moore(), initial=[0], seed=9, max_steps=1)
    s = r.node["conviction"][r.node["belief"] < 0]
    assert abs(s.mean() - 0.19) < 0.02 and s.max() <= 0.38 and s.min() > 0
