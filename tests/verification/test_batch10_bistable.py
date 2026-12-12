"""Verification of three models:

* PM-316 collective-attention competition, against Lorenz-Spreen, Mønsted, Hövel, Lehmann (2019);
* PM-278 metabolic flux cascade, against Smart, Amaral, Ottino (2008);
* PM-291 self-organized bistability, against di Santo, Burioni, Vezzani, Muñoz (2016).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import simpson, solve_ivp

from unde import analytic, simulate
from unde.engines.e1_bistable import sample_linear
from unde.engines.rng import seed_state
from unde.substrates.generators import reaction_network
from unde.substrates.static import StaticGraph


# ---------------------------------------------------------------- PM-316
def _one_topic(rp: float, rc: float, k: float, t_peak: float, t_end: float, **extra: float):  # type: ignore[no-untyped-def]
    """A single topic with infinite memory, started on the solution of Eqs. 11-12 at time 0."""
    volume, memory = analytic.attention_single_topic(0.0, rp, rc, k, t_peak)
    return simulate("PM-316", params={"topics": 1, "production_rate": rp, "consumption_rate": rc,
                                      "capacity": k, "memory_decay": 0.0, "transient": 0.0, **extra},
                    initial={"mode": "values", "values": [float(volume), float(memory)]}, max_time=t_end)


def test_single_topic_follows_eqs_11_and_12() -> None:
    """Methods, Eqs. 11-12: the closed-form rise and fall of an isolated topic
    with an audience that never forgets."""
    rp, rc, k, t_peak = 3.0, 2.0, 1.5, 1.2
    run = _one_topic(rp, rc, k, t_peak, 4.0)
    volume, memory = analytic.attention_single_topic(run.t, rp, rc, k, t_peak)
    np.testing.assert_allclose(run.series["largest_volume"], volume, rtol=1e-8)
    np.testing.assert_allclose(run.series["mean_memory"], memory, rtol=1e-8)
    # the memory ends at twice its value at the peak (the condition under Eq. 10)
    assert float(analytic.attention_single_topic(1e3, rp, rc, k, t_peak)[1]) == pytest.approx(2 * k / rc)
    assert float(analytic.attention_single_topic(t_peak, rp, rc, k, t_peak)[1]) == pytest.approx(k / rc)


@pytest.mark.parametrize("r", [9.0, 10.0, 11.0, 12.0])
def test_single_topic_peak_height_depends_on_the_ratio_of_the_rates(r: float) -> None:
    """'The peak heights stay stable but are reached more rapidly': with
    r_c = r_p = r the largest volume is K / 2 for every r of the source's list.
    (Eq. 13 prints 2 K r_p / r_c; Eq. 12 gives a quarter of that, and so does
    the differential equation.)"""
    k = 1.0
    run = _one_topic(r, r, k, 1.0, 2.0)
    assert run.scalars["n_peaks"] == 1
    assert run.scalars["largest_peak_height"] == pytest.approx(k / 2.0, rel=2e-3)
    assert analytic.attention_peak_height(r, r, k) == pytest.approx(k / 2.0)
    assert run.events["peak_time"][0] == pytest.approx(1.0, abs=0.02)
    # twice the production rate at the same consumption rate: twice the height
    double = _one_topic(2 * r, r, k, 0.5, 1.0)
    assert double.scalars["largest_peak_height"] == pytest.approx(k, rel=2e-3)
    # the time the volume spends above half its height shrinks as 1 / r
    above = run.t[run.series["largest_volume"] > k / 4.0]
    assert above[-1] - above[0] == pytest.approx(2 * math.log(3 + 2 * math.sqrt(2)) / r, abs=0.03)


def test_attention_matches_the_delay_form_of_eq_1() -> None:
    """Eq. 1 is written with the memory as an integral over the topic's past.
    (a) A second implementation of Eqs. 2-3 in the volumes themselves agrees
    with the engine; (b) the recorded memory of a single topic equals the
    integral of Eq. 1 over the recorded volume."""
    n, rp, rc, alpha, c, k = 6, 2.0, 1.5, 0.3, 0.4, 1.2
    rng = np.random.default_rng(5)
    start = rng.random(n) * 0.5 + 0.05
    params = {"topics": n, "production_rate": rp, "consumption_rate": rc, "memory_decay": alpha,
              "competition": c, "capacity": k, "transient": 0.0}
    run = simulate("PM-316", params=params, initial={"mode": "values", "values": start.tolist()},
                   max_time=12.0)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        volume, memory = y[:n], y[n:]
        others = np.array([volume.sum() - volume[i] for i in range(n)])
        return np.concatenate([rp * volume * (1 - rc / k * memory - c * others), volume - alpha * memory])

    sol = solve_ivp(rhs, (0.0, 12.0), np.concatenate([start, start]), method="LSODA", rtol=1e-11,
                    atol=1e-13, t_eval=run.t)
    np.testing.assert_allclose(run.series["total_volume"], sol.y[:n].sum(axis=0), rtol=1e-7)
    np.testing.assert_allclose(run.series["largest_volume"], sol.y[:n].max(axis=0), rtol=1e-7)
    np.testing.assert_allclose(run.events["volume"], sol.y[:n, -1], rtol=1e-7)
    np.testing.assert_allclose(run.events["memory"], sol.y[n:, -1], rtol=1e-7)

    # (b) one topic: Y(t) = e^(-alpha t) Y(0) + integral_0^t e^(-alpha (t - t')) L(t') dt'
    one = simulate("PM-316", params={**params, "topics": 1},
                   initial={"mode": "values", "values": [0.2, 0.7]}, max_time=10.0)
    t, volume = one.t, one.series["largest_volume"]
    for stop in (40, 120, 200):
        integral = simpson(np.exp(-alpha * (t[stop] - t[:stop + 1])) * volume[:stop + 1], x=t[:stop + 1])
        assert one.series["mean_memory"][stop] == pytest.approx(
            math.exp(-alpha * t[stop]) * 0.7 + integral, rel=2e-5)


def test_attention_equal_state_and_no_memory_limit() -> None:
    """Two limits read off Eq. 1: identical topics at the volume where the
    growth factor vanishes do not move; and with a memory that fades at once
    (Eq. 14) an isolated topic grows exponentially at rate r_p."""
    n, rc, alpha, c, k = 7, 3.0, 0.2, 0.9, 1.3
    level = analytic.attention_equal_state(n, rc, alpha, c, k)
    assert 1 - rc / k * level / alpha - c * (n - 1) * level == pytest.approx(0.0, abs=1e-14)
    still = simulate("PM-316", params={"topics": n, "production_rate": 2.0, "consumption_rate": rc,
                                       "memory_decay": alpha, "competition": c, "capacity": k},
                     initial={"mode": "values", "values": [level] * n + [level / alpha] * n}, max_time=1.0)
    np.testing.assert_allclose(still.series["total_volume"], n * level, rtol=1e-10)

    rp, fade, small = 1.5, 2.0e4, 1e-4
    free = simulate("PM-316", params={"topics": 1, "production_rate": rp, "consumption_rate": 1.0,
                                      "memory_decay": fade},
                    initial={"mode": "values", "values": [small, small / fade]}, max_time=2.0)
    np.testing.assert_allclose(free.series["largest_volume"], small * np.exp(rp * free.t), rtol=1e-6)


def test_attention_runs_differ_only_by_their_start() -> None:
    a = simulate("PM-316", params={"topics": 40, "transient": 2.0}, max_time=6.0, seed=3)
    b = simulate("PM-316", params={"topics": 40, "transient": 2.0}, max_time=6.0, seed=3)
    other = simulate("PM-316", params={"topics": 40, "transient": 2.0}, max_time=6.0, seed=4)
    np.testing.assert_array_equal(a.series["total_volume"], b.series["total_volume"])
    assert not np.allclose(a.series["total_volume"], other.series["total_volume"])
    assert 0 < a.series["largest_volume"][0] <= 1.0 and a.scalars["n_peaks"] > 0
    assert np.all(a.events["peak_time"] >= 2.0)


# ---------------------------------------------------------------- PM-278
def _set_cascade(n_met: int, halves: dict[int, tuple[set[int], set[int]]], partner: dict[int, int],
                 exempt: set[int], removed: set[int]) -> tuple[set[int], set[int]]:
    """The written algorithm with sets, one deletion at a time in arbitrary
    order.  ``halves``: reaction node -> (consumed, produced).  Returns the
    reaction nodes and the metabolites that are left."""
    alive = set(halves) - removed
    present = set(range(n_met))
    while True:
        for m in sorted(present - exempt):
            producers = [h for h in alive if m in halves[h][1]]
            consumers = [h for h in alive if m in halves[h][0]]
            if not producers or not consumers:
                present.discard(m)
                alive -= {h for h in alive if m in halves[h][0] | halves[h][1]}
                break
            fixed = [partner[h] for group in (producers, consumers) if len(group) == 1
                     for h in group if partner.get(h, -1) in alive]
            if fixed:
                alive.discard(fixed[0])
                break
        else:
            return alive, present


def _as_sets(graph: StaticGraph, n_met: int, pairs: bool) -> tuple[dict[int, tuple[set[int], set[int]]],
                                                                  dict[int, int], set[int]]:
    halves = {r: ({int(m) for m in graph.in_indices[graph.in_indptr[r]:graph.in_indptr[r + 1]]},
                  {int(m) for m in graph.indices[graph.indptr[r]:graph.indptr[r + 1]]})
              for r in range(n_met, graph.n_nodes)}
    partner: dict[int, int] = {}
    if pairs:
        for r, (used, made) in halves.items():
            for other in halves:
                if (other not in partner and r not in partner and other != r and used != made
                        and halves[other] == (made, used)):
                    partner[r], partner[other] = other, r
    exempt = {m for m in range(n_met)
              if not any(m in made for _, made in halves.values())
              or not any(m in used for used, _ in halves.values())}
    return halves, partner, exempt


@pytest.mark.parametrize(("seed", "reversible"), [(1, "mirror-pairs"), (2, "mirror-pairs"), (3, "none")])
def test_flux_cascade_matches_a_set_based_fixed_point(seed: int, reversible: str) -> None:
    """The engine (rounds, all metabolites at once) against the algorithm
    written with sets and applied one deletion at a time, for the removal of
    every reaction of a random network in turn."""
    n_met = 40
    graph = reaction_network(n_met, 55, 0.4, seed=seed)
    halves, partner, exempt = _as_sets(graph, n_met, reversible == "mirror-pairs")
    exempt |= {0, 7}
    base_alive, base_present = _set_cascade(n_met, halves, partner, exempt, set())

    def reactions(nodes: set[int]) -> set[int]:
        return {min(h, partner.get(h, h)) for h in nodes}

    checked = 0
    for node in range(n_met, graph.n_nodes):
        if node not in base_alive and partner.get(node, -1) not in base_alive:
            with pytest.raises(ValueError, match="inoperative"):
                simulate("PM-278", graph, params={"metabolites": n_met, "reservoirs": [0, 7],
                                                  "reversible": reversible},
                         initial={"mode": "nodes", "nodes": [node]})
            continue
        gone = {node, partner.get(node, node)}
        alive, present = _set_cascade(n_met, halves, partner, exempt, gone | (set(halves) - base_alive))
        run = simulate("PM-278", graph, params={"metabolites": n_met, "reservoirs": [0, 7],
                                                "reversible": reversible},
                       initial={"mode": "nodes", "nodes": [node]})
        assert run.stop_reason == "absorbed"
        assert run.scalars["damage"] == len(reactions(base_alive)) - len(reactions(alive))
        assert run.scalars["metabolites_lost"] == len(base_present) - len(present)
        state = run.node["final_state"]
        assert {int(i) for i in np.flatnonzero(state[n_met:] == 0) + n_met} == alive
        assert {int(i) for i in np.flatnonzero(state[:n_met] == 0)} == present
        assert run.scalars["n_operative_reactions"] == len(reactions(base_alive))
        checked += 1
    assert checked > 30


def _fig_1() -> tuple[StaticGraph, int, dict[str, int]]:
    """The network of Fig. 1A of the source, read from the figure."""
    metabolites = "abcdefghijklmnopq"
    reactions = ["1", "2", "3", "4", "5", "6f", "6r", "7", "8", "9"]
    node = {name: i for i, name in enumerate([*metabolites, *reactions])}
    arcs = ["a 1", "b 1", "1 f", "c 2", "2 f", "2 g", "c 3", "d 3", "3 h", "e 4", "4 h", "4 l",
            "f 5", "g 5", "5 i", "5 j", "g 6f", "h 6f", "6f j", "6f k", "j 6r", "k 6r", "6r g", "6r h",
            "i 7", "7 m", "7 n", "7 o", "j 8", "8 n", "8 p", "k 9", "l 9", "9 q"]
    src, dst = zip(*(arc.split() for arc in arcs), strict=True)
    graph = StaticGraph.from_edges(len(node), [node[s] for s in src], [node[d] for d in dst], directed=True)
    return graph, len(metabolites), node


def test_flux_cascade_on_the_network_of_fig_1() -> None:
    """The written algorithm (steps 1-3 and the rule for reversible reactions)
    applied by hand to the network of Fig. 1A, for the removal of each reaction.

    Before any removal metabolite k has 6f as its only producer, so reaction 6
    is fixed in the forward direction and 6r goes.  Then, for example, removing
    9 leaves k and l without a consumer; they go, and with them 6f and 4; h is
    then left without a consumer and takes 3: four reactions (9, 6, 4, 3).

    The panels B-E of the figure show a different outcome for the removal of
    reaction 5 (reactions 5, 1 and 7 only): there reaction 2 survives the
    deletion of its product f, which step 3 of the algorithm does not allow.
    By the text, losing 2 leaves g without a producer, and everything goes.
    """
    graph, n_met, node = _fig_1()
    by_hand = {"1": 1, "2": 9, "3": 1, "4": 4, "5": 9, "6f": 4, "7": 9, "8": 9, "9": 4}
    lost_metabolites = {"9": "hkl", "4": "hkl", "6f": "hkl", "1": "", "3": ""}
    for name, damage in by_hand.items():
        run = simulate("PM-278", graph, params={"metabolites": n_met},
                       initial={"mode": "nodes", "nodes": [node[name]]})
        assert run.scalars["damage"] == damage, name
        assert run.scalars["n_reactions"] == 9 and run.scalars["n_operative_reactions"] == 9
        assert run.scalars["n_reservoirs"] == 10 and run.scalars["n_viable_metabolites"] == 7
        state = run.node["final_state"]
        assert state[node["6r"]] == 3  # the reverse half, deleted before the removal
        if name in lost_metabolites:
            gone = {m for m in "fghijkl" if state[node[m]] == 2}
            assert gone == set(lost_metabolites[name]), name
    # the first round of the removal of 5, as in panels B-D: f and i go, then 1, 2 and 7
    run = simulate("PM-278", graph, params={"metabolites": n_met},
                   initial={"mode": "nodes", "nodes": [node["5"]]})
    first = {name for name, i in node.items() if run.node["lost_at"][i] == 1}
    assert first == {"f", "i", "1", "2", "7"}
    assert run.series["reactions_lost"][:3].tolist() == [1.0, 4.0, 5.0]
    # without pairing, 6f and 6r are two reactions and nothing fixes a direction
    separate = simulate("PM-278", graph, params={"metabolites": n_met, "reversible": "none"},
                        initial={"mode": "nodes", "nodes": [node["1"]]})
    assert separate.scalars["n_reactions"] == 10 and separate.scalars["damage"] == 1


def test_rigid_cluster_goes_as_a_whole() -> None:
    """'Rigid clusters': a chain of reactions joined by metabolites with one
    producer and one consumer 'displays the special property that if any of its
    reaction nodes are removed, the entire cluster will necessarily be removed',
    and the cascade stops at metabolites with several producers and consumers.
    A metabolite with one producer and several consumers passes the loss of its
    producer on to all of them, and the loss of one consumer to nobody."""
    length = 5
    # metabolites: 0 x (several of both), 1..4 chain, 5 y (several of both), 6 z (one producer, three
    # consumers), 7.. reservoirs
    n_met = 14
    chain = list(range(n_met, n_met + length))
    src: list[int] = []
    dst: list[int] = []

    def reaction(node: int, used: list[int], made: list[int]) -> None:
        src.extend(used)
        dst.extend([node] * len(used))
        src.extend([node] * len(made))
        dst.extend(made)

    for i, node in enumerate(chain):
        reaction(node, [i], [i + 1])
    node = n_met + length
    for used, made in (([7], [0]), ([8], [0]), ([0], [9]),          # x: two more producers... one more consumer
                       ([10], [5]), ([5], [11]), ([5], [12]),       # y: one more producer, two consumers
                       ([13], [6]), ([6], [9]), ([6], [11]), ([6], [12])):  # z and its three consumers
        reaction(node, used, made)
        node += 1
    graph = StaticGraph.from_edges(node, src, dst, directed=True)
    classes = analytic.flux_metabolite_classes(graph, n_met)
    assert classes == {"UU": 4, "BS": 1, "BN": 2, "reservoir": 7}
    for removed in chain:
        run = simulate("PM-278", graph, params={"metabolites": n_met},
                       initial={"mode": "nodes", "nodes": [removed]})
        assert run.scalars["damage"] == length
        assert run.scalars["metabolites_lost"] == length - 1
        assert np.all(run.node["final_state"][chain] != 0)
        assert run.node["final_state"][0] == 0 and run.node["final_state"][5] == 0
    feeder = n_met + length + 6
    assert simulate("PM-278", graph, params={"metabolites": n_met},
                    initial={"mode": "nodes", "nodes": [feeder]}).scalars["damage"] == 4
    assert simulate("PM-278", graph, params={"metabolites": n_met},
                    initial={"mode": "nodes", "nodes": [feeder + 1]}).scalars["damage"] == 1


def test_reversible_reaction_rules() -> None:
    """'Reversible Reactions': a metabolite 'both fed and consumed exclusively
    by a single reversible reaction' meets the criterion, yet 'it and its
    associated reaction are effectively nonoperational'; treating the two
    directions as separate reactions 'gives rise to the same problem'.  And a
    metabolite whose lone producer is the forward half fixes the direction: the
    reverse half is deleted and the reaction goes on."""
    # metabolites 0 A, 1 B, 2 C, 3 D, 4 s, 5 t; reactions: 6/7 the two halves of A <-> B;
    # 8/9 the two halves of C <-> D; 10 s -> A, 11 A -> t, 12 s -> C, 13 C -> t, 14 D -> t
    src = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 0, 11, 4, 12, 2, 13, 3, 14]
    dst = [6, 1, 7, 0, 8, 3, 9, 2, 10, 0, 11, 5, 12, 2, 13, 5, 14, 5]
    graph = StaticGraph.from_edges(15, src, dst, directed=True)
    run = simulate("PM-278", graph, params={"metabolites": 6}, initial={"mode": "nodes", "nodes": [13]})
    state = run.node["final_state"]
    # B is fed and drained only by A <-> B: metabolite and reaction are out from the start
    assert state[1] == 4 and set(state[[6, 7]]) == {3}
    # D's only producer is the forward half of C <-> D: the reverse half is deleted, the reaction stays
    assert state[9] == 3 and state[8] == 0 and state[3] == 0
    assert run.scalars["n_reactions"] == 7 and run.scalars["n_operative_reactions"] == 6
    assert run.scalars["damage"] == 1
    # removing the forward half's reaction takes D and its consumer
    both = simulate("PM-278", graph, params={"metabolites": 6}, initial={"mode": "nodes", "nodes": [8]})
    assert both.scalars["damage"] == 2 and both.node["final_state"][3] == 2
    # without pairing the anomaly the source describes is there: B and its two 'reactions' count as viable
    apart = simulate("PM-278", graph, params={"metabolites": 6, "reversible": "none"},
                     initial={"mode": "nodes", "nodes": [13]})
    assert apart.scalars["n_operative_reactions"] == 9 and apart.node["final_state"][1] == 0


def test_rigid_cluster_parameters_of_table_1() -> None:
    """Table 1: gamma_c = omega_c / omega_c*, with omega_c* = 1 / (kappa_r - 1)
    (Eqs. 7 and 10), for the four species; omega_c is printed to two digits."""
    table = {"E. coli": (4.81, 0.14, 0.26, 0.53), "S. cerevisiae": (5.12, 0.14, 0.24, 0.59),
             "S. aureus": (5.30, 0.14, 0.23, 0.62), "M. barkeri": (5.22, 0.17, 0.24, 0.73)}
    for kappa, omega, omega_star, gamma_c in table.values():
        assert 1.0 / (kappa - 1.0) == pytest.approx(omega_star, abs=0.005)
        low = analytic.flux_rigid_cluster_parameter(omega - 0.005, kappa)
        high = analytic.flux_rigid_cluster_parameter(omega + 0.005, kappa)
        assert low - 0.005 <= gamma_c <= high + 0.005
        assert gamma_c < 1.0  # 'each species considered in this study is subcritical'


# ---------------------------------------------------------------- PM-291
@pytest.mark.parametrize(("r0", "alpha", "beta", "sigma"), [
    (1.5, 0.5, -1.2, 1.0), (0.2, 0.0, -0.3, 1.0), (1.0, 2.0, 0.4, 0.7), (0.02, 0.01, -4.0, 1.0)])
def test_linear_noise_step_has_the_exact_moments(r0: float, alpha: float, beta: float, sigma: float) -> None:
    """The stochastic half of a step samples the exact solution of
    d rho = (alpha + beta rho) dt + sigma sqrt(rho) dW (Dornic et al. 2005,
    Eq. 6): its mean and variance must be those of the moment equations."""
    dt, n = 0.1, 200_000
    rng = seed_state(np.uint64(11))
    draws = np.array([sample_linear(r0, alpha, beta, sigma * sigma, dt, rng) for _ in range(n)])
    mean, variance = analytic.linear_noise_moments(r0, alpha, beta, sigma, dt)
    assert np.all(draws >= 0.0)
    assert abs(draws.mean() - mean) < 5 * math.sqrt(variance / n)
    spread = (draws - draws.mean()) ** 2
    assert abs(spread.mean() - variance) < 5 * spread.std() / math.sqrt(n)
    if alpha == 0.0:
        # with no input from neighbours the activity dies with probability exp(-lambda r0 e^(beta dt))
        lam = 2 * beta / (sigma ** 2 * math.expm1(beta * dt))
        dead = math.exp(-lam * r0 * math.exp(beta * dt))
        assert abs((draws == 0.0).mean() - dead) < 5 * math.sqrt(dead * (1 - dead) / n)


def _fixed(energy: float, time: float, **params: float):  # type: ignore[no-untyped-def]
    return simulate("PM-291", params={"ensemble": "fixed-energy", "initial_energy": energy, **params},
                    max_time=time, seed=2)


def test_without_noise_the_density_is_the_mean_field_branch() -> None:
    """'SOC vs SOB: mean-field picture': without noise a uniform state follows
    d rho/dt = (a + omega E) rho - b rho^2 - c rho^3.  The active state is the
    larger root, and it exists down to E = (-a - b^2/4c)/omega = 0.3 for the
    source's a = -1.3, b = -2, c = omega = 1 (the left end of the loop of Fig. 2B)."""
    assert analytic.sob_mean_field_bistable_range() == pytest.approx((0.3, 1.3))
    exact = analytic.sob_mean_field_density(0.9)
    assert exact == pytest.approx(1.0 + math.sqrt(0.6))
    coarse = _fixed(0.9, 30.0, side=4, noise=0.0, dt=0.004).scalars["mean_density"]
    fine = _fixed(0.9, 30.0, side=4, noise=0.0, dt=0.002).scalars["mean_density"]
    # a scheme of first order: the error halves with the step, and extrapolates to the root
    assert fine - exact == pytest.approx((coarse - exact) / 2, rel=0.05)
    assert 2 * fine - coarse == pytest.approx(exact, abs=2e-5)
    # just inside the range the active state survives, below it the activity dies
    inside = _fixed(0.35, 200.0, side=4, noise=0.0, dt=0.002).scalars["mean_density"]
    assert inside == pytest.approx(analytic.sob_mean_field_density(0.35), abs=0.01)
    assert _fixed(0.25, 200.0, side=4, noise=0.0, dt=0.002).scalars["mean_density"] < 1e-12
    assert analytic.sob_mean_field_density(0.25) == 0.0
    # from a low density the quiet state wins inside the range (the spinodal separates the two)
    low = _fixed(0.9, 120.0, side=4, noise=0.0, dt=0.002, initial_density=0.1)
    assert low.scalars["mean_density"] < 1e-12


def test_fixed_energy_conserves_energy_exactly() -> None:
    """Eq. (2): dE/dt = D lap(rho) only moves energy between sites."""
    run = _fixed(0.6, 40.0, side=16)
    assert abs(run.scalars["energy_drift"]) < 1e-13
    np.testing.assert_allclose(run.series["mean_energy"], 0.6, rtol=0, atol=1e-13)
    # ... while the energy of the single sites has moved
    assert run.events["site_energy"].std() > 0.05 and run.events["site_density"].min() > 0.0


def test_fixed_energy_density_of_fig_3() -> None:
    """Fig. 3, upper row (read from the figure).  b = -2: the active branch at
    mean energy 0.6 has density about 1.25, well below the 1.55 of the equation
    without noise.  b = -0.1: the transition is continuous and sits at about
    1.405, not at the 1.2975 of the equation without noise: at 1.34 activity
    dies, and at 1.55 the density is about 0.3 (without noise: 0.55)."""
    run = _fixed(0.6, 60.0, side=32)
    assert run.stop_reason == "time-limit"
    assert run.scalars["late_mean_density"] == pytest.approx(1.25, abs=0.06)
    assert analytic.sob_mean_field_density(0.6) == pytest.approx(1.548, abs=1e-3)

    dead = _fixed(1.34, 1500.0, side=32, b=-0.1, initial_density=0.5)
    assert dead.stop_reason == "absorbed" and dead.scalars["mean_density"] == 0.0
    assert analytic.sob_mean_field_density(1.34, b=-0.1) == pytest.approx(0.256, abs=1e-3)
    active = _fixed(1.55, 100.0, side=32, b=-0.1, initial_density=0.5)
    assert active.scalars["late_mean_density"] == pytest.approx(0.30, abs=0.04)
    assert analytic.sob_mean_field_density(1.55, b=-0.1) == pytest.approx(0.552, abs=1e-3)


def test_self_organized_avalanches_are_bimodal_at_b_minus_2() -> None:
    """The source's central result (Fig. 3, right and left columns).  At b = -2
    regular avalanches coexist with system-wide ones and nothing in between;
    the large ones start at or above the coexistence energy of about 0.6 and
    drain the energy (a sawtooth); the mean energy stays in the range of the
    figure, about 0.45 to 0.82.  At b = -0.1 there is no gap, and the energy
    settles in a narrow band near the continuous transition."""
    run = simulate("PM-291", params={"side": 32}, max_time=30_000, seed=1)
    size, energy = run.events["size"][5000:], run.events["energy"][5000:]
    sites = 32 * 32
    kings = size > 5 * sites
    regular = size < 0.4 * sites
    assert kings.sum() >= 4 and regular.sum() >= 0.999 * size.size
    assert (~kings & ~regular).sum() <= 2  # the gap between the two kinds
    assert size[kings].min() > 30 * size[regular].max()
    assert energy[kings].min() > 0.55
    after = run.series["mean_energy"][1:][5000:][kings]
    assert np.all(energy[kings] - after > 0.2)  # one such avalanche drains a third of the energy
    assert 0.35 < energy.min() and energy.max() < 0.9
    assert energy.mean() == pytest.approx(0.6, abs=0.05)

    soft = simulate("PM-291", params={"side": 32, "b": -0.1, "initial_energy": 1.35}, max_time=8000,
                    seed=1)
    size, energy = soft.events["size"][2000:], soft.events["energy"][2000:]
    top = math.ceil(2 * math.log10(size.max())) / 2
    counts, _ = np.histogram(np.log10(size), bins=np.arange(-2.0, top + 0.01, 0.5))
    assert top >= 3.0 and np.all(counts > 0)  # every half decade up to the largest avalanche is filled
    assert 1.28 < energy.min() and energy.max() < 1.43 and energy.max() - energy.min() < 0.12
