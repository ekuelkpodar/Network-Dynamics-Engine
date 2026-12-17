"""Verification of Axelrod's culture model (PM-050), absolute-threshold
contagion (PM-021) and Schelling's segregation model on a board (PM-113)
against exact small-case calculations, closed forms of the sources and numbers
printed in them.

Sources: Axelrod, J. Conflict Resolution 41, 203 (1997); Centola and Macy,
Am. J. Sociology 113, 702 (2007); Schelling, J. Math. Sociology 1, 143 (1971).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import unde
import unde.analytic
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

# =============================================================== PM-050 Axelrod


def _culture_runs(graph: Any, start: list[int], features: int, traits: int, n: int) -> list[np.ndarray]:
    """Final cultures of ``n`` runs from the same explicit start."""
    spec = unde.models.get("PM-050")
    engine: Any = engine_for("E1", spec.rule)
    compiled = engine.compile(spec, graph, spec.resolve_params({"features": features, "traits": traits}))
    out = []
    for seed in range(n):
        state = engine.initialise(compiled, InitSpec(mode="values", values=[float(v) for v in start]), seed)
        assert engine.advance(state, StopSpec()) == "absorbed"
        out.append((state.data["culture"].copy(), state.data["last_change"]))
    return out


def test_culture_matches_the_exact_chain_on_three_sites() -> None:
    """Three sites in a row, two features with two traits each: 64 states.  The chain is
    built here from the two steps of the source's main text (interact with probability
    equal to the similarity, then copy one differing feature), not from the footnote form
    the engine uses, and solved exactly for the final pattern and the mean number of events."""
    f = 2
    neighbours = {0: (1,), 1: (0, 2), 2: (1,)}
    states = list(itertools.product(itertools.product(range(2), repeat=f), repeat=3))
    index = {s: i for i, s in enumerate(states)}
    p = np.zeros((len(states), len(states)))
    for s in states:
        for site in range(3):
            for other in neighbours[site]:
                weight = 1.0 / 3.0 / len(neighbours[site])
                differ = [k for k in range(f) if s[site][k] != s[other][k]]
                similarity = (f - len(differ)) / f
                if not differ or similarity == 0.0:
                    p[index[s], index[s]] += weight
                    continue
                p[index[s], index[s]] += weight * (1.0 - similarity)
                for k in differ:
                    changed = list(s[site])
                    changed[k] = s[other][k]
                    t = list(s)
                    t[site] = tuple(changed)
                    p[index[s], index[tuple(t)]] += weight * similarity / len(differ)
    absorbing = np.isclose(np.diag(p), 1.0)
    transient = np.flatnonzero(~absorbing)
    q = p[np.ix_(transient, transient)]
    fundamental = np.linalg.inv(np.eye(transient.size) - q)
    reach = fundamental @ p[np.ix_(transient, np.flatnonzero(absorbing))]
    start = ((0, 0), (0, 1), (1, 1))
    row = int(np.flatnonzero(transient == index[start])[0])
    final = {states[j]: reach[row, i] for i, j in enumerate(np.flatnonzero(absorbing))}
    exact_one_region = sum(pr for s, pr in final.items() if s[0] == s[1] == s[2])
    exact_events = float(fundamental[row].sum())
    assert 0.2 < exact_one_region < 0.8  # the case is not trivial

    n = 6000
    runs = _culture_runs(unde.graphs.path(3), [v for site in start for v in site], f, 2, n)
    one_region = np.mean([bool(np.all(c == c[0])) for c, _ in runs])
    assert abs(one_region - exact_one_region) < 4 * np.sqrt(exact_one_region * (1 - exact_one_region) / n)
    events = np.asarray([last for _, last in runs], float)
    assert abs(events.mean() - exact_events) < 4 * events.std() / np.sqrt(n)
    # every final pattern the chain can reach, with its exact probability
    for pattern, pr in final.items():
        if pr > 0.02:
            seen = np.mean([tuple(map(tuple, c)) == pattern for c, _ in runs])
            assert abs(seen - pr) < 4 * np.sqrt(pr * (1 - pr) / n), pattern


def test_culture_dialect_boundary_walk_of_table_3() -> None:
    """Table 3 of the source: six sites in a row, four with culture 11111 and two with 11112.
    The boundary between the dialects performs a random walk until one dialect is gone.
    The walk is solved here exactly: a site at the end of the row has one neighbour, an
    interior site two, so the walk is biased only next to the ends."""
    n_sites, f = 6, 5
    degree = [1, 2, 2, 2, 2, 1]
    # state k = number of sites of the western dialect, 1..5; the site k (1-based) borders k+1
    up = np.zeros(n_sites + 1)
    down = np.zeros(n_sites + 1)
    for k in range(1, n_sites):
        similarity = (f - 1) / f
        # site k+1 is picked and picks site k: the west grows; site k picks k+1: it shrinks
        up[k] = similarity / n_sites / degree[k]
        down[k] = similarity / n_sites / degree[k - 1]
    a = np.zeros((n_sites - 1, n_sites - 1))
    win = np.zeros(n_sites - 1)
    for k in range(1, n_sites):
        a[k - 1, k - 1] = up[k] + down[k]
        if k + 1 < n_sites:
            a[k - 1, k] = -up[k]
        else:
            win[k - 1] = up[k]
        if k - 1 >= 1:
            a[k - 1, k - 2] = -down[k]
    west_wins = float(np.linalg.solve(a, win)[4 - 1])
    mean_events = float(np.linalg.solve(a, np.ones(n_sites - 1))[4 - 1])
    assert west_wins == pytest.approx(0.7, abs=1e-12)  # "more likely": the larger dialect

    n = 6000
    start = [1] * f * 4 + [1, 1, 1, 1, 2] * 2
    runs = _culture_runs(unde.graphs.path(n_sites), start, f, 10, n)
    assert all(bool(np.all(c == c[0])) for c, _ in runs)  # one dialect is left in every run
    seen = np.mean([c[0, 4] == 1 for c, _ in runs])
    assert abs(seen - west_wins) < 4 * np.sqrt(0.7 * 0.3 / n)
    events = np.asarray([last for _, last in runs], float)
    assert abs(events.mean() - mean_events) < 4 * events.std() / np.sqrt(n)


#: Table 2 of the source: average number of stable regions on 10 x 10 sites with four
#: neighbours for interior sites, ten runs per cell; keys are (features, traits)
TABLE_2 = {(5, 5): 1.0, (5, 10): 3.2, (5, 15): 20.0, (10, 5): 1.0, (10, 10): 1.0, (10, 15): 1.4,
           (15, 5): 1.0, (15, 10): 1.0, (15, 15): 1.2}


def test_culture_stable_regions_of_table_2() -> None:
    """Every cell of Table 2 within three standard errors of the difference between the
    source's mean of 10 runs and the mean of 200 runs here (the spread of single runs is
    estimated from the 200).  Then the source's statistics of 100 runs with five features
    and ten traits: 14% of the runs end with one region, 10% with more than six."""
    grid = unde.graphs.lattice([10, 10], periodic=False)
    n = 200
    regions = {}
    for (features, traits), printed in TABLE_2.items():
        e = unde.ensemble("PM-050", grid, n=n, seed=3, features=features, traits=traits)
        assert set(e.stop_reasons) == {"absorbed"}
        r = np.asarray(e.scalars["regions"], float)
        regions[features, traits] = r
        tolerance = 3 * r.std(ddof=1) * np.sqrt(1 / 10 + 1 / n)
        assert abs(r.mean() - printed) <= tolerance + 1e-12, (features, traits, r.mean(), printed)
    # the two directions the source stresses: more traits, more regions; more features, fewer
    assert regions[5, 5].mean() < regions[5, 10].mean() < regions[5, 15].mean()
    assert regions[5, 15].mean() > 10 * regions[10, 15].mean()
    r = regions[5, 10]
    for seen, printed in ((np.mean(r == 1), 0.14), (np.mean(r > 6), 0.10)):
        se = np.sqrt(printed * (1 - printed) / 100 + seen * (1 - seen) / n)
        assert abs(seen - printed) < 3 * se


def test_culture_runs_end_stable_and_two_traits_leave_at_most_two_cultures() -> None:
    """At the end every pair of neighbours is identical or shares nothing; the regions the
    engine counts are the connected sets of identical sites; and with two traits per
    feature at most two cultures survive, each the complement of the other (footnote 13)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    for seed, (features, traits) in enumerate([(5, 10), (3, 2), (4, 2), (2, 7), (6, 3)]):
        g = unde.graphs.erdos_renyi(60, 4.0, seed=seed)
        r = unde.simulate("PM-050", g, seed=seed, features=features, traits=traits)
        assert r.stop_reason == "absorbed" and r.scalars["stable"] == 1
        culture = np.stack([r.node[f"feature_{k + 1}"] for k in range(features)], axis=1)
        src = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
        shared = (culture[src] == culture[g.indices]).sum(axis=1)
        assert np.all((shared == 0) | (shared == features))
        same = shared == features
        adjacency = sp.coo_matrix((np.ones(int(same.sum())), (src[same], g.indices[same])),
                                  shape=(g.n_nodes, g.n_nodes))
        count, label = connected_components(adjacency, directed=False)
        assert r.scalars["regions"] == count
        assert len(set(zip(label.tolist(), r.node["region"].tolist(), strict=True))) == count
        if traits == 2:
            n_parts, part = connected_components(
                sp.coo_matrix((np.ones(src.size), (src, g.indices)), shape=(g.n_nodes, g.n_nodes)),
                directed=False)
            for c in range(n_parts):
                kinds = np.unique(culture[part == c], axis=0)
                assert len(kinds) <= 2
                if len(kinds) == 2:
                    assert np.all(kinds[0] != kinds[1])
    assert unde.analytic.shared_feature_probability(5, 10) == pytest.approx(1 - 0.9**5)


# ================================================= PM-021 absolute-threshold contagion


def _ring_lattice(n: int, z: int) -> StaticGraph:
    i = np.arange(n)
    src = np.concatenate([i for _ in range(z // 2)])
    dst = np.concatenate([(i + k) % n for k in range(1, z // 2 + 1)])
    return StaticGraph.from_edges(n, src, dst)


def _moore_edges(side: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Links of a square lattice without edges (a torus) with Moore neighbourhoods."""
    idx = np.arange(side * side).reshape(side, side)
    src, dst = [], []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if (dx, dy) > (0, 0):
                src.append(idx.ravel())
                dst.append(np.roll(np.roll(idx, -dx, 0), -dy, 1).ravel())
    return np.concatenate(src), np.concatenate(dst)


def test_contagion_on_ring_lattices_passes_up_to_half_the_degree() -> None:
    """Source, Eq. 6 and the text after it: on a ring lattice of degree z a contagion
    started from one node and its neighbours travels round the ring if a <= z/2 and
    cannot if a > z/2."""
    n = 240
    for z in (2, 4, 6, 10):
        g = _ring_lattice(n, z)
        for a in range(1, z // 2 + 2):
            r = unde.simulate("PM-021", g, a=a, initial=[17], seed=1)
            passes = unde.analytic.ring_bridge_redundancy(a, z) >= 0
            assert passes == (a <= z // 2)
            assert r.scalars["cascade_size"] == (n if passes else z + 1), (z, a)
    # a simple contagion from a single node, the source's seeding for a = 1
    assert unde.simulate("PM-021", _ring_lattice(n, 4), a=1, seeding="node", initial=[3],
                         seed=1).scalars["cascade_size"] == n


def test_contagion_on_moore_lattices_stops_above_2r2_plus_1() -> None:
    """Source, footnote 15: 'The upper limit for propagation on a Moore lattice is
    a_c = 2r^2 + 1' (3 for z = 8, 19 for z = 48), from a seed neighbourhood."""
    side = 40
    for radius in (1, 2, 3):
        src, dst = _moore_edges(side, radius)
        g = StaticGraph.from_edges(side * side, src, dst)
        z = 4 * radius * (radius + 1)
        assert np.all(g.in_degree == z)
        limit = unde.analytic.moore_lattice_critical_threshold(radius)
        assert limit == {1: 3, 2: 9, 3: 19}[radius]
        spreads = unde.simulate("PM-021", g, a=limit, initial=[side * 20 + 20], seed=1)
        assert spreads.scalars["cascade_size"] == side * side
        stalls = unde.simulate("PM-021", g, a=limit + 1, initial=[side * 20 + 20], seed=1)
        assert stalls.scalars["cascade_size"] < 0.05 * side * side


def test_contagion_final_set_is_the_closure_whatever_the_order() -> None:
    """The engine activates in synchronous rounds; the source updates one node at a time
    in random order.  Both must end with the same active set: compared here with a plain
    one-at-a-time implementation in the source's order, with thresholds that differ from
    node to node.  Also: member k of an ensemble equals the single run k."""
    rng = np.random.default_rng(5)
    for trial in range(6):
        g = unde.graphs.erdos_renyi(300, 7.0, seed=trial)
        need = rng.integers(1, 4, size=g.n_nodes)
        focal = int(rng.integers(g.n_nodes))
        r = unde.simulate("PM-021", g, a=need.astype(float), initial=[focal], seed=trial)
        engine_active = ~np.isnan(np.asarray(r.node["first_activation_time"], float))
        active = np.zeros(g.n_nodes, bool)
        active[focal] = True
        active[g.indices[g.indptr[focal]:g.indptr[focal + 1]]] = True
        changed = True
        while changed:  # rounds of the source: every inactive node once, in random order
            changed = False
            for u in rng.permutation(np.flatnonzero(~active)):
                if active[g.indices[g.indptr[u]:g.indptr[u + 1]]].sum() >= need[u]:
                    active[u] = True
                    changed = True
        assert np.array_equal(engine_active, active)
        assert r.scalars["cascade_size"] == int(active.sum())
    g = unde.graphs.erdos_renyi(400, 8.0, seed=9)
    e = unde.ensemble("PM-021", g, n=12, seed=4)
    for k in range(12):
        single = unde.simulate("PM-021", g, seed=4, realisation=k)
        assert single.scalars["cascade_size"] == e.scalars["cascade_size"][k]
    assert len(set(e.scalars["cascade_size"].tolist())) > 1  # the focal node differs between members


def _rewire(src: np.ndarray, dst: np.ndarray, share: float, rng: np.random.Generator
            ) -> tuple[np.ndarray, np.ndarray]:
    """Randomise a share of the ties keeping every degree: pairs of ties exchange one end
    each (after Maslov and Sneppen, the method the source names), share * E / 2 times."""
    src, dst = src.copy(), dst.copy()
    ties = set(zip(np.minimum(src, dst).tolist(), np.maximum(src, dst).tolist(), strict=True))
    done, target = 0, round(share * src.size / 2)
    while done < target:
        i, j = (int(x) for x in rng.integers(0, src.size, 2))
        a, b, c, d = int(src[i]), int(dst[i]), int(src[j]), int(dst[j])
        if rng.random() < 0.5:
            c, d = d, c
        new1, new2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if len({a, b, c, d}) < 4 or new1 in ties or new2 in ties:
            continue
        ties.discard((min(a, b), max(a, b)))
        ties.discard((min(c, d), max(c, d)))
        ties.update((new1, new2))
        src[i], dst[i], src[j], dst[j] = a, d, c, b
        done += 1
    return src, dst


def test_contagion_fails_abruptly_when_ties_are_randomised() -> None:
    """Source, Figs. 3 and 5 (z = 8), in kind.  A simple contagion never fails.  A complex
    one reaches everything or almost nothing; some randomisation speeds it up; enough of it
    stops it, sooner for a = 3 than for a = 2.  The source's critical shares (about 0.1 and
    0.03) are not asserted: with this rewiring they are not reproduced (REGISTRY_ISSUES 19.A.2)."""
    side = 100
    n = side * side
    src0, dst0 = _moore_edges(side, 1)

    def outcomes(a: int, share: float, seeding: str = "node-and-neighbours") -> tuple[np.ndarray, np.ndarray]:
        sizes, rounds = [], []
        for k in range(8):
            src, dst = _rewire(src0, dst0, share, np.random.default_rng(100 * k + int(1000 * share)))
            r = unde.simulate("PM-021", StaticGraph.from_edges(n, src, dst), a=a, seeding=seeding,
                              initial=1, seed=k)
            sizes.append(r.scalars["cascade_size"] / n)
            rounds.append(r.scalars["duration"])
        return np.asarray(sizes), np.asarray(rounds, float)

    lattice2, slow = outcomes(2, 0.0)
    some2, fast = outcomes(2, 0.1)
    much2, _ = outcomes(2, 0.8)
    assert np.all(lattice2 == 1.0) and np.all(some2 >= 0.99) and np.all(much2 < 0.01)
    assert fast.mean() < 0.75 * slow.mean()  # a small-world window: rewiring a tenth helps
    little3, _ = outcomes(3, 0.02)
    much3, _ = outcomes(3, 0.4)
    still2, _ = outcomes(2, 0.4)
    assert np.all(little3 >= 0.99) and np.all(much3 < 0.01)
    assert np.mean(still2 >= 0.99) >= 0.75  # a = 2 still spreads where a = 3 has stopped
    simple, _ = outcomes(1, 0.8, seeding="node")
    assert np.all(simple == 1.0)


# ============================================================ PM-113 Schelling

#: Fig. 7 of the source as printed (13 rows, 16 columns): '#' stars, 'O' zeros, '.' vacant.
#: Read from the scanned figure; every symbol was located on the figure's grid by program
#: and the result compared with the image row by row.
FIG_7 = """
O####OOOO..##.OO
O.#OOO.##..#.#O.
#.#OO##.#..O#.##
#..##..O###OO...
O.OO####..#.#.OO
.#O#.OO#..OO..##
#OO#....OOO###..
O.#O.##.#OOO...#
O.#O....##O....#
OO...#..O#OOOO##
.O##OOOO.O##.O##
#.O#O#.OO#O#O.O.
.OO..O#O#OOO..##
""".split()
THIRD = (1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0)  # Fig. 11: one of four or fewer, two of five or more


def _board(lines: list[str]) -> list[float]:
    return [float({".": 0, "#": 1, "O": 2}[ch]) for line in lines for ch in line]


def _play(lines: list[str], seed: int = 0, **params: Any) -> Any:
    return unde.simulate("PM-113", rows=len(lines), columns=len(lines[0]), seed=seed,
                         initial=InitSpec(mode="values", values=_board(lines)), **params)


def _text(result: Any, columns: int) -> list[str]:
    cells = "".join(".#O"[int(v)] for v in result.node["final_board"])
    return [cells[i:i + columns] for i in range(0, len(cells), columns)]


def test_segregation_statistics_of_the_printed_fig_7() -> None:
    """Source, p. 156 and p. 158, about its Fig. 7: 138 stars and zeros; counting the
    neighbours of like and opposite colour, 'zeros on the average have 53% of their
    neighbors of the same color'; 13 individuals have no neighbour of the opposite colour.
    (The text's 46% for the stars and its 25 and 18 discontent are not what the printed
    figure gives, 48% and 28 and 24; they are not asserted.  REGISTRY_ISSUES 19.A.3.)"""
    r = _play(FIG_7, max_steps=1)
    s = r.scalars
    assert s["n_first"] + s["n_second"] == 138 and s["squares"] == 208
    assert round(100 * s["initial_like_share_second"]) == 53
    assert round(s["initial_no_opposite_share"] * 138) == 13
    assert s["n_first"] == s["n_second"] == 69  # 'equal numbers of stars and zeros'


def test_segregation_moves_on_hand_worked_boards() -> None:
    """Small boards whose moves follow from the rule by hand (default demand: at least
    half of one's neighbours of one's own group)."""
    # The star on the left has one neighbour, a zero: discontent.  The only vacant square
    # has a zero and a star beside it: one like of two, enough.  It moves there.
    r = _play(["#OO.#"])
    assert _text(r, 5) == [".OO##"] and r.scalars["moves"] == 1 and r.scalars["discontent"] == 0
    assert r.stop_reason == "absorbed"
    # The nearest vacant square (next to a zero only) does not satisfy; the next one, beside
    # a star, does: the nearest satisfactory square is taken, not the nearest square.
    r = _play(["#OO..##"])
    assert _text(r, 7) == [".OO.###"] and r.scalars["moves"] == 1
    # No vacant square satisfies the star: it stays, and the run ends with it discontent.
    r = _play(["#OO."])
    assert _text(r, 4) == ["#OO."] and r.scalars["moves"] == 0 and r.scalars["discontent"] == 1
    assert r.stop_reason == "absorbed"
    # Two dimensions.  The star in the corner has two zeros for neighbours.  Squares at
    # distance 2 fail (one or no like neighbour among zeros); at distance 3 the squares
    # (row 1, column 2) and (row 2, column 1) each give one star and one zero: both
    # satisfy, they are equally near, and one is drawn at random.
    start = ["#O.",
             "O..",
             "..#"]
    seen = {tuple(_text(_play(start, seed=seed), 3)) for seed in range(40)}
    assert seen == {(".O.", "O.#", "..#"), (".O.", "O..", ".##")}
    first = sum(tuple(_text(_play(start, seed=seed), 3)) == (".O.", "O.#", "..#") for seed in range(400))
    assert abs(first - 200) < 4 * np.sqrt(400 * 0.25)
    # Distance is counted horizontally and vertically, not in king's moves.  The star in the
    # corner (three zeros around it) moves first.  Vacant squares, with their distance from
    # the corner and what the star would have around it there:
    #   (0,3) distance 3: a zero and the star of (1,3)           -> one of two, satisfies
    #   (1,2) distance 3: three zeros and one star               -> one of four, fails
    #   (2,1) distance 3: three zeros                            -> fails
    #   (2,2) distance 4 (two king's moves): a zero and a star   -> satisfies, but is farther
    # So it goes to (0,3).  The star of (1,3), discontent at the start (one zero), then has
    # the newcomer beside it and stays.
    start = ["#OO.",
             "OO.#",
             "O..."]
    for seed in range(5):
        r = _play(start, seed=seed)
        assert _text(r, 4) == [".OO#", "OO.#", "O..."] and r.scalars["moves"] == 1
        assert r.scalars["initial_discontent"] == 2 and r.scalars["discontent"] == 0


def test_segregation_ends_as_the_source_reports() -> None:
    """Source, 'Intensity of demand': with the demands of Fig. 11 (about one-third) the
    ratio of like to opposite neighbours ends below 1.5; with the demand for one-half the
    separation is 'striking'.  Its Fig. 9 ends with 54 of 138 individuals (39%) without a
    neighbour of the opposite colour, from 13 in Fig. 7.  The source's 'upwards of four to
    one' for one-half is not asserted: the average here is 3.6 to 1 (REGISTRY_ISSUES 19.A.3)."""
    n = 300
    third = unde.ensemble("PM-113", n=n, seed=5, min_like=THIRD)
    half = unde.ensemble("PM-113", n=n, seed=5)
    for e in (third, half):
        assert set(e.stop_reasons) == {"absorbed"} and np.all(e.scalars["discontent"] == 0)
    ratio_third = third.scalars["like_share"] / (1 - third.scalars["like_share"])
    ratio_half = half.scalars["like_share"] / (1 - half.scalars["like_share"])
    assert ratio_third.mean() < 1.5
    assert ratio_half.mean() > 2 * ratio_third.mean() and ratio_half.min() > 2.0
    # nobody asked for more than one half; every run ends above 0.7
    assert np.all(half.scalars["like_share"] > 0.7)
    assert abs(half.scalars["initial_like_share"].mean() - 0.5) < 0.01
    # Fig. 9's 39% without opposite neighbours lies in the middle of the runs here
    alone = half.scalars["no_opposite_share"]
    low, high = np.percentile(alone, [25, 75])
    assert low < 54 / 138 < high
    # from the printed Fig. 7 itself, in the three orders of moving
    for order in ("rows", "centre", "random"):
        ends = [_play(FIG_7, seed=seed, order=order).scalars for seed in range(20)]
        assert all(s["discontent"] == 0 for s in ends)
        assert 0.33 < np.mean([s["no_opposite_share"] for s in ends]) < 0.49
        assert np.mean([s["like_share"] for s in ends]) > 0.74


def test_segregation_equilibrium_leaves_nobody_discontent() -> None:
    """The end state checked by a plain recount: everybody content, or, where somebody is
    not, no vacant square that would satisfy him; nobody appears or disappears."""
    rng = np.random.default_rng(2)

    def counts(board: np.ndarray, r: int, c: int, skip: tuple[int, int] | None, group: int) -> tuple[int, int]:
        like = other = 0
        for dr, dc in itertools.product((-1, 0, 1), repeat=2):
            rr, cc = r + dr, c + dc
            if (dr, dc) == (0, 0) or not (0 <= rr < board.shape[0] and 0 <= cc < board.shape[1]):
                continue
            if (rr, cc) == skip or board[rr, cc] == 0:
                continue
            like += board[rr, cc] == group
            other += board[rr, cc] != group
        return like, other

    stuck_runs = 0
    for trial in range(40):
        rows, cols = int(rng.integers(3, 12)), int(rng.integers(3, 12))
        table = np.minimum(np.sort(rng.integers(0, 6, size=8)), np.arange(1, 9))
        params = {"rows": rows, "columns": cols, "vacant": float(rng.choice([0.1, 0.3, 0.5])),
                  "second_share": float(rng.choice([0.2, 0.5])), "min_like": table.astype(float),
                  "order": str(rng.choice(["rows", "centre", "random"]))}
        r = unde.simulate("PM-113", seed=trial, max_steps=500, **params)
        start = np.asarray(r.node["initial_board"]).reshape(rows, cols)
        board = np.asarray(r.node["final_board"]).reshape(rows, cols)
        assert [np.sum(start == g) for g in (0, 1, 2)] == [np.sum(board == g) for g in (0, 1, 2)]
        if r.stop_reason != "absorbed":
            continue
        unhappy = []
        for rr, cc in zip(*np.nonzero(board), strict=True):
            like, other = counts(board, rr, cc, None, board[rr, cc])
            if like + other and like < table[like + other - 1]:
                unhappy.append((int(rr), int(cc)))
        assert len(unhappy) == r.scalars["discontent"]
        stuck_runs += bool(unhappy)
        for rr, cc in unhappy:
            for vr, vc in zip(*np.nonzero(board == 0), strict=True):
                like, other = counts(board, vr, vc, (rr, cc), board[rr, cc])
                assert like + other and like < table[like + other - 1]
    assert stuck_runs > 0  # the blocked case occurs among the trials
