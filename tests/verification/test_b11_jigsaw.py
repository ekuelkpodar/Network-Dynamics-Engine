"""PM-509, jigsaw percolation.

Checked against C. D. Brummitt, S. Chatterjee, P. S. Dey and D.
Sivakoff, 'Jigsaw percolation: what social networks can collaboratively
solve a puzzle?', arXiv:1207.1927v3 (Ann. Appl. Probab. 25 (2015)
2013-2038): the dynamic of Eq. 2.1 and its contraction form, the
simulated critical value of Fig. 5 and the bounds of Theorem 1, the star
puzzle of Remark 2, the symmetry of Remark 5 and Proposition 1.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_jigsaw import (
    er_connectivity_half,
    jigsaw_by_contraction,
    jigsaw_ring_bounds,
    jigsaw_ring_estimate_1000,
)
from unde.engines.base import Compiled
from unde.engines.e10_jigsaw import JigsawEngine, puzzle_edges
from unde.engines.stepped import SteppedState
from unde.models.catalogue import SPECS
from unde.run.config import StopSpec

MODEL = next(spec for spec in SPECS if spec.id == "PM-509")


def _clusters(n: int, people: list[tuple[int, int]], puzzle: list[tuple[int, int]]
              ) -> tuple[list[frozenset[int]], int]:
    """Run the engine's step on given graphs; returns the final clusters and steps."""
    engine = JigsawEngine()
    state = SteppedState(Compiled(MODEL, None, {}, {"n": n}, MODEL.rule), 0)
    state.data.update(people=(np.array([a for a, _ in people], np.int64),
                              np.array([b for _, b in people], np.int64)),
                      puzzle=(np.array([a for a, _ in puzzle], np.int64),
                              np.array([b for _, b in puzzle], np.int64)),
                      label=np.arange(n, dtype=np.int64), merges=0)
    while engine._step(state, StopSpec()) is None:
        state.step += 1
    groups: dict[int, set[int]] = {}
    for v, lab in enumerate(state.data["label"]):
        groups.setdefault(int(lab), set()).add(v)
    out = sorted((frozenset(g) for g in groups.values()), key=lambda g: (-len(g), min(g)))
    return out, state.data["merges"]


def test_the_steps_merge_clusters_as_the_contraction_definition_does() -> None:
    """Eq. 2.1 iterated to its fixed point equals contraction of nodes adjacent in both
    graphs; three clusters can merge in one step (Fig. 2); the dynamic is symmetric
    in the two graphs (Remark 5)."""
    # Fig. 1: u-w know each other, u'-w' fit; u-u' and w-w' already merged
    people = [(0, 1), (0, 2), (1, 3)]          # u = 0, w = 1, u' = 2, w' = 3
    puzzle = [(0, 2), (1, 3), (2, 3)]
    found, steps = _clusters(4, people, puzzle)
    assert found == [frozenset({0, 1, 2, 3})] and steps == 2
    # a chain of three pairs merges in a single step
    found, steps = _clusters(3, [(0, 1), (1, 2)], [(0, 1), (1, 2)])
    assert found == [frozenset({0, 1, 2})] and steps == 1
    rng = np.random.default_rng(11)
    for trial in range(20):
        n = 40 + trial
        a, b = puzzle_edges("ring", n)
        puzzle = list(zip(a.tolist(), b.tolist(), strict=True))
        people = [(i, j) for i in range(n) for j in range(i + 1, n)
                  if rng.random() < 0.08 + 0.01 * trial]
        found, _ = _clusters(n, people, puzzle)
        assert found == jigsaw_by_contraction(n, people, puzzle)
        assert _clusters(n, puzzle, people)[0] == found          # Remark 5


def test_the_ring_of_a_thousand_has_its_critical_value_near_0_11() -> None:
    """Fig. 5a: on the ring of n = 1000 the chance of solving crosses 1/2 near p = 0.11,
    inside Theorem 1's bounds; Fig. 5b: the number of steps is largest there."""
    low, high = jigsaw_ring_bounds(1000)
    assert abs(low - 1.0 / (27.0 * math.log(1000))) < 1e-15
    assert abs(high - math.pi ** 2 / (6.0 * math.log(1000))) < 1e-15
    assert low < jigsaw_ring_estimate_1000() < high
    solved, steps = {}, {}
    for p in (0.08, 0.10, 0.13):
        runs = [simulate(MODEL, None, {"link": p}, seed=s).scalars for s in range(30)]
        solved[p] = float(np.mean([r["solved"] for r in runs]))
        steps[p] = float(np.mean([r["steps"] for r in runs]))
        assert all(r["people_connected"] for r in runs)   # far above t_n here
    assert solved[0.08] < 0.2 and solved[0.13] > 0.7
    assert solved[0.08] <= solved[0.10] <= solved[0.13]
    # the 1/2 crossing, by linear interpolation as in Fig. 5a, is near 0.11
    crossing = 0.10 + (0.5 - solved[0.10]) * 0.03 / (solved[0.13] - solved[0.10])
    assert abs(crossing - 0.11) < 0.015
    assert steps[0.08] < steps[0.10]


def test_the_star_puzzle_is_solved_exactly_when_the_people_are_connected() -> None:
    """Remark 2: for the star puzzle Solve is the event that the people graph is
    connected, so p_c is the connectivity threshold t_n ~ (log n - log log 2) / n."""
    n = 1000
    t_n = er_connectivity_half(n)
    assert abs(t_n - (math.log(n) - math.log(math.log(2.0))) / n) < 1e-15
    hits = []
    for p in (0.6 * t_n, t_n, 1.4 * t_n):
        runs = [simulate(MODEL, None, {"link": p}, variant="star_puzzle", seed=s).scalars
                for s in range(40)]
        assert all(r["solved"] == r["people_connected"] for r in runs)
        hits.append(float(np.mean([r["solved"] for r in runs])))
    assert hits[0] < 0.2 and 0.25 < hits[1] < 0.75 and hits[2] > 0.8
    # a grid puzzle, of bounded degree like the ring, needs far more than connectivity
    grid = [simulate(MODEL, None, {"people": 900, "link": 2.0 * t_n}, variant="grid_puzzle",
                     seed=s).scalars for s in range(10)]
    assert not any(r["solved"] for r in grid)


def test_power_law_people_graphs_fail_as_they_grow() -> None:
    """Proposition 1: a configuration-model people graph with P(k) ~ k^-alpha, alpha > 2,
    d_min = 3, solves a bounded-degree puzzle with a chance that goes to zero."""
    chances = []
    for n in (10, 20, 40, 100):
        runs = [simulate(MODEL, None, {"people": n}, variant="power_law_people",
                         seed=s).scalars for s in range(150)]
        chances.append(float(np.mean([r["solved"] for r in runs])))
    assert chances[0] > 0.8 and chances[-1] < 0.03
    assert all(b < a for a, b in pairwise(chances))
