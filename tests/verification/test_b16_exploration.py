"""PM-376, networked exploration and exploitation.

Checked against D. Lazer and A. Friedman, 'The network structure of
exploration and exploitation' (Administrative Science Quarterly 52 (2007)
667-694): NK scores are means of the bit contributions and the global
maximum is found (Appendix A); the totally connected network of 100 actors
beats the linear one early and loses to it in the long run, with the
crossover near t = 18 (Fig. 4); the totally connected network keeps one or
two solutions after the first round while the linear one keeps many
(Fig. 5); on a simple problem (K = 0) both find the global maximum, the
totally connected one sooner (Fig. 8); copying error (Fig. 11B) and lower
velocity (Fig. 10) raise the long-run score of the totally connected network.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e12_exploration import global_max, landscape, score
from unde.engines.stepped import generator
from unde.models.catalogue import SPECS
from unde.substrates import complete, path

MODEL = next(spec for spec in SPECS if spec.id == "PM-376")
RUNS = 40


def _curve(graph: object, params: dict[str, float], runs: int = RUNS,
           rounds: int = 200) -> np.ndarray:
    """Average score over ``runs`` runs for rounds 0..``rounds``; a run that has ended
    keeps its final value."""
    curves = []
    for seed in range(runs):
        r = simulate(MODEL, graph, params, seed=seed, max_time=rounds)
        c = np.asarray(r.series["average score"])[: rounds + 1]
        curves.append(np.pad(c, (0, rounds + 1 - c.size), mode="edge"))
    return np.mean(curves, axis=0)


def _final(graph: object, params: dict[str, float], runs: int = RUNS) -> float:
    return float(np.mean([simulate(MODEL, graph, params, seed=s).scalars["average_score"]
                          for s in range(runs)]))


def test_nk_scores_and_global_maximum() -> None:
    """Appendix A: the score is the mean of the N contributions, each looked up from the
    bit and its K partners; for K = 0 the global maximum takes each bit's better value."""
    rng = generator(4)
    links, table = landscape(12, 3, rng)
    x = int(rng.integers(0, 1 << 12))
    bits = [(x >> i) & 1 for i in range(12)]
    want = np.mean([table[i, sum(bits[links[i, j]] << j for j in range(4))] for i in range(12)])
    assert abs(score(x, links, table) - want) < 1e-12
    assert np.all(links[:, 0] == np.arange(12))
    assert all(len(set(row)) == 4 for row in links)
    best = max(score(y, links, table) for y in range(1 << 12))
    assert abs(global_max(links, table) - best) < 1e-12
    links0, table0 = landscape(10, 0, rng)
    assert abs(global_max(links0, table0) - table0.max(axis=1).mean()) < 1e-12


def test_fig_4_short_run_and_long_run() -> None:
    """Fig. 4 (N = 20, K = 5, 100 actors): the totally connected network leads early, the
    linear network ends well above it, and the linear one overtakes near t = 18."""
    full = _curve(complete(100), {})
    line = _curve(path(100), {})
    assert full[5] > line[5] + 0.15
    assert line[-1] > full[-1] + 0.15
    cross = int(np.argmax(line > full))
    assert 12 <= cross <= 25


def test_fig_5_diversity() -> None:
    """Fig. 5: after the first round the totally connected network holds one or two
    solutions; the linear network still holds many at t = 16."""
    full, line = [], []
    for seed in range(20):
        full.append(simulate(MODEL, complete(100), {}, seed=seed, max_time=1)
                    .scalars["unique_solutions"])
        line.append(simulate(MODEL, path(100), {}, seed=seed, max_time=16)
                    .scalars["unique_solutions"])
    assert np.mean(full) <= 2.0
    assert 10 <= np.mean(line) <= 30


def test_fig_8_simple_problem() -> None:
    """Fig. 8 (K = 0): both networks find the global maximum; the totally connected
    network gets there much faster."""
    full = _curve(complete(100), {"epistasis": 0}, runs=20)
    line = _curve(path(100), {"epistasis": 0}, runs=20)
    assert full[-1] == 1.0 and line[-1] == 1.0
    assert full[10] > line[10] + 0.2


def test_fig_11_copying_error_helps_in_the_long_run() -> None:
    """Fig. 11B: with 20% copying error the totally connected network ends higher than
    with perfect copying."""
    assert _final(complete(100), {"error": 0.2}) > _final(complete(100), {}) + 0.02


def test_fig_10_lower_velocity_helps_in_the_long_run() -> None:
    """Fig. 10: looking at contacts less often raises the long-run score of the totally
    connected network."""
    base = _final(complete(100), {})
    assert _final(complete(100), {"velocity": 0.1}) > base + 0.1
