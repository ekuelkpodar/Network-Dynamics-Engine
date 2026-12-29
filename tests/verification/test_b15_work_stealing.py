"""PM-373, randomized work stealing.

Checked against R. D. Blumofe and C. E. Leiserson, J. ACM 46 (1999) 720-748:
every instruction runs exactly once and one processor runs the computation
serially in T_1 steps; the expected time is T_1/P + O(T_inf) (Theorem 13);
the expected number of steal attempts is O(P T_inf) (proof of Theorem 14);
the space is at most S_1 P (Theorem 5); each ready deque holds a chain of
parents (Lemma 4); and no schedule beats max(T_1/P, T_inf) (Section 2).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e9_work_stealing import Computation, WorkStealingSimulation
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-373")
SHAPES = (("balanced", 10, 2, 5), ("fibonacci", 16, 2, 5))


def _run(shape: str, depth: int, work: int, leaf: int, P: int, seed: int,
         audit: bool = False) -> tuple[WorkStealingSimulation, tuple[int, int, int]]:
    comp = Computation(shape, depth, work, leaf)
    sim = WorkStealingSimulation(comp, P, np.random.default_rng(seed), audit=audit)
    while not sim.done:
        sim.step()
    return sim, comp.measures()


def test_every_instruction_runs_once_and_one_processor_is_serial() -> None:
    """Section 2: T_1 is the work; a single processor never steals and finishes in T_1."""
    for shape, d, w, leaf in SHAPES:
        sim, (t1, _, s1) = _run(shape, d, w, leaf, 1, 0)
        assert sim.time == t1 and sim.steal_attempts == 0 and sim.max_live == s1
        for P in (4, 16):
            sim, (t1, _, _) = _run(shape, d, w, leaf, P, 1)
            assert sim.executed == t1 and sim.live == 0


def test_time_bound_theorem_13() -> None:
    """Theorem 13: E[T_P] = T_1/P + O(T_inf).  Over P = 2..64 the excess (T_P - T_1/P)/T_inf,
    averaged over seeds, stays below 2 and does not grow with P beyond a small constant."""
    for shape, d, w, leaf in SHAPES:
        for P in (2, 8, 32, 64):
            excess = []
            for seed in range(4):
                sim, (t1, tinf, _) = _run(shape, d, w, leaf, P, seed)
                excess.append((sim.time - t1 / P) / tinf)
            assert 0.0 <= np.mean(excess) < 2.0, (shape, P, excess)


def test_steal_attempts_are_order_p_times_critical_path() -> None:
    """Proof of Theorem 14 (and Lemma 12): E[steal attempts] = O(P T_inf); the ratio
    attempts/(P T_inf) stays bounded (below 3) as P grows from 4 to 64."""
    for shape, d, w, leaf in SHAPES:
        for P in (4, 16, 64):
            r = [(_run(shape, d, w, leaf, P, s)) for s in range(3)]
            ratio = np.mean([sim.steal_attempts / (P * m[1]) for sim, m in r])
            assert 0.0 < ratio < 3.0, (shape, P, ratio)


def test_space_at_most_s1_p_theorem_5() -> None:
    """Theorem 5: the live threads never exceed S_1 P (unit activation frames)."""
    for shape, d, w, leaf in SHAPES:
        for P in (2, 8, 32, 128):
            sim, (_, _, s1) = _run(shape, d, w, leaf, P, P)
            assert sim.max_live <= s1 * P, (shape, P, sim.max_live, s1)


def test_deques_hold_chains_of_parents_lemma_4() -> None:
    """Lemma 4: bottom to top, each thread in a deque is the parent of the one below it (and
    the bottom one the parent of the thread being worked on); checked at every step."""
    for shape, d, w, leaf in SHAPES:
        for P in (3, 16):
            sim, (t1, _, _) = _run(shape, d, w, leaf, P, 7, audit=True)
            assert sim.executed == t1


def test_greedy_lower_bounds() -> None:
    """Section 2: T_P >= T_1/P and T_P >= T_inf for every schedule; through the engine the
    default run finishes within those bounds plus the Theorem 13 slack."""
    r = simulate(MODEL, None, {}, seed=3)
    s = r.scalars
    assert r.stop_reason == "absorbed" and s["finished"]
    assert s["time"] >= max(s["work_T1"] / s["processors"], s["critical_path_Tinf"])
    assert s["time"] <= s["work_T1"] / s["processors"] + 2 * s["critical_path_Tinf"]
    assert s["instructions"] == s["work_T1"]
    f = simulate(MODEL, None, {"depth": 14}, variant="fibonacci", seed=1).scalars
    assert f["finished"] and f["max_space"] <= f["stack_depth_S1"] * f["processors"]
