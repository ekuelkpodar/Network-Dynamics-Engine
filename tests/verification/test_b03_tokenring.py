"""Verification of PM-371 Self-stabilizing token ring (token-ring rule of
engine E1).

Source: E. W. Dijkstra, 'Self-stabilizing systems in spite of distributed
control', Comm. ACM 17, 643 (1974).
"""

from __future__ import annotations

import numpy as np

from unde import analytic, simulate
from unde.engines.e1_tokenring import FOUR, KSTATE, THREE, move, privileges

_VARIANTS = (None, "three-state", "four-state")


def test_every_solution_stabilizes_for_every_daemon_choice() -> None:
    """All three solutions are self-stabilizing for every daemon choice, from
    every state of small rings (checked exhaustively); for K-state machines
    K >= N suffices (Note 1), while K = N - 1 can fail."""
    for machine, n, k in (("k-state", 3, 4), ("k-state", 4, 4), ("k-state", 5, 5), ("three-state", 3, 0),
                          ("three-state", 6, 0), ("four-state", 3, 0), ("four-state", 6, 0)):
        ok, worst = analytic.token_ring_worst_case(machine, n, k)
        assert ok and worst > 0
    assert not analytic.token_ring_worst_case("k-state", 4, 3)[0]


def test_random_daemon_reaches_one_token_and_keeps_it() -> None:
    """From random starting states the engine's daemon always finds a
    privilege, reaches exactly one privilege, and keeps exactly one."""
    for variant in _VARIANTS:
        for seed in range(20):
            r = simulate("PM-371", None, seed=seed, max_steps=3_000, variant=variant)
            sc = r.scalars
            assert sc["min_privileges"] >= 1 and sc["legitimate"]
            assert 0 <= sc["moves_to_legitimate"] < 2_000
            p = r.events["privileges"][sc["moves_to_legitimate"]:]
            assert np.all(p == 1)


def test_the_token_visits_every_machine() -> None:
    """Requirements 3 and 4: in the legitimate regime the single privilege
    moves around the whole ring, so every machine moves again and again (in
    the four-state solution the token goes up and back down)."""
    for variant in _VARIANTS:
        r = simulate("PM-371", None, seed=3, max_steps=3_000, variant=variant, N=7)
        movers = r.events["mover"][r.scalars["moves_to_legitimate"]:]
        counts = np.bincount(movers, minlength=8)
        assert np.all(counts >= 20)


def test_engine_moves_match_the_rules() -> None:
    """The engine's privileges and moves agree with the independent
    transcription of the source's rules in token_ring_moves, state by state."""
    rng = np.random.default_rng(1)
    for machine, kind, n, k in (("k-state", KSTATE, 6, 7), ("three-state", THREE, 6, 3),
                                ("four-state", FOUR, 6, 2)):
        values = k if machine == "k-state" else (3 if machine == "three-state" else 2)
        for _ in range(300):
            s = rng.integers(0, values, n + 1)
            up = rng.integers(0, 2, n + 1) if machine == "four-state" else np.zeros(n + 1, np.int64)
            if machine == "four-state":
                up[0], up[-1] = 1, 0
            who, which = np.zeros(2 * n + 2, np.int64), np.zeros(2 * n + 2, np.int64)
            c = privileges(kind, s, up, k, who, which)
            got = set()
            for j in range(c):
                s2, up2 = s.copy(), up.copy()
                move(kind, s2, up2, k, who[j], which[j])
                got.add((tuple(int(x) for x in s2), tuple(int(x) for x in up2)))
            want = analytic.token_ring_moves(machine, n, k, (tuple(int(x) for x in s), tuple(int(x) for x in up)))
            assert c == len(want) and got == set(want)
