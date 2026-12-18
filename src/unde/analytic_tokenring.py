"""Results for PM-371 Self-stabilizing token ring (Dijkstra, Comm. ACM 17,
643 (1974)).

The source's claim is checked exhaustively for small rings: from every
state, whatever privilege the daemon selects, at least one privilege is
present, a legitimate state (exactly one privilege) is reached after
finitely many moves, and every move from a legitimate state gives a
legitimate state.  Written independently of the engine.
"""

from __future__ import annotations

import itertools
from functools import cache

__all__ = ["token_ring_moves", "token_ring_worst_case"]

State = tuple[tuple[int, ...], tuple[int, ...]]


def token_ring_moves(machine: str, n: int, k: int, state: State) -> list[State]:
    """The states that one move can lead to (one for each present privilege)."""
    s, up = state
    n1 = n + 1
    out: list[State] = []

    def put(i: int, v: int, u: int | None = None) -> None:
        s2 = list(s)
        s2[i] = v
        up2 = list(up)
        if u is not None:
            up2[i] = u
        out.append((tuple(s2), tuple(up2)))

    for i in range(n1):
        left, me, right = s[(i - 1) % n1], s[i], s[(i + 1) % n1]
        if machine == "k-state":
            if i == 0 and left == me:
                put(i, (me + 1) % k)
            elif i > 0 and left != me:
                put(i, left)
        elif machine == "three-state":
            if i == 0:
                if (me + 1) % 3 == right:
                    put(i, (me - 1) % 3)
            elif i == n:
                if left == right and (left + 1) % 3 != me:
                    put(i, (left + 1) % 3)
            else:
                if (me + 1) % 3 == left:
                    put(i, left)
                if (me + 1) % 3 == right:
                    put(i, right)
        else:
            if i == 0:
                if me == s[1] and not up[1]:
                    put(i, 1 - me)
            elif i == n:
                if me != s[n - 1]:
                    put(i, 1 - me)
            else:
                if me != s[i - 1]:
                    put(i, 1 - me, 1)
                if me == s[i + 1] and up[i] and not up[i + 1]:
                    put(i, me, 0)
    return out


def _states(machine: str, n: int, k: int) -> list[State]:
    n1 = n + 1
    if machine == "four-state":
        ups = [(1, *u, 0) for u in itertools.product((0, 1), repeat=n1 - 2)]
        return [(s, u) for s in itertools.product((0, 1), repeat=n1) for u in ups]
    values = k if machine == "k-state" else 3
    zero = tuple([0] * n1)
    return [(s, zero) for s in itertools.product(range(values), repeat=n1)]


def token_ring_worst_case(machine: str, n: int, k: int = 0) -> tuple[bool, int]:
    """Check self-stabilization of machines 0..n exhaustively.  Returns
    (True, worst number of moves to a legitimate state) if every state has
    a privilege, the legitimate states are closed under moves, and no run
    of illegitimate states goes on forever; otherwise (False, -1)."""
    states = _states(machine, n, k)
    nxt = {st: token_ring_moves(machine, n, k, st) for st in states}
    if any(not v for v in nxt.values()):
        return False, -1
    legit = {st for st, v in nxt.items() if len(v) == 1}
    if any(t not in legit for st in legit for t in nxt[st]):
        return False, -1
    on_path: set[State] = set()

    @cache
    def longest(st: State) -> int:
        if st in legit:
            return 0
        if st in on_path:
            raise RecursionError
        on_path.add(st)
        try:
            return 1 + max(longest(t) for t in nxt[st])
        finally:
            on_path.discard(st)

    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10 * len(states) + 1000))
    try:
        worst = max(longest(st) for st in states)
    except RecursionError:
        return False, -1
    finally:
        sys.setrecursionlimit(old)
    return True, worst
