"""Results for abstract argumentation (P. M. Dung, 'On the acceptability of
arguments and its fundamental role in nonmonotonic reasoning, logic
programming and n-person games', Artificial Intelligence 77, 321-357
(1995); PM-563).

An argumentation framework is given as a number of arguments n and a list
of attacks (a, b), meaning a attacks b; (a, a) is a self-attack.  Sets of
arguments are frozensets.  The enumerations are exhaustive and meant for
small frameworks.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable

__all__ = ["af_admissible", "af_characteristic", "af_complete_extensions", "af_conflict_free",
           "af_grounded_extension", "af_pollock_levels", "af_preferred_extensions",
           "af_stable_extensions", "af_uncontroversial", "af_well_founded", "stable_marriage_af"]

Attacks = Iterable[tuple[int, int]]


def _attackers(n: int, attacks: Attacks) -> list[set[int]]:
    att: list[set[int]] = [set() for _ in range(n)]
    for a, b in attacks:
        att[b].add(a)
    return att


def af_conflict_free(n: int, attacks: Attacks, s: Iterable[int]) -> bool:
    """Definition 5."""
    s = set(s)
    return not any(a in s and b in s for a, b in attacks)


def af_characteristic(n: int, attacks: Attacks, s: Iterable[int]) -> frozenset[int]:
    """Definition 16: F(S) = {A : every attacker of A is attacked by S}."""
    att = _attackers(n, attacks)
    s = set(s)
    hit = {b for b in range(n) if att[b] & s}
    return frozenset(a for a in range(n) if att[a] <= hit)


def af_admissible(n: int, attacks: Attacks, s: Iterable[int]) -> bool:
    """Definition 6 (2)."""
    attacks = list(attacks)
    s = frozenset(s)
    return af_conflict_free(n, attacks, s) and s <= af_characteristic(n, attacks, s)


def af_grounded_extension(n: int, attacks: Attacks) -> frozenset[int]:
    """Definition 20: the least fixed point of F, reached from the empty set."""
    attacks = list(attacks)
    s: frozenset[int] = frozenset()
    while True:
        t = af_characteristic(n, attacks, s)
        if t == s:
            return s
        s = t


def _subsets(n: int) -> Iterable[frozenset[int]]:
    for r in range(n + 1):
        for c in itertools.combinations(range(n), r):
            yield frozenset(c)


def af_complete_extensions(n: int, attacks: Attacks) -> list[frozenset[int]]:
    """Definition 23 / Lemma 24: conflict-free sets with E = F(E)."""
    attacks = list(attacks)
    return [s for s in _subsets(n) if af_conflict_free(n, attacks, s) and af_characteristic(n, attacks, s) == s]


def af_preferred_extensions(n: int, attacks: Attacks) -> list[frozenset[int]]:
    """Definition 7: maximal admissible sets."""
    attacks = list(attacks)
    adm = [s for s in _subsets(n) if af_admissible(n, attacks, s)]
    return [s for s in adm if not any(s < t for t in adm)]


def af_stable_extensions(n: int, attacks: Attacks) -> list[frozenset[int]]:
    """Definition 13: conflict-free sets that attack every argument outside them."""
    attacks = list(attacks)
    att = _attackers(n, attacks)
    return [s for s in _subsets(n) if af_conflict_free(n, attacks, s)
            and all(att[a] & s for a in range(n) if a not in s)]


def af_pollock_levels(n: int, attacks: Attacks, steps: int) -> list[frozenset[int]]:
    """Pollock's levels (Section 4.2): AR_0 = AR, AR_{k+1} = the arguments not
    attacked by AR_k."""
    att = _attackers(n, attacks)
    levels = [frozenset(range(n))]
    for _ in range(steps):
        levels.append(frozenset(a for a in range(n) if not att[a] & levels[-1]))
    return levels


def af_well_founded(n: int, attacks: Attacks) -> bool:
    """Definition 29 for a finite framework: the attack graph has no cycle."""
    att = _attackers(n, attacks)
    state = [0] * n

    def cyclic(v: int) -> bool:
        state[v] = 1
        for u in att[v]:
            if state[u] == 1 or (state[u] == 0 and cyclic(u)):
                return True
        state[v] = 2
        return False

    return not any(state[v] == 0 and cyclic(v) for v in range(n))


def af_uncontroversial(n: int, attacks: Attacks) -> bool:
    """Definition 32 (1): no argument B both indirectly attacks A (an attack
    chain of odd length from B to A) and indirectly defends A (a chain of
    even length, at least 2), for any A."""
    att = _attackers(n, attacks)
    for a in range(n):
        seen: set[tuple[int, int]] = set()
        stack = [(u, 1) for u in att[a]]
        while stack:
            v, p = stack.pop()
            if (v, p) in seen:
                continue
            seen.add((v, p))
            stack.extend((u, 1 - p) for u in att[v])
        if {v for v, p in seen if p == 1} & {v for v, p in seen if p == 0}:
            return False
    return True


def stable_marriage_af(men_prefs: list[list[int]], women_prefs: list[list[int]]) -> tuple[int, list[tuple[int, int]]]:
    """Section 3.2: arguments are the pairs (m, w), numbered m * n + w; (C, D)
    attacks (A, B) when A = C and A prefers D to B, or D = B and B prefers C
    to A.  Preference lists give partners best first."""
    n = len(men_prefs)
    rm = [{w: i for i, w in enumerate(p)} for p in men_prefs]
    rw = [{m: i for i, m in enumerate(p)} for p in women_prefs]
    attacks = []
    for m, w, c, d in itertools.product(range(n), repeat=4):
        if (c == m and d != w and rm[m][d] < rm[m][w]) or (d == w and c != m and rw[w][c] < rw[w][m]):
            attacks.append((c * n + d, m * n + w))
    return n * n, attacks
