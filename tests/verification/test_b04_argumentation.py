"""Verification of PM-563, Dung's abstract argumentation frameworks
(Artificial Intelligence 77, 321-357, 1995)."""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_argumentation import (
    af_admissible,
    af_characteristic,
    af_complete_extensions,
    af_conflict_free,
    af_grounded_extension,
    af_pollock_levels,
    af_preferred_extensions,
    af_stable_extensions,
    af_uncontroversial,
    af_well_founded,
    stable_marriage_af,
)
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-563")
A = list[tuple[int, int]]


def _run(n: int, attacks: A, variant: str | None = None) -> object:
    plain = [(a, b) for a, b in attacks if a != b]
    selfish = np.zeros(n)
    for a, b in attacks:
        if a == b:
            selfish[a] = 1
    e = np.asarray(plain, np.int64).reshape(-1, 2)
    g = StaticGraph.from_edges(n, e[:, 0], e[:, 1], directed=True)
    return simulate(M, g, {}, initial=selfish, seed=0, variant=variant)


def _ge(r: object) -> frozenset[int]:
    lab = r.node["label"]  # type: ignore[attr-defined]
    return frozenset(int(i) for i in np.flatnonzero(lab == 1))


def _random_af(n: int, p: float, rng: np.random.Generator, loops: bool = True) -> A:
    return [(a, b) for a in range(n) for b in range(n) if (a != b or loops) and rng.random() < (p if a != b else p / 3)]


def test_examples_of_the_source() -> None:
    """Examples 3, 8 and 21 (F(0) = {i2}, F^2(0) = {i1, i2}, which is the
    grounded and only preferred extension); the Nixon diamond (Examples 9
    and 22: grounded empty, two preferred and stable extensions); Lemma 15
    (a self-attacking argument: the empty set is preferred but not stable);
    and the closing example ({A, B}, {(A, A), (A, B)}) with an empty
    preferred extension."""
    i1, i2, a = 0, 1, 2
    ex = [(i1, a), (a, i1), (i2, a)]
    assert af_characteristic(3, ex, []) == {i2}
    assert af_characteristic(3, ex, [i2]) == {i1, i2}
    assert af_grounded_extension(3, ex) == {i1, i2} and af_preferred_extensions(3, ex) == [{i1, i2}]
    r = _run(3, ex)
    assert _ge(r) == {i1, i2} and list(r.events["level_size"]) == [0, 1, 2, 2]  # type: ignore[attr-defined]
    nixon = [(0, 1), (1, 0)]
    assert af_grounded_extension(2, nixon) == set() and _ge(_run(2, nixon)) == set()
    assert sorted(map(sorted, af_preferred_extensions(2, nixon))) == [[0], [1]]
    assert sorted(map(sorted, af_stable_extensions(2, nixon))) == [[0], [1]]
    assert sorted(map(sorted, af_complete_extensions(2, nixon))) == [[], [0], [1]]
    selfish = [(0, 0)]
    assert af_preferred_extensions(1, selfish) == [set()] and af_stable_extensions(1, selfish) == []
    assert _run(1, selfish).scalars["undecided"] == 1  # type: ignore[attr-defined]
    closing = [(0, 0), (0, 1)]
    assert af_preferred_extensions(2, closing) == [set()]
    assert _run(2, closing).scalars["undecided"] == 2  # type: ignore[attr-defined]


def test_engine_iterates_the_characteristic_function() -> None:
    """The engine's sets are F^k(0), growing (Lemma 19), conflict-free and
    admissible at every step (Lemma 18), and end at the least fixed point."""
    rng = np.random.default_rng(1)
    for _ in range(60):
        n = int(rng.integers(2, 40))
        att = _random_af(n, float(rng.uniform(0.02, 0.2)), rng)
        r = _run(n, att)
        s: frozenset[int] = frozenset()
        sizes = [0]
        while True:
            assert af_conflict_free(n, att, s) and af_admissible(n, att, s)
            t = af_characteristic(n, att, s)
            assert s <= t
            if t == s:
                break
            s = t
            sizes.append(len(s))
        assert _ge(r) == s == af_grounded_extension(n, att)
        assert list(r.events["level_size"])[:-1] == sizes  # type: ignore[attr-defined]
        lab = r.node["label"]  # type: ignore[attr-defined]
        hit = {b for a, b in att if a in s}
        assert {int(i) for i in np.flatnonzero(lab == -1)} == hit - s


def test_grounded_is_the_least_complete_extension() -> None:
    """Theorem 25: preferred extensions are complete; the grounded extension
    is the least complete extension; stable extensions are preferred
    (Lemma 15) and are the sets S = {A : A not attacked by S} (Lemma 14);
    complete extensions are the conflict-free fixed points (Lemma 24)."""
    rng = np.random.default_rng(2)
    for _ in range(80):
        n = int(rng.integers(1, 9))
        att = _random_af(n, float(rng.uniform(0.05, 0.5)), rng)
        comp = af_complete_extensions(n, att)
        pref = af_preferred_extensions(n, att)
        stab = af_stable_extensions(n, att)
        ge = af_grounded_extension(n, att)
        assert pref and all(p in comp for p in pref) and all(s in pref for s in stab)
        assert ge in comp and all(ge <= c for c in comp)
        for s in stab:
            assert s == {a for a in range(n) if not any(x in s for x, y in att if y == a)}
        assert _ge(_run(n, att)) == ge


def test_well_founded_frameworks_have_one_extension() -> None:
    """Theorem 30: a framework with no attack cycle has exactly one complete
    extension, which is grounded, preferred and stable."""
    rng = np.random.default_rng(3)
    for _ in range(60):
        n = int(rng.integers(1, 10))
        att = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.35]
        perm = rng.permutation(n)
        att = [(int(perm[a]), int(perm[b])) for a, b in att]
        assert af_well_founded(n, att)
        comp = af_complete_extensions(n, att)
        ge = af_grounded_extension(n, att)
        assert comp == [ge] and af_preferred_extensions(n, att) == [ge] and af_stable_extensions(n, att) == [ge]
        r = _run(n, att)
        assert _ge(r) == ge and r.scalars["undecided"] == 0  # type: ignore[attr-defined]


def test_uncontroversial_frameworks_are_coherent_and_relatively_grounded() -> None:
    """Theorem 33 (2): in an uncontroversial framework every preferred
    extension is stable and the grounded extension is their intersection.
    Uncontroversial frameworks with cycles (even cycles) are included."""
    rng = np.random.default_rng(4)
    seen = 0
    for _ in range(400):
        n = int(rng.integers(2, 9))
        att = _random_af(n, float(rng.uniform(0.05, 0.3)), rng, loops=False)
        if not af_uncontroversial(n, att):
            continue
        seen += 1
        pref = af_preferred_extensions(n, att)
        stab = af_stable_extensions(n, att)
        assert sorted(map(sorted, pref)) == sorted(map(sorted, stab))
        assert frozenset.intersection(*pref) == af_grounded_extension(n, att)
    assert seen > 50
    # even cycles are uncontroversial but not well-founded; odd cycles are controversial
    assert af_uncontroversial(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) and not af_well_founded(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    assert not af_uncontroversial(3, [(0, 1), (1, 2), (2, 0)])


def test_pollock_levels_sandwich_the_grounded_extension() -> None:
    """Lemma 46 and Theorem 47: AR_1 <= AR_3 <= ... <= GE <= ... <= AR_2 <=
    AR_0, AR_1 = F(0), and for a finite framework the odd levels reach the
    grounded extension; the engine's pollock variant ends there too."""
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(2, 30))
        att = _random_af(n, float(rng.uniform(0.03, 0.3)), rng)
        lv = af_pollock_levels(n, att, 2 * n + 4)
        ge = af_grounded_extension(n, att)
        assert lv[1] == af_characteristic(n, att, [])
        for k in range(0, len(lv) - 3, 2):
            assert lv[k + 2] <= lv[k] and lv[k + 1] <= lv[k + 3]
            assert lv[k + 1] <= ge <= lv[k]
        assert lv[-1] == ge or lv[-2] == ge
        r = _run(n, att, "pollock")
        assert _ge(r) == ge


def test_stable_marriages_are_stable_extensions() -> None:
    """Theorem 39: with arguments the pairs (m, w) and the attacks of Section
    3.2, the stable extensions are exactly the stable matchings."""
    rng = np.random.default_rng(6)
    for _ in range(15):
        n = 3
        mp = [list(rng.permutation(n)) for _ in range(n)]
        wp = [list(rng.permutation(n)) for _ in range(n)]
        size, att = stable_marriage_af(mp, wp)
        stab = {frozenset((a // n, a % n) for a in s) for s in af_stable_extensions(size, att)}
        rm = [{w: i for i, w in enumerate(p)} for p in mp]
        rw = [{m: i for i, m in enumerate(p)} for p in wp]
        matchings = set()
        for perm in itertools.permutations(range(n)):
            wife = dict(enumerate(perm))
            husband = {w: m for m, w in wife.items()}
            if not any(rm[m][w] < rm[m][wife[m]] and rw[w][m] < rw[w][husband[w]]
                       for m in range(n) for w in range(n)):
                matchings.add(frozenset(wife.items()))
        assert stab == matchings and matchings
