"""Verification of PM-352 Social balance dynamics (triad-balance rule of
engine E1).

Source: Antal, Krapivsky, Redner, 'Dynamics of social balance on networks',
Phys. Rev. E 72, 036121 (2005), read as arXiv:cond-mat/0506476v1.  Local
triad dynamics: a random triad; type 1 -> 0 with probability p, type 1 -> 2
otherwise, type 3 -> 2.  Constrained triad dynamics: a random link flips if
that lowers the number of imbalanced triads, with probability 1/2 if it
keeps it.  One unit of time is L events.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.substrates import complete

_LINKS = list(combinations(range(4), 2))  # K4, links in the engine's order (u < v, sorted)
_TRI = [tuple(_LINKS.index(e) for e in combinations(t, 2)) for t in combinations(range(4), 3)]


def _imbalanced(s: tuple[int, ...]) -> list[int]:
    return [k for k, t in enumerate(_TRI) if sum(s[e] < 0 for e in t) % 2 == 1]


def _n_imb(s: tuple[int, ...]) -> int:
    return len(_imbalanced(s))


def _flip(s: tuple[int, ...], e: int) -> tuple[int, ...]:
    return (*s[:e], -s[e], *s[e + 1:])


def _moves(s: tuple[int, ...], p: Fraction, constrained: bool) -> dict[tuple[int, ...], float]:
    """Probabilities of the next different state, from the rules of Sec. II
    (events that change nothing are skipped: they do not change where the
    chain ends)."""
    moves: dict[tuple[int, ...], Fraction] = {}
    if constrained:
        for e in range(6):
            t = _flip(s, e)
            d = _n_imb(t) - _n_imb(s)
            w = Fraction(1) if d < 0 else (Fraction(1, 2) if d == 0 else Fraction(0))
            if w:
                moves[t] = moves.get(t, Fraction(0)) + w / 6
    else:
        for k in _imbalanced(s):
            tri = _TRI[k]
            neg = [e for e in tri if s[e] < 0]
            pos = [e for e in tri if s[e] > 0]
            if len(neg) == 1:
                opts = [(neg[0], p)] + [(e, (1 - p) / 2) for e in pos]
            else:
                opts = [(e, Fraction(1, 3)) for e in neg]
            for e, w in opts:
                t = _flip(s, e)
                moves[t] = moves.get(t, Fraction(0)) + w / 4
    total = sum(moves.values())
    return {t: float(w / total) for t, w in moves.items()}


def _final_law(p: Fraction, constrained: bool, start: tuple[int, ...]) -> dict[tuple[int, int], float]:
    """Law of (number of friendly links at the end, jammed) on K4: absorption
    probabilities of the chain, by solving the linear system."""
    states = list(product((-1, 1), repeat=6))
    moving = [s for s in states if _imbalanced(s) and _moves(s, p, constrained)]
    idx = {s: i for i, s in enumerate(moving)}
    outcomes = sorted({(sum(x > 0 for x in s), 0 if not _imbalanced(s) else 1)
                       for s in states if s not in idx})
    col = {o: j for j, o in enumerate(outcomes)}
    q = np.zeros((len(moving), len(moving)))
    r = np.zeros((len(moving), len(outcomes)))
    for s, i in idx.items():
        for t, w in _moves(s, p, constrained).items():
            if t in idx:
                q[i, idx[t]] += w
            else:
                r[i, col[(sum(x > 0 for x in t), 0 if not _imbalanced(t) else 1)]] += w
    x = np.linalg.solve(np.eye(len(moving)) - q, r)
    if start not in idx:
        return {(sum(v > 0 for v in start), 0 if not _imbalanced(start) else 1): 1.0}
    return {o: float(x[idx[start], j]) for o, j in col.items() if x[idx[start], j] > 1e-15}


@pytest.mark.parametrize(("p", "rho0", "variant"), [(Fraction(1, 3), 0.0, None), (Fraction(3, 4), 0.5, None),
                                                    (Fraction(1, 3), 0.5, "constrained")])
def test_local_dynamics_matches_the_exact_chain_on_four_nodes(p: Fraction, rho0: float,
                                                             variant: str | None) -> None:
    """On the complete graph of four nodes: the law of the final number of
    friendly links (6 for paradise, 3 or 2 for the two bipolar splits),
    against the exact absorption probabilities from every start."""
    if rho0 == 0.0:
        starts = {(-1,) * 6: 1.0}
    else:
        starts = {s: 1 / 64 for s in product((-1, 1), repeat=6)}
    exact: dict[tuple[int, int], float] = {}
    for s, w in starts.items():
        for key, q in _final_law(p, variant == "constrained", s).items():
            exact[key] = exact.get(key, 0.0) + w * q
    assert abs(sum(exact.values()) - 1) < 1e-12
    n = 40_000
    e = ensemble("PM-352", complete(4), n=n, seed=9, params={"p": float(p), "rho0": rho0},
                 variant=variant, max_steps=10_000)
    assert set(e.stop_reasons.tolist()) == {"absorbed"}
    pos = np.round(e.scalars["final_friendly_density"] * 6).astype(int)
    jam = e.scalars["jammed"]
    for (k, j), q in exact.items():
        share = float(np.mean((pos == k) & (jam == j)))
        assert abs(share - q) <= 5 * np.sqrt(q * (1 - q) / n) + 1e-9, (k, j, share, q)
    assert sum(float(np.mean((pos == k) & (jam == j))) for (k, j) in exact) == 1.0


@pytest.mark.parametrize("p", [0.2, 0.35])
def test_stationary_friendly_density_of_eq_8(p: float) -> None:
    """Fig. 2: on a complete graph of 64 nodes, the friendly density settles at
    rho_inf = 1 / (sqrt(3 (1 - 2p)) + 1), and the triad densities at the
    uncorrelated values of Eq. (7)."""
    rho_inf = analytic.balance_stationary_density(p)
    dens, triads = [], []
    for seed in range(4):
        r = simulate("PM-352", complete(64), params={"p": p, "rho0": 0.5}, seed=seed, max_steps=60)
        assert r.stop_reason == "step-limit"  # balance is not reached in this time
        dens.append(r.series["friendly link density"][20:].mean())
        triads.append([r.series[f"type {k} triangles"][20:].mean() for k in range(4)])
    assert abs(np.mean(dens) - rho_inf) < 0.015
    assert np.allclose(np.mean(triads, axis=0), analytic.balance_triad_densities(rho_inf), atol=0.02)


@pytest.mark.parametrize("p", [0.3, 0.5, 0.7])
def test_friendly_density_follows_eq_10_and_11(p: float) -> None:
    """From an all-hostile start (rho0 = 0, Fig. 3) on a complete graph of 128
    nodes the friendly density follows the rate equation (9); at p = 1/2 its
    solution is Eq. (11), 1 - 1/sqrt(1 + 2t)."""
    if p == 0.5:
        for t in (1.0, 3.0):
            assert abs(analytic.balance_density_ltd(t, 0.5, 0.0) - (1 - 1 / np.sqrt(1 + 2 * t))) < 1e-12
    runs = [simulate("PM-352", complete(128), params={"p": p, "rho0": 0.0}, seed=s, max_steps=4)
            for s in range(3)]
    for t in (1, 2, 4):
        got = np.mean([r.series["friendly link density"][t] for r in runs if r.t.size > t])
        assert abs(got - analytic.balance_density_ltd(float(t), p, 0.0)) < 0.02, (t, got)


def test_constrained_dynamics_follows_eq_24_and_ends_balanced() -> None:
    """Constrained dynamics on a complete graph of 128 nodes: from rho0 = 0.8
    only hostile links flip at first and rho(t) = 1 - (1 - rho0) e^-t (Eq.
    24), ending in paradise; from rho0 = 0 it ends bipolar: two groups,
    friendly inside, hostile between (Fig. 5)."""
    g = complete(128)
    r = simulate("PM-352", g, params={"rho0": 0.8}, variant="constrained", seed=1, max_steps=50)
    for t in (1, 2):
        assert abs(r.series["friendly link density"][t] - analytic.balance_density_ctd(t, 0.8)) < 0.02
    assert r.stop_reason == "absorbed" and r.scalars["paradise"] == 1
    for seed in (2, 3):
        r = simulate("PM-352", g, params={"rho0": 0.0}, variant="constrained", seed=seed, max_steps=200)
        assert r.stop_reason == "absorbed"
        if r.scalars["jammed"]:
            continue
        assert r.scalars["imbalanced_left"] == 0 and r.scalars["paradise"] == 0
        group = r.node["friendly_group"]
        assert len(set(group.tolist())) == 2
        u, v, s = r.events["link_u"], r.events["link_v"], r.events["final_sign"]
        assert np.all((group[u] == group[v]) == (s > 0))
        assert 0.3 < r.scalars["final_friendly_density"] < 0.7
