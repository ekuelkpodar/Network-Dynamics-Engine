"""Verification of PM-567 Triadic percolation (triadic-percolation rule of
engine E1).

Source: Sun, Radicchi, Kurths, Bianconi, 'The dynamic nature of percolation
on networks with triadic interactions', Nat. Commun. 14, 1308 (2023).
"""

from __future__ import annotations

import numpy as np

from unde import analytic, simulate
from unde.substrates import erdos_renyi

_G = erdos_renyi(20_000, 30, seed=1)
_DEG = np.diff(np.asarray(_G.indptr)).astype(float)


def _late(model_params: dict[str, float], seed: int = 1, steps: int = 200) -> np.ndarray:
    r = simulate("PM-567", _G, seed=seed, max_steps=steps, **model_params)
    return np.asarray(r.events["R"][steps // 2:])


def test_without_regulation_it_is_bond_percolation() -> None:
    """With no negative and many (20) positive regulators every link is kept
    with probability p: the giant component is that of bond percolation
    (Eq. 2 with the regulation factor 1), zero below p = 1/<k>."""
    for p in (0.02, 0.05, 0.1):
        r = _late({"c_pos": 20.0, "c_neg": 0.0, "p": p})
        want = analytic.triadic_orbit(_DEG, 20.0, 0.0, p, 0.1, 200)[-1]
        assert abs(r.mean() - want) < 0.015
    assert _late({"c_pos": 20.0, "c_neg": 0.0, "p": 0.02}).max() < 0.01


def test_steady_state_matches_the_map_of_eq_2() -> None:
    """Fig. 4b, c (Poisson c = 30, c+ = 1.8, c- = 2.5): at large p the order
    parameter settles at the fixed point of the map; at small p it dies."""
    pars = {"c_pos": 1.8, "c_neg": 2.5}
    for p in (0.85, 0.95):
        r = _late({**pars, "p": p})
        want = analytic.triadic_orbit(_DEG, 1.8, 2.5, p, 0.1, 400)[-1]
        assert abs(r.mean() - want) < 0.015 and r.std() < 0.02
    assert _late({**pars, "p": 0.3}).max() < 0.01


def test_negative_regulation_gives_period_two_blinking() -> None:
    """Figs. 3 and 4: with negative regulators the giant component can blink,
    alternating between two sizes that the map of Eq. (2) predicts."""
    r = _late({"c_pos": 1.8, "c_neg": 2.5, "p": 0.5})
    hi, lo = np.maximum(r[0::2], r[1::2]), np.minimum(r[0::2], r[1::2])
    orbit = analytic.triadic_orbit(_DEG, 1.8, 2.5, 0.5, 0.1, 400)[-2:]
    assert abs(np.median(hi) - orbit.max()) < 0.02
    assert abs(np.median(lo) - orbit.min()) < 0.05
    assert np.all(hi - lo > 0.4)


def test_positive_regulation_alone_reaches_a_steady_state() -> None:
    """Fig. 6 (Poisson c = 4, c+ = 4, no negative regulators): R reaches a
    stationary value matching the theory."""
    g = erdos_renyi(10_000, 4, seed=2)
    deg = np.diff(np.asarray(g.indptr)).astype(float)
    for p in (0.4, 0.6, 0.9):
        r = simulate("PM-567", g, seed=3, max_steps=100, c_pos=4.0, c_neg=0.0, p=p).events["R"][50:]
        want = analytic.triadic_orbit(deg, 4.0, 0.0, p, 0.1, 400)[-1]
        assert r.std() < 0.02 and abs(r.mean() - want) < 0.03
