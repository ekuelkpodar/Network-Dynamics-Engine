"""Verification of PM-489 Random-circuit operator spreading
(operator-spreading rule of engine E1).

Source: Nahum, Vijay, Haah, 'Operator spreading in random unitary
circuits', Phys. Rev. X 8, 021014 (2018), read as arXiv:1705.08975v2.
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, simulate
from unde.engines.e1_operator import layer_1d
from unde.engines.rng import seed_state


def test_average_profile_matches_the_exact_otoc_of_eq_48() -> None:
    """Eq. (48) gives the averaged OTOC exactly; it equals q^2/(q^2-1) times the
    mean occupation (Eq. 20). Checked at the sites where Eq. (48)'s sums run
    to whole numbers (t - x odd) and, by the mirror symmetry of the brickwork
    about x = -1/2, on the left; the operator lies in [-t, t - 1]."""
    q, t, side, runs = 2, 8, 41, 20_000
    o = side // 2
    acc = np.zeros(side)
    rng = seed_state(np.uint64(11))
    for _ in range(runs):
        n = np.zeros(side, np.int8)
        n[o] = 1
        lo = hi = o
        for layer in range(t):
            lo, hi = layer_1d(n, o, layer, lo, hi, 1.0 / (q * q + 1), rng)
        acc += n
    # the engine runs the same layers
    r = simulate("PM-489", seed=1, max_steps=t, L=side).node["occupied"]
    assert r.sum() > 0 and np.all(r[: o - t] == 0) and np.all(r[o + t:] == 0)
    c = acc / runs * q * q / (q * q - 1)
    assert c[o - t - 1] == 0 and c[o + t] == 0 and c[o - t] > 0
    for x in range(1, t, 2):
        want = analytic.operator_otoc_exact(x, t, q)
        assert abs(c[o + x] - want) < 0.015
        assert abs(c[o - 1 - x] - want) < 0.015


def test_front_moves_at_the_butterfly_speed_and_spreads_diffusively() -> None:
    """Eqs. (5), (6) and (26): the right end of the operator is a biased random
    walk with speed v_B = (q^2-1)/(q^2+1) and variance 2 D t."""
    for q, t in ((2, 300), (3, 200)):
        r = np.array([simulate("PM-489", seed=s, max_steps=t, L=801, q=q).scalars["right_front"]
                      for s in range(300)], float)
        v, d = analytic.operator_butterfly_speed(q), analytic.operator_diffusion_constant(q)
        assert abs(r.mean() - v * t) < 3.0
        assert abs(r.var() / (2 * d * t) - 1.0) < 0.25


def test_interior_saturates_at_the_equilibrium_occupation() -> None:
    """Sec. II A and III B: inside the operator the occupation settles at
    (q^2 - 1)/q^2, so the averaged OTOC is 1 there."""
    for q in (2, 3):
        vals = []
        for s in range(20):
            n = simulate("PM-489", seed=s, max_steps=300, L=801, q=q).node["occupied"]
            vals.append(n[400 - 60:400 + 60].mean())
        assert abs(np.mean(vals) - analytic.operator_saturated_density(q)) < 0.01
    n2 = np.mean([simulate("PM-489", variant="2d", seed=s, max_steps=200, L=301).node["occupied"]
                   .reshape(301, 301)[130:170, 130:170].mean() for s in range(5)])
    assert abs(n2 - 0.75) < 0.01


def test_front_in_two_dimensions_broadens_more_slowly() -> None:
    """Sec. III B and Fig. 8: in 2+1D the front along a diagonal roughens with
    the KPZ exponent beta = 1/3, slower than the diffusive t^(1/2) of 1+1D,
    while along a lattice axis (q = 2) it moves at the light-cone speed of
    2 sites per 4 layers and hardly roughens."""
    def spread(t: int, key: str) -> tuple[float, float]:
        r = np.array([simulate("PM-489", variant="2d", seed=s, max_steps=t, L=401).scalars[key]
                      for s in range(60)], float)
        return float(r.mean()), float(r.std())

    (_, d1), (_, d2) = spread(50, "diagonal_front"), spread(300, "diagonal_front")
    beta = math.log(d2 / d1) / math.log(6.0)
    assert 0.1 < beta < 0.42
    (m1, a1), (m2, a2) = spread(50, "right_front"), spread(300, "right_front")
    assert abs((m2 - m1) / 250 - 0.5) < 0.02
    assert a2 < 1.5 * a1
