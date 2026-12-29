"""PM-356, fashion cycles from copying preferences (Model 1).

Checked against A. Acerbi, S. Ghirlanda and M. Enquist, 'The logic of
fashion cycles' (PLoS ONE 7 (2012) e32541): Eqs. 1-4 conserve the
population and sum to Eqs. 5 and 6; the preference never increases (Eq. 5);
the Fig. 2B start (u = 0.1, v = 0.15, w = 0.3, g(0) = 0.75, f(0) = 0.05)
gives a rise and fall of the trait, which eventually disappears; the
individual copying rule follows Eqs. 1-4; with little preference the trait
only declines.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e12_fashion import initial, rhs
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-356")
U, V, W = 0.1, 0.15, 0.3


def test_equations_conserve_population_and_give_eqs_5_and_6() -> None:
    """At random states the four rates sum to zero, g' = -(w-u) g x_T (Eq. 5) and
    f' = (w-u) x_P f - (v-u) x_0 x_T (Eq. 6)."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        x = rng.dirichlet(np.ones(4))
        u, v, w = np.sort(rng.random(3))[[0, 1, 2]]
        d = rhs(0.0, x, u, v, w)
        g, f = x[1] + x[3], x[2] + x[3]
        assert abs(d.sum()) < 1e-14
        assert abs(d[1] + d[3] + (w - u) * g * x[2]) < 1e-14
        assert abs(d[2] + d[3] - ((w - u) * x[1] * f - (v - u) * x[0] * x[2])) < 1e-14


def test_preference_never_increases() -> None:
    """Eq. 5: along the Fig. 2B run the preference frequency only falls."""
    r = simulate(MODEL, None, {}, seed=1, variant="ode", max_time=200)
    g = np.asarray(r.series["preference frequency g"])
    assert g.size > 100 and r.scalars["preference"] < 0.75
    assert np.all(np.diff(g) <= 1e-12)


def test_fig_2b_fashion_cycle() -> None:
    """Fig. 2B: from g(0) = 0.75, f(0) = 0.05 the trait rises well above its start, then
    falls towards zero, while the preference declines."""
    s = simulate(MODEL, None, {}, seed=1, variant="ode", max_time=400).scalars
    assert s["peak_trait"] > 0.5 and 10 < s["peak_time"] < 100
    assert s["trait"] < 1e-3


def test_agents_follow_equations_1_to_4() -> None:
    """The individual-level rule (one observation per individual per unit of time, features
    copied independently) follows Eqs. 1-4: with N = 20,000 the trait frequency stays
    within 0.05 of the equations over the cycle."""
    from scipy.integrate import solve_ivp

    sol = solve_ivp(rhs, (0, 60), initial(0.75, 0.05), args=(U, V, W), dense_output=True,
                    rtol=1e-9, atol=1e-12)
    r = simulate(MODEL, None, {"population": 20000}, seed=3, max_time=60)
    f_end = r.scalars["trait"]
    x60 = sol.sol(60.0)
    assert abs(f_end - (x60[2] + x60[3])) < 0.05
    assert abs(r.scalars["peak_trait"] - 0.657) < 0.05


def test_low_preference_gives_no_cycle() -> None:
    """Without enough initial preference the trait frequency steadily decreases (no rise
    and fall): with g(0) = f(0) = 0.05 the peak is the start."""
    s = simulate(MODEL, None, {"preference": 0.05, "trait": 0.05}, seed=1, variant="ode",
                 max_time=200).scalars
    assert s["peak_time"] == 0.0 and s["trait"] < 0.05
