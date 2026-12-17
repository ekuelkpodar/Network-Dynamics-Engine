"""The SIWR model (PM-267) against its source: Tien and Earn, 'Multiple
transmission pathways and disease dynamics in a waterborne pathogen model',
Bull. Math. Biol. 72, 1506-1533 (2010).  Equation numbers are that paper's.

The engine integrates the scaled system, Eq. 2.  It is compared with the
source's closed-form results, none of which the engine uses to advance the
state: the conserved quantity of the proof of Proposition 4, the final-size
relations (Eqs. 27 and 28), the initial growth rate (Eq. 9), the endemic state
(Eq. 8) and its global stability (Proposition 3), the reduction to the SIR
model (Eqs. 4 and 29) and the numbers printed with Figs. 2 and 3.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from unde import analytic, simulate
from unde.models import get

FIG2 = {"person_rate": 0.6217, "water_rate": 0.6217, "recovery_rate": 0.1340, "decay_rate": 0.0333}
FIG3 = {"person_rate": 0.1072, "water_rate": 0.1072, "recovery_rate": 0.0793, "decay_rate": 0.0333}


def _state(run: Any) -> np.ndarray:
    return np.column_stack([run.series[n] for n in ("susceptible", "infected", "water", "recovered")])


def test_conserved_quantity_of_proposition_4() -> None:
    """Without births, F = log s + (beta_I + beta_W) r / gamma - beta_W w / xi
    is constant along a solution, and s + i + r = 1."""
    p = {"person_rate": 0.3, "water_rate": 0.5, "recovery_rate": 0.2, "decay_rate": 0.07}
    run = simulate("PM-267", infected_0=0.02, water_0=0.4, recovered_0=0.1, max_time=150.0, **p)
    s, i, w, r = _state(run).T
    f = np.log(s) + (p["person_rate"] + p["water_rate"]) * r / p["recovery_rate"] - p["water_rate"] * w / p["decay_rate"]
    assert np.max(np.abs(f - f[0])) < 1e-8
    assert np.max(np.abs(s + i + r - 1.0)) < 1e-10
    assert np.all(np.diff(s) <= 1e-13) and np.all(np.diff(r) >= -1e-13)  # Lemma 2's monotone shares


def test_final_size_relation() -> None:
    """Proposition 4: for a newly invading pathogen (s0 -> 1, w0 -> 0) the
    share infected in all approaches the root Z of Z = 1 - exp(-R0 Z), Eq. 27,
    whatever the split between the two routes and whatever the decay rate."""
    for split, xi in ((1.0, 0.05), (0.5, 0.05), (0.0, 0.05), (0.5, 2.0)):
        beta, gamma = 0.5, 0.2
        run = simulate("PM-267", person_rate=split * beta, water_rate=(1 - split) * beta,
                       recovery_rate=gamma, decay_rate=xi, infected_0=1e-7, max_time=4000.0)
        z = analytic.siwr_final_size(beta / gamma)
        assert z == pytest.approx(1 - math.exp(-beta / gamma * z), abs=1e-13) and z > 0.8
        assert run.scalars["final_recovered"] == pytest.approx(z, abs=5e-7)
        assert run.scalars["final_infected"] < 1e-9 and run.scalars["final_water"] < 1e-9
    # with a finite start the exact relation of the proof holds instead of the limit
    run = simulate("PM-267", **FIG2, max_time=3000.0)
    exact = analytic.siwr_final_size(analytic.siwr_r0(0.6217, 0.6217, 0.1340), susceptible_0=0.99)
    assert run.scalars["final_recovered"] == pytest.approx(exact, abs=1e-9)
    assert run.scalars["final_size_predicted"] == pytest.approx(exact)
    # below the threshold there is no outbreak
    none = simulate("PM-267", person_rate=0.05, water_rate=0.05, recovery_rate=0.2, decay_rate=0.05,
                    infected_0=1e-6, max_time=4000.0)
    assert none.scalars["r0"] == pytest.approx(0.5) and none.scalars["final_recovered"] < 3e-6


def test_final_size_with_pathogen_in_the_water_at_the_start() -> None:
    """Remark 1, Eq. 28: nobody infected, pathogen in the water, s0 -> 1:
    Z = 1 - exp(-R0 Z - beta_W w0 / xi)."""
    beta_i, beta_w, gamma, xi, w0 = 0.2, 0.3, 0.25, 0.1, 0.05
    run = simulate("PM-267", person_rate=beta_i, water_rate=beta_w, recovery_rate=gamma, decay_rate=xi,
                   infected_0=0.0, water_0=w0, max_time=3000.0)
    z = run.scalars["final_recovered"]
    r0 = (beta_i + beta_w) / gamma
    assert z == pytest.approx(1 - math.exp(-r0 * z - beta_w * w0 / xi), abs=1e-9)
    assert z == pytest.approx(analytic.siwr_final_size(r0, water_term=beta_w * w0 / xi), abs=1e-9)
    # a subcritical pathogen still infects some people through the water it starts in
    sub = simulate("PM-267", person_rate=0.05, water_rate=0.1, recovery_rate=0.25, decay_rate=xi,
                   infected_0=0.0, water_0=w0, max_time=3000.0)
    zs = sub.scalars["final_recovered"]
    assert 0.01 < zs < 0.2 and zs == pytest.approx(1 - math.exp(-0.6 * zs - 0.1 * w0 / xi), abs=1e-9)


def test_initial_growth_rate_of_eq_9() -> None:
    """A small outbreak grows like exp(lambda t) with lambda of Eq. 9, and
    Eq. 12 recovers R0 from lambda."""
    for p in (FIG2, FIG3, {"person_rate": 0.0, "water_rate": 0.9, "recovery_rate": 0.3, "decay_rate": 0.4},
              {"person_rate": 0.5, "water_rate": 0.2, "recovery_rate": 0.3, "decay_rate": 0.05, "birth_rate": 0.01}):
        lam = analytic.siwr_growth_rate(p["person_rate"], p["water_rate"], p["recovery_rate"],
                                        p["decay_rate"], p.get("birth_rate", 0.0))
        horizon = 25.0 / lam  # i grows from 1e-14 by e^25: still below 1e-3
        run = simulate("PM-267", infected_0=1e-14, max_time=horizon, **p)
        t, i = run.t, run.series["infected"]
        late = slice(120, 201)  # after the slower mode has died away
        slope = np.polyfit(t[late], np.log(i[late]), 1)[0]
        assert slope == pytest.approx(lam, rel=2e-4)
        assert run.scalars["growth_rate"] == pytest.approx(lam)
        r0 = analytic.siwr_r0(p["person_rate"], p["water_rate"], p["recovery_rate"], p.get("birth_rate", 0.0))
        assert analytic.siwr_r0_from_growth(lam, p["person_rate"], p["recovery_rate"], p["decay_rate"],
                                            p.get("birth_rate", 0.0)) == pytest.approx(r0, rel=1e-12)
        # Eq. 11: at least as fast as the person-to-person route alone
        assert lam >= p["person_rate"] - p["recovery_rate"] - p.get("birth_rate", 0.0)


def test_endemic_state_of_eq_8_is_reached() -> None:
    """Proposition 3: with births and R0 > 1 every start with infection ends
    at (s*, i*, w*) = (1/R0, mu (1 - s*)/(gamma + mu), i*)."""
    p = {"person_rate": 0.3, "water_rate": 0.4, "recovery_rate": 0.15, "decay_rate": 0.1, "birth_rate": 0.02}
    s_star, i_star, w_star = analytic.siwr_endemic_state(0.3, 0.4, 0.15, 0.02)
    assert s_star == pytest.approx(0.17 / 0.7) and i_star == pytest.approx(0.02 * (1 - s_star) / 0.17)
    for start in ({"infected_0": 0.01}, {"infected_0": 0.5, "recovered_0": 0.4}, {"infected_0": 0.0, "water_0": 0.3}):
        run = simulate("PM-267", max_time=4000.0, **p, **start)
        assert run.scalars["final_susceptible"] == pytest.approx(s_star, abs=1e-9)
        assert run.scalars["final_infected"] == pytest.approx(i_star, abs=1e-9)
        assert run.scalars["final_water"] == pytest.approx(w_star, abs=1e-9)
    # R0 < 1: the disease-free state
    low = simulate("PM-267", max_time=4000.0, **{**p, "person_rate": 0.05, "water_rate": 0.05}, infected_0=0.3)
    assert low.scalars["final_susceptible"] == pytest.approx(1.0, abs=1e-9) and low.scalars["final_infected"] < 1e-9
    with pytest.raises(ValueError, match="endemic state exists"):
        analytic.siwr_endemic_state(0.05, 0.05, 0.15, 0.02)


def test_no_water_route_is_the_sir_model_and_fast_water_approaches_it() -> None:
    """Eq. 4: with beta_W = 0 the (s, i, r) part is the SIR model.  Eq. 29:
    for fast water dynamics the model approaches the SIR model with the
    transmission rate beta_I + beta_W, with an error of order 1/xi."""
    beta, gamma, mu = 0.5, 0.2, 0.01

    def sir(t: float, y: np.ndarray) -> list[float]:
        s, i, r = y
        return [mu - beta * s * i - mu * s, beta * s * i - gamma * i - mu * i, gamma * i - mu * r]

    times = np.linspace(0.0, 80.0, 201)
    ref = solve_ivp(sir, (0.0, 80.0), [0.99, 0.01, 0.0], method="LSODA", rtol=1e-11, atol=1e-13, t_eval=times).y
    alone = simulate("PM-267", person_rate=beta, water_rate=0.0, recovery_rate=gamma, decay_rate=0.3,
                     birth_rate=mu, max_time=80.0)
    assert np.max(np.abs(alone.series["infected"] - ref[1])) < 1e-8
    assert np.max(np.abs(alone.series["recovered"] - ref[2])) < 1e-8
    errors = []
    for xi in (10.0, 100.0, 1000.0):
        run = simulate("PM-267", person_rate=0.2, water_rate=0.3, recovery_rate=gamma, decay_rate=xi,
                       birth_rate=mu, max_time=80.0)
        errors.append(float(np.max(np.abs(run.series["infected"] - ref[1]))))
    assert errors[0] > 5 * errors[1] > 25 * errors[2] and errors[2] < 2e-4


def test_published_numbers_of_figs_2_and_3() -> None:
    """Section 4.2: 'R0 for the SIR model is much smaller than the SIWR R0
    value (4.5 vs. 9.3)' for Fig. 2; for Fig. 3 'SIR 2.6, SIWR 2.7' and
    infectious periods of '22.5 days vs. 12.6 days'.  The defaults are Fig. 2's."""
    assert round(analytic.siwr_r0(0.6217, 0.6217, 0.1340), 1) == 9.3
    assert round(0.6509 / 0.1431, 1) == 4.5
    assert round(analytic.siwr_r0(0.1072, 0.1072, 0.0793), 1) == 2.7
    assert round(0.1176 / 0.0445, 1) == 2.6
    assert round(1 / 0.0793, 1) == 12.6 and round(1 / 0.0445, 1) == 22.5
    defaults = {p.name: p.default for p in get("PM-267").params}
    assert {k: defaults[k] for k in FIG2} == FIG2
    assert (defaults["infected_0"], defaults["water_0"], defaults["recovered_0"], defaults["birth_rate"]) == (0.01, 0.0, 0.0, 0.0)
    run = simulate("PM-267", max_time=56.0)  # the figure's time span
    assert run.scalars["r0"] == pytest.approx(9.279, abs=1e-3)
    assert run.series["susceptible"][0] == 0.99 and run.series["infected"][0] == 0.01
    # the figures' point: the SIR curve the source fitted lies 'nearly on top of' the SIWR
    # curve of daily incidence (the daily change of r).  Measured here: the largest
    # difference is 1.3% of the peak for Fig. 2 and 4.5% for Fig. 3.
    for siwr, (beta, gamma), days_run, bound in ((FIG2, (0.6509, 0.1431), 56, 0.02),
                                                 (FIG3, (0.1176, 0.0445), 258, 0.05)):
        def sir(t: float, y: np.ndarray, beta: float = beta, gamma: float = gamma) -> list[float]:
            return [-beta * y[0] * y[1], beta * y[0] * y[1] - gamma * y[1], gamma * y[1]]

        days = np.arange(days_run + 1.0)
        fitted = solve_ivp(sir, (0.0, float(days_run)), [0.99, 0.01, 0.0], rtol=1e-10, atol=1e-12,
                           t_eval=days).y[2]
        whole = simulate("PM-267", max_time=float(days_run), **siwr)
        incidence_siwr = np.diff(np.interp(days, whole.t, whole.series["recovered"]))
        assert np.max(np.abs(incidence_siwr - np.diff(fitted))) < bound * incidence_siwr.max()


def test_water_route_slows_growth_at_fixed_r0() -> None:
    """Proposition 2: at fixed R0 > 1, moving transmission from the direct
    route to the water route lowers the growth rate.  Checked on the measured
    rise of the infected share, not on the formula."""
    reached = []
    for share_water in (0.0, 0.25, 0.5, 0.75, 1.0):
        run = simulate("PM-267", person_rate=0.6 * (1 - share_water), water_rate=0.6 * share_water,
                       recovery_rate=0.2, decay_rate=0.1, infected_0=1e-6, max_time=20.0)
        reached.append(run.scalars["final_infected"])
    assert all(a > b for a, b in pairwise(reached))
