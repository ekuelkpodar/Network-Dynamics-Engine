"""Verification of PM-446, adaptive human behaviour in an epidemic (Fenichel
et al., PNAS 108, 2011)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_adaptive import (
    adaptive_infected_value,
    adaptive_infection_probability,
    adaptive_susceptible_contacts,
    adaptive_utility,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-446")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(variant: str | None = None, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=0, max_steps=400, variant=variant)


def test_static_choices_and_r0() -> None:
    # u = (bC - C^2)^gamma peaks at C = b/2; the source's Rc0 = 2.5 and the infected-only R0 = 1.67.
    grid = np.linspace(0.01, 9.99, 9991)
    u = [adaptive_utility(c, 10.0, 0.25) for c in grid]
    assert abs(grid[int(np.argmax(u))] - 5.0) < 2e-3
    r = simulate(M, None, _params(), seed=0, max_steps=1)
    assert abs(r.scalars["classic_r0"] - 2.5) < 0.05
    assert abs(r.scalars["infected_r0"] - 1.67) < 0.03
    # Eq. 5 with everyone at the same contacts reduces to 1 - exp(-beta I C).
    p = adaptive_infection_probability(5.0, 5.0, 0.7, 0.2, 0.1, 5.0, 5.0, 0.0925)
    assert abs(p - (1 - math.exp(-0.0925 * 0.2 * 5.0))) < 1e-14


def test_eq_8_infected_value() -> None:
    uz, d, pz = 1.7, 0.99, 0.2
    assert adaptive_infected_value(0, uz, d, pz) == 0.0
    for n in (1, 5, 30):
        want = uz * sum(d**j * (1 - (1 - pz) ** j) for j in range(1, n + 1))
        assert abs(adaptive_infected_value(n, uz, d, pz) - want) < 1e-12
    # infinite-horizon closed form: uz (d/(1-d) - d(1-pz)/(1-d(1-pz)))
    inf = uz * (d / (1 - d) - d * (1 - pz) / (1 - d * (1 - pz)))
    assert abs(adaptive_infected_value(5000, uz, d, pz) - inf) < 1e-9


def test_choice_meets_the_bellman_equation() -> None:
    kw: dict[str, Any] = dict(b_s=10.0, b_i=6.67, b_z=10.0, gamma=0.25, discount=0.99986, beta=0.0925, v=0.1823)
    s, i, z = 0.8, 0.12, 0.08
    assert adaptive_susceptible_contacts(s, i, z, horizon=0, **kw) == 5.0  # no future to protect
    c = adaptive_susceptible_contacts(s, i, z, horizon=1, **kw)
    assert 0 < c < 5.0
    # With a one-day plan tomorrow's choice is 5, so V_s(1) = u(5) and V_i(1) = Eq. 8 over one day.
    pz = -math.expm1(-kw["v"])
    vs, vi = adaptive_utility(5.0, 10.0, 0.25), adaptive_infected_value(1, adaptive_utility(5.0, 10.0, 0.25),
                                                                       kw["discount"], pz)
    grid = np.linspace(0.001, 4.999, 49981)
    obj = [adaptive_utility(x, 10.0, 0.25) + kw["discount"] * (
        (1 - (p := adaptive_infection_probability(x, c, s, i, z, 3.335, 5.0, 0.0925))) * vs + p * vi)
        for x in grid]
    assert abs(grid[int(np.argmax(obj))] - c) < 2e-4
    # More disease around means fewer contacts.
    c12 = [adaptive_susceptible_contacts(1 - ii, ii, 0.0, horizon=12, **kw) for ii in (0.001, 0.01, 0.05, 0.1)]
    assert all(a > b for a, b in itertools.pairwise(c12))


def test_baseline_outbreak() -> None:
    r = _run()
    sc = r.scalars
    # Source: minimum susceptible contacts 3.65; about 64% infected (engine 71%, a logged gap).
    assert abs(sc["min_susceptible_contacts"] - 3.65) < 0.05
    assert 0.6 < sc["ever_infected"] < 0.75
    e = _run("ex-ante")
    # Source: about 90% infected when nobody adapts.
    assert abs(e.scalars["ever_infected"] - 0.90) < 0.03
    assert e.scalars["peak_prevalence"] > 2 * sc["peak_prevalence"]
    s, i, z = (np.asarray(r.series[k]) for k in ("susceptible", "infected", "recovered"))
    assert np.allclose(s + i + z, 1.0, atol=1e-12)
    assert np.all(np.diff(s) <= 1e-15)


def test_infected_who_do_not_respond() -> None:
    # Source: with b_i = b_z the infected do not cut back, the risk is higher and susceptibles cut
    # back harder (minimum 2.49 against 3.65; engine 2.76, a logged gap).
    base, same = _run(), _run(b_i=10.0)
    assert same.scalars["min_susceptible_contacts"] < base.scalars["min_susceptible_contacts"] - 0.6
    assert abs(same.scalars["min_susceptible_contacts"] - 2.49) < 0.35
    assert same.scalars["ever_infected"] > base.scalars["ever_infected"]


def test_planning_horizon_matters() -> None:
    # Fig. 2: the effect of the horizon on contacts and the epidemic peak is not monotonic.
    res = {t: _run(horizon=t).scalars for t in (0, 6, 12, 36, 200)}
    cmin = [res[t]["min_susceptible_contacts"] for t in (0, 6, 12, 36, 200)]
    peak = [res[t]["peak_prevalence"] for t in (0, 6, 12, 36, 200)]
    assert cmin[0] == 5.0
    assert cmin[2] < cmin[1] < cmin[0] and cmin[2] < cmin[3] < cmin[4]
    assert peak[2] < peak[1] < peak[0] and peak[2] < peak[3] < peak[4]
