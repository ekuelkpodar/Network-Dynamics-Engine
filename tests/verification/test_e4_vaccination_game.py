"""Verification of the vaccination game (PM-265) against Bauch and Earn,
'Vaccination and the theory of games', PNAS 101, 13391 (2004).  Equation and
table numbers are those of the authors' manuscript of 16 July 2004."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from unde import analytic, simulate


def test_vaccination_matches_the_dimensional_equations() -> None:
    """The engine integrates the dimensionless Eqs. 10-11.  The same epidemic
    from the source's Eqs. 7-9, in days, with a birth and death rate mu, a
    transmission rate beta and a recovery rate gamma, integrated by another
    solver, gives the same curves at the times t = tau / gamma."""
    gamma, f, r0, p = 1 / 13.0, 0.01, 8.0, 0.6
    mu = f * gamma                    # f = mu / gamma
    beta = r0 * (gamma + mu)          # R0 = beta / (gamma + mu)
    start = [0.3, 0.002]
    run = simulate("PM-265", R0=r0, f=f, uptake="given", p=p, initial=start, max_time=3000.0)

    def eqs_7_to_9(t: float, y: np.ndarray) -> list[float]:
        s, i, rec = y
        return [mu * (1 - p) - beta * s * i - mu * s,
                beta * s * i - gamma * i - mu * i,
                mu * p + gamma * i - mu * rec]

    days = np.asarray(run.t) / gamma
    ref = solve_ivp(eqs_7_to_9, (0.0, days[-1]), [*start, 1 - sum(start)], method="LSODA", t_eval=days,
                    rtol=1e-12, atol=1e-15)
    assert np.allclose(ref.y.sum(axis=0), 1.0, atol=1e-9)  # S + I + R = 1
    assert np.allclose(run.series["susceptible"], ref.y[0], rtol=1e-7, atol=0)
    assert np.allclose(run.series["infectious"], ref.y[1], rtol=1e-6, atol=0)
    assert min(run.series["infectious"]) < 1e-3 * max(run.series["infectious"])  # real outbreaks and troughs


@pytest.mark.parametrize(("r0", "risk"), [(10.0, 0.1), (5.0, 0.3), (20.0, 0.05), (2.0, 0.2)])
def test_vaccination_settles_on_the_endemic_state(r0: float, risk: float) -> None:
    """At the uptake the game predicts, the epidemic settles on the endemic state
    of Eqs. 13-14, and there the chance of infection of an unvaccinated person
    equals the relative risk r (Eq. 15 with p = P* of Eq. 17): the two options
    are equally good and the incentive to change is zero."""
    f = 0.02
    run = simulate("PM-265", R0=r0, r=risk, f=f, max_time=40000.0)
    uptake = 1 - 1 / (r0 * (1 - risk))                       # Eq. 17
    critical = 1 - 1 / r0                                     # Eq. 12
    assert run.scalars["uptake"] == pytest.approx(uptake, rel=1e-14)
    assert run.scalars["critical_coverage"] == pytest.approx(critical, rel=1e-14)
    assert 0 < uptake < critical
    assert run.series["susceptible"][0] == pytest.approx(1 / r0)          # start: endemic, nobody vaccinated
    assert run.series["infectious"][0] == pytest.approx(f * critical / (1 + f))
    assert run.series["infection_risk"][0] == pytest.approx(critical)     # pi_0 = 1 - 1/R0
    assert run.series["susceptible"][-1] == pytest.approx(1 - critical, rel=1e-8)             # Eq. 13
    assert run.series["infectious"][-1] == pytest.approx(f * (critical - uptake) / (1 + f), rel=1e-7)  # Eq. 14
    assert run.series["infection_risk"][-1] == pytest.approx(risk, rel=1e-7)
    assert run.series["vaccination_incentive"][-1] == pytest.approx(0.0, abs=1e-7)
    # a given uptake below the stable one leaves a positive incentive, one above a negative one
    for p, sign in ((0.5 * uptake, 1), (0.5 * (uptake + critical), -1)):
        other = simulate("PM-265", R0=r0, r=risk, f=f, uptake="given", p=p, max_time=40000.0)
        chance = 1 - 1 / (r0 * (1 - p))                       # Eq. 15
        assert other.series["infection_risk"][-1] == pytest.approx(chance, rel=1e-6)
        assert sign * other.series["vaccination_incentive"][-1] > 0
    # at or above the critical coverage the disease disappears (Eq. 12)
    gone = simulate("PM-265", R0=r0, r=risk, f=f, uptake="given", p=critical + 0.5 * (1 - critical),
                    max_time=40000.0)
    assert gone.series["infectious"][-1] < 1e-12
    assert gone.series["susceptible"][-1] == pytest.approx(0.5 * (1 - critical), rel=1e-8)


def _payoff(strategy: float, coverage: float, risk: float, r0: float) -> float:
    """Eq. 2 with the chance of infection of Eq. 15 (0 from the critical coverage on)."""
    chance = 1 - 1 / (r0 * (1 - coverage)) if coverage < 1 - 1 / r0 else 0.0
    return -risk * strategy - chance * (1 - strategy)


@pytest.mark.parametrize(("r0", "risk"), [(10.0, 0.1), (5.0, 0.5), (2.0, 0.3), (10.0, 0.95), (20.0, 1.3)])
def test_vaccination_equilibrium_is_the_stable_strategy(r0: float, risk: float) -> None:
    """The source's claims about P* (Eq. 17, or 0 when r >= pi_0), checked from
    the payoff of Eq. 2 directly: playing P* pays more than any other strategy
    Q whatever share of the population plays it (Nash equilibrium), and of two
    strategies on the same side of P* the nearer pays more (convergent
    stability).  For r > 0 it lies below the critical coverage."""
    best = analytic.vaccination_equilibrium_uptake(risk, r0)
    assert best == pytest.approx(1 - 1 / (r0 * (1 - risk)) if r0 * (1 - risk) > 1 else 0.0)
    assert best < analytic.vaccination_critical_coverage(r0)
    if best > 0:
        assert analytic.vaccination_infection_probability(best, r0) == pytest.approx(risk)
    grid = np.linspace(0.0, 1.0, 41)
    shares = (0.0, 0.2, 0.5, 0.9, 0.999)
    for q, eps in itertools.product(grid, shares):
        if abs(q - best) < 1e-12:
            continue
        cover = eps * best + (1 - eps) * q                                  # Eq. 3
        gain = _payoff(best, cover, risk, r0) - _payoff(q, cover, risk, r0)  # Eqs. 4-6
        assert gain > 0, (q, eps)
        assert analytic.vaccination_payoff_gain(best, q, eps, risk, r0) == pytest.approx(gain, abs=1e-14)
    for p, q in itertools.product(grid, grid):
        if (q < p <= best) or (best <= p < q):
            for eps in shares:
                cover = eps * p + (1 - eps) * q
                gain = _payoff(p, cover, risk, r0) - _payoff(q, cover, risk, r0)
                # the two strategies pay the same once the disease is gone at this coverage
                assert gain > 0 or (gain == pytest.approx(0.0, abs=1e-15) and cover >= 1 - 1 / r0
                                    and risk == 0), (p, q, eps)


@pytest.mark.parametrize("r0", [2.0, 5.0, 10.0, 20.0])
def test_vaccination_payoff_gains_of_table_1(r0: float) -> None:
    """Table 1: closed forms for the payoff gain of adopting the new equilibrium
    P' after the relative risk moves from r to r', when a share epsilon already
    has, and for the change of uptake P' - P.  Each of the four cases is
    compared with Eq. 6 evaluated directly from Eqs. 2, 3 and 15."""
    limit = 1 - 1 / r0                       # pi_0
    low = (0.05 * limit, 0.4 * limit, 0.9 * limit)
    high = (limit + 0.01, 1.0, 1.7)
    seen = set()
    for (old, new), eps in itertools.product(itertools.product(low + high, low + high), (0.0, 0.3, 0.8, 1.0)):
        if old == new:
            continue
        before = 1 - 1 / (r0 * (1 - old)) if old < limit else 0.0     # Eq. 17 or 'never vaccinate'
        after = 1 - 1 / (r0 * (1 - new)) if new < limit else 0.0
        cover = eps * after + (1 - eps) * before
        direct = _payoff(after, cover, new, r0) - _payoff(before, cover, new, r0)
        gain, change = analytic.vaccination_risk_change(old, new, r0, eps)
        assert gain == pytest.approx(direct, rel=1e-10, abs=1e-14), (old, new, eps)
        assert change == pytest.approx(after - before, rel=1e-12, abs=1e-15)
        if eps < 1 and not (old >= limit and new >= limit):
            assert gain > 0            # caption of Table 1: strictly positive for 0 <= epsilon < 1
        seen.add((old < limit, new < limit))
    assert len(seen) == 4
    # the source's remark on the third row: the gain vanishes as epsilon goes to 1 ...
    assert analytic.vaccination_risk_change(high[1], low[0], r0, 1.0)[0] == pytest.approx(0.0, abs=1e-15)
    # ... while during a scare (second row) it stays positive even at epsilon = 1
    assert analytic.vaccination_risk_change(low[0], high[1], r0, 1.0)[0] > 0


def test_vaccination_risk_thresholds() -> None:
    """Eq. 16 and Eq. 18: a mixed equilibrium exists exactly when R0 (1 - r) > 1;
    for r > 1 - 1/R0 nobody vaccinates, and a run then stays in the endemic
    state without vaccination.  With no perceived risk (r = 0) the equilibrium
    is the critical coverage (Fig. 1, left end of every curve)."""
    for r0 in (2.0, 5.0, 10.0, 20.0):
        limit = 1 - 1 / r0
        assert analytic.vaccination_equilibrium_uptake(0.0, r0) == pytest.approx(limit)
        assert analytic.vaccination_equilibrium_uptake(limit - 1e-9, r0) > 0
        assert analytic.vaccination_equilibrium_uptake(limit + 1e-9, r0) == 0.0
        assert analytic.vaccination_infection_probability(0.0, r0) == pytest.approx(limit)   # pi_0
        assert analytic.vaccination_infection_probability(limit, r0) == 0.0
    run = simulate("PM-265", R0=5.0, r=0.9, max_time=5000.0)   # 0.9 > 1 - 1/5
    assert run.scalars["uptake"] == 0.0
    assert np.ptp(run.series["susceptible"]) < 1e-9 and np.ptp(run.series["infectious"]) < 1e-12
    assert run.series["infection_risk"][-1] == pytest.approx(0.8)
    assert run.series["vaccination_incentive"][-1] == pytest.approx(-0.1)
    assert analytic.vaccination_endemic_state(0.0, 5.0, 0.001) == pytest.approx((0.2, 0.001 * 0.8 / 1.001))
