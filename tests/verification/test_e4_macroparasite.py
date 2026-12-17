"""The host-parasite models (PM-309) against their source: Anderson and May,
'Regulation and stability of host-parasite population interactions: I.
Regulatory processes', J. Anim. Ecol. 47, 219-247 (1978).

The source prints the equations (Eqs. 7-9, 13, 18-20), the moments it closes
them with (Appendix 1), the equilibria (Eqs. 10-11, 3.7-3.8, 3.24-3.26), a
conserved potential (Appendix 2), a potential and an eigenvalue equation for
all models (Appendix 3) and two simulated runs (Figs. 2 and 4) whose starting
values it does not give.  The checks use a right-hand side written here from
the printed equations in H and P (the library integrates ln H and P/H).
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import solve_ivp

from unde import analytic, simulate

# a, b, alpha, lambda, mu, H0 of the captions of Figs. 2 and 4
A, B, ALPHA, LAM, MU, H0 = 3.0, 1.0, 0.5, 6.0, 0.1, 10.0
FORMS = ("linear", "quadratic", "crowding")
SPREADS = (("negative-binomial", 2.0), ("negative-binomial", 8.0), ("poisson", 2.0),
           ("positive-binomial", 6.0), ("positive-binomial", 20.0))


def _moments(m: float, spread: str, k: float) -> tuple[float, float]:
    """E(i^2) and E(i^3) as printed in Appendix 1 (Eqs. 1.4a, 1.5, 1.9, 1.10, 1.14a, 1.15)."""
    if spread == "poisson":
        return m * m + m, m ** 3 + 3 * m * m + m
    if spread == "negative-binomial":
        return (m * m * (k + 1) / k + m,
                m ** 3 * (k + 1) * (k + 2) / k ** 2 + 3 * m * m * (k + 1) / k + m)
    return (m * m * (k - 1) / k + m,
            m ** 3 * (k - 1) * (k - 2) / k ** 2 + 3 * m * m * (k - 1) / k + m)


def _rhs(hosts: float, parasites: float, form: str, spread: str, k: float, alpha: float = ALPHA,
         lam: float = LAM, mu: float = MU) -> np.ndarray:
    """dH/dt and dP/dt as printed: Eqs. 7 and 8 (linear), 18 and 19 (quadratic), 7 and 20 (crowding)."""
    e2, e3 = _moments(parasites / hosts, spread, k)
    gain = lam * parasites * hosts / (H0 + hosts)
    if form == "linear":
        return np.array([(A - B) * hosts - alpha * parasites, gain - (B + mu) * parasites - alpha * hosts * e2])
    if form == "quadratic":
        return np.array([(A - B) * hosts - alpha * hosts * e2, gain - (mu + B) * parasites - alpha * hosts * e3])
    return np.array([(A - B) * hosts - alpha * parasites, gain - B * parasites - (mu + alpha) * hosts * e2])


def _run(form: str, spread: str, k: float, limit: float, **more: float):  # type: ignore[no-untyped-def]
    return simulate("PM-309", form=form, distribution=spread, clumping=k, max_time=limit, **more)


def test_basic_model_conserves_the_potential_of_appendix_2() -> None:
    """Eq. 2.1: V = e^(alpha P/H) (H0 + H)^lambda H^-(b + mu + alpha) P^(b - a) is
    constant along a solution of Eqs. 7 and 9, so the two populations go round a
    closed curve for ever ('neutrally stable', Fig. 2)."""
    for h_start, p_start in ((100.0, 200.0), (20.0, 60.0), (15.0, 300.0)):
        run = _run("linear", "poisson", 2.0, 45.0, hosts_0=h_start, parasites_0=p_start)
        h, p = run.series["hosts"], run.series["parasites"]
        log_v = (ALPHA * p / h + LAM * np.log(H0 + h) - (B + MU + ALPHA) * np.log(h) + (B - A) * np.log(p))
        assert np.ptp(log_v) < 1e-7 * abs(log_v[0])
        assert np.allclose(log_v, analytic.macroparasite_log_potential(h, p, A - B, ALPHA, B + MU + ALPHA,
                                                                        ALPHA, LAM, H0), rtol=1e-12)
        # the cycle neither grows nor shrinks: the first and the last third span the same range
        assert np.ptp(h[:67]) == pytest.approx(np.ptp(h[134:]), rel=0.02)
        assert run.scalars["late_hosts_range"] > 0.5 * np.ptp(h)
    assert np.allclose(run.series["mean_burden"], p / h, rtol=1e-12)


def test_basic_model_equilibrium_of_eqs_10_and_11() -> None:
    """Eq. 10: P*/H* = (a - b)/alpha; Eq. 11: H* = H0 (mu + alpha + a)/(lambda - (mu + alpha + a));
    Eq. 12: it exists only for lambda > mu + alpha + a.  For the parameters of
    Fig. 2: H* = 15 and P* = 60."""
    hosts = H0 * (MU + ALPHA + A) / (LAM - (MU + ALPHA + A))
    parasites = hosts * (A - B) / ALPHA
    assert (hosts, parasites) == pytest.approx((15.0, 60.0), rel=1e-12)
    assert analytic.macroparasite_equilibrium("linear", "poisson", A, B, ALPHA, LAM, MU, H0) == \
        pytest.approx((hosts, parasites), rel=1e-12)
    assert analytic.macroparasite_threshold("linear", "poisson", A, B, ALPHA, MU) == \
        pytest.approx(MU + ALPHA + A, rel=1e-14)
    assert np.max(np.abs(_rhs(hosts, parasites, "linear", "poisson", 2.0))) < 1e-10
    still = _run("linear", "poisson", 2.0, 30.0, hosts_0=hosts, parasites_0=parasites)
    assert np.max(np.abs(still.series["hosts"] - hosts)) < 1e-7
    assert np.max(np.abs(still.series["parasites"] - parasites)) < 1e-6
    assert still.scalars["equilibrium_hosts"] == pytest.approx(15.0)
    # a small displacement neither dies out nor grows: it turns at the frequency sqrt(B) of Eq. 3.18
    near = _run("linear", "poisson", 2.0, 40.0, hosts_0=hosts * 1.001, parasites_0=parasites)
    x = near.series["hosts"] - hosts
    ups = [i for i in range(1, len(x)) if x[i - 1] < 0 <= x[i]]
    crossing = [near.t[i - 1] - x[i - 1] * (near.t[i] - near.t[i - 1]) / (x[i] - x[i - 1]) for i in ups]
    _a, restoring = analytic.macroparasite_damping("linear", "poisson", A, B, ALPHA, LAM, MU, H0)
    assert np.mean(np.diff(crossing)) == pytest.approx(2 * math.pi / math.sqrt(restoring), rel=2e-3)
    assert np.max(np.abs(x[100:])) == pytest.approx(np.max(np.abs(x[:100])), rel=0.02)


def test_model_a_settles_at_the_equilibrium_of_fig_4() -> None:
    """Fig. 4 (model A, k = 2): 'The populations exhibit damped oscillations to
    globally stable equilibria'.  From Eqs. 7 and 13 (and Eqs. 3.7-3.8) the
    equilibrium is H* = H0 z/(lambda - z), z = mu + b + alpha + (a - b)(k + 1)/k,
    and P* = H* (a - b)/alpha: 32.86 and 131.4."""
    k = 2.0
    z = MU + B + ALPHA + (A - B) * (k + 1) / k
    hosts = H0 * z / (LAM - z)
    parasites = hosts * (A - B) / ALPHA
    assert (hosts, parasites) == pytest.approx((230.0 / 7.0, 920.0 / 7.0), rel=1e-12)
    for start in ((100.0, 200.0), (5.0, 1.0), (400.0, 4000.0)):
        run = _run("linear", "negative-binomial", k, 80.0, hosts_0=start[0], parasites_0=start[1])
        assert run.stop_reason == "time-limit"
        assert run.scalars["final_hosts"] == pytest.approx(hosts, rel=1e-8)
        assert run.scalars["final_parasites"] == pytest.approx(parasites, rel=1e-8)
        assert run.scalars["equilibrium_hosts"] == pytest.approx(hosts, rel=1e-12)
        assert run.scalars["late_hosts_range"] < 1e-5
    # the oscillation is damped: successive turning points of the hosts lie closer to H*
    fig = _run("linear", "negative-binomial", k, 15.0)
    h = fig.series["hosts"]
    turns = [abs(h[i] - hosts) for i in range(1, len(h) - 1) if (h[i] - h[i - 1]) * (h[i + 1] - h[i]) < 0]
    assert len(turns) >= 3 and all(later < earlier for earlier, later in pairwise(turns))
    # the level parts of the two curves of Fig. 4, read off the printed figure by eye: hosts
    # about 30, parasites about 125 (the axis has ticks every 200, so no better than +-15)
    assert abs(fig.scalars["final_hosts"] - 30.0) < 15.0 and abs(fig.scalars["final_parasites"] - 125.0) < 15.0


def test_eq_16_as_printed_contradicts_fig_4() -> None:
    """Eq. 16 of the main text prints lambda > mu + a + alpha + (a - b)(k + 1)/k.
    With the parameters of Fig. 4 that is 6.6 > lambda = 6: no equilibrium, yet
    Fig. 4 shows one.  Eqs. 7 and 13, and the source's own Eqs. 3.5 and 3.9, give
    b in place of a: 4.6.  The printed form also fails to return Eq. 12 for a
    Poisson distribution (k -> infinity); the derived form does."""
    printed = analytic.macroparasite_threshold_as_printed(A, B, ALPHA, MU, 2.0)
    derived = analytic.macroparasite_threshold("linear", "negative-binomial", A, B, ALPHA, MU, 2.0)
    assert printed == pytest.approx(6.6) and derived == pytest.approx(4.6)
    assert printed > LAM > derived
    c1, c2, c3, c4 = analytic.macroparasite_coefficients("linear", "negative-binomial", A, B, ALPHA, MU, 2.0)
    assert (c1, c2, c3, c4) == pytest.approx((A - B, ALPHA, B + MU + ALPHA, ALPHA * 1.5))   # Eqs. 3.3-3.6
    assert derived == pytest.approx(c3 + c1 * c4 / c2)                                         # Eq. 3.9
    # the right-hand side of the printed equations vanishes at a positive point
    point = analytic.macroparasite_equilibrium("linear", "negative-binomial", A, B, ALPHA, LAM, MU, H0, 2.0)
    assert point is not None and np.max(np.abs(_rhs(*point, "linear", "negative-binomial", 2.0))) < 1e-10
    # Poisson limit against Eq. 12, lambda > mu + alpha + a
    huge = 1e9
    assert analytic.macroparasite_threshold("linear", "negative-binomial", A, B, ALPHA, MU, huge) == \
        pytest.approx(MU + ALPHA + A, rel=1e-8)
    assert analytic.macroparasite_threshold_as_printed(A, B, ALPHA, MU, huge) == \
        pytest.approx(MU + ALPHA + A + (A - B), rel=1e-8)
    # between the two values the parasite does regulate the host
    between = _run("linear", "negative-binomial", 2.0, 400.0, parasite_birth=5.0)
    assert between.stop_reason == "time-limit" and between.scalars["late_hosts_range"] < 1e-6
    assert between.scalars["final_hosts"] == pytest.approx(H0 * 4.6 / (5.0 - 4.6), rel=1e-8)


def test_potential_of_appendix_3_falls_or_rises_as_stated() -> None:
    """Appendix 3: V = exp(c2 P/H) (H0 + H)^lambda P^-c1 H^(c1 - c3 - c1 c4/c2) changes
    at the rate (c2 - c4)(c1 - c2 P/H)^2 / c2 (relative to V): it falls for
    c4 > c2 (overdispersed model A, model C) and rises for c4 < c2."""
    for form, spread, k, sign in (("linear", "negative-binomial", 2.0, -1), ("crowding", "poisson", 2.0, -1),
                                  ("crowding", "negative-binomial", 4.0, -1),
                                  ("linear", "positive-binomial", 6.0, 1)):
        c1, c2, c3, c4 = analytic.macroparasite_coefficients(form, spread, A, B, ALPHA, MU, k)
        assert (c4 > c2) == (sign < 0)
        run = _run(form, spread, k, 2.0)          # 200 steps of 0.01
        h, p = run.series["hosts"], run.series["parasites"]
        log_v = analytic.macroparasite_log_potential(h, p, c1, c2, c3, c4, LAM, H0)
        assert np.all(sign * np.diff(log_v) > 0)
        rate = (c2 - c4) * (c1 - c2 * p / h) ** 2 / c2
        # Simpson's rule over the recorded steps
        dt = run.t[1] - run.t[0]
        integral = dt / 3.0 * (rate[0] + rate[-1] + 4.0 * rate[1:-1:2].sum() + 2.0 * rate[2:-1:2].sum())
        assert log_v[-1] - log_v[0] == pytest.approx(integral, rel=1e-5)


@pytest.mark.parametrize("form", FORMS)
def test_equilibria_are_fixed_points_of_an_independent_right_hand_side(form: str) -> None:
    """Eqs. 3.7-3.8 (models A and C, with Eqs. 3.3-3.6) and Eqs. 3.24-3.26 (model B):
    the printed equations vanish there, and a run started there does not move.
    Eq. 21 (model C) and Eq. 3.27 (model B) say when the point exists."""
    found = 0
    for spread, k in SPREADS:
        for alpha in (0.05, 0.14, 0.3, 0.5, 1.5):
            for lam in (6.0, 20.0):
                point = analytic.macroparasite_equilibrium(form, spread, A, B, alpha, lam, MU, H0, k)
                level = analytic.macroparasite_threshold(form, spread, A, B, alpha, MU, k)
                assert (point is not None) == (lam > level)
                q = {"negative-binomial": (k + 1) / k, "poisson": 1.0, "positive-binomial": (k - 1) / k}[spread]
                if form == "crowding":      # Eq. 21 as printed, with (1 + k)/k for the negative binomial
                    assert level == pytest.approx(B + MU + alpha + (alpha + MU) * (A - B) * q / alpha)
                if form == "quadratic" and spread == "negative-binomial":   # Eqs. 3.24 and 3.26 as printed
                    m_star = 0.5 * (k / (k + 1)) * (math.sqrt(1 + 4 * (A - B) * (k + 1) / (k * alpha)) - 1)
                    assert level == pytest.approx(MU + A + alpha + 2 * (A - B) / k
                                                  + ((2 * k + 1) / k) * alpha * m_star)
                if point is None:
                    continue
                found += 1
                hosts, parasites = point
                rates = _rhs(hosts, parasites, form, spread, k, alpha=alpha, lam=lam)
                assert np.max(np.abs(rates)) < 1e-9 * (hosts + parasites)
                if form != "quadratic":
                    assert parasites / hosts == pytest.approx((A - B) / alpha)      # Eqs. 10, 14 (as P*/H*), 3.7
    assert found >= 20
    for spread, k in (("negative-binomial", 8.0), ("poisson", 2.0)):
        alpha = 0.3
        point = analytic.macroparasite_equilibrium(form, spread, A, B, alpha, LAM, MU, H0, k)
        assert point is not None
        still = _run(form, spread, k, 20.0, pathogenicity=alpha, hosts_0=point[0], parasites_0=point[1])
        assert np.max(np.abs(still.series["hosts"] - point[0])) < 1e-6 * point[0]
        assert np.max(np.abs(still.series["parasites"] - point[1])) < 1e-6 * point[1]


@pytest.mark.parametrize("form", FORMS)
def test_eigenvalue_equation_against_a_numerical_jacobian(form: str) -> None:
    """Eq. 3.13, Lambda^2 + A Lambda + B = 0 with Eqs. 3.14-3.15 (models A, C) and
    3.28-3.29 (model B): A is minus the trace and B the determinant of the
    matrix of derivatives of the printed equations at the equilibrium."""
    checked = 0
    for spread, k in SPREADS:
        for alpha in (0.05, 0.14, 0.3, 0.5):
            point = analytic.macroparasite_equilibrium(form, spread, A, B, alpha, LAM, MU, H0, k)
            if point is None:
                continue
            hosts, parasites = point
            jac = np.zeros((2, 2))
            for j, (dh, dp) in enumerate(((1e-6 * hosts, 0.0), (0.0, 1e-6 * parasites))):
                jac[:, j] = (_rhs(hosts + dh, parasites + dp, form, spread, k, alpha=alpha)
                             - _rhs(hosts - dh, parasites - dp, form, spread, k, alpha=alpha)) / (2 * (dh + dp))
            damping, restoring = analytic.macroparasite_damping(form, spread, A, B, alpha, LAM, MU, H0, k)
            assert damping == pytest.approx(-np.trace(jac), rel=1e-6, abs=1e-7)
            assert restoring == pytest.approx(np.linalg.det(jac), rel=1e-6)
            assert restoring > 0                       # 'B is always positive'
            checked += 1
    assert checked >= 12


def test_model_b_is_stable_where_the_basic_model_cycles() -> None:
    """'random distributions of parasites may lead to globally stable equilibria'
    when the host's death rate rises with the square of its burden (model B),
    while the Basic model cycles.  Equilibrium from Eqs. 3.24-3.26 with
    k -> infinity: m* = (sqrt(1 + 4(a - b)/alpha) - 1)/2,
    zeta = mu + a + alpha + 2 alpha m*, H* = H0 zeta/(lambda - zeta)."""
    m_star = 0.5 * (math.sqrt(1 + 4 * (A - B) / ALPHA) - 1)
    zeta = MU + A + ALPHA + 2 * ALPHA * m_star
    hosts = H0 * zeta / (LAM - zeta)
    for start in ((100.0, 200.0), (10.0, 5.0)):
        run = _run("quadratic", "poisson", 2.0, 80.0, hosts_0=start[0], parasites_0=start[1])
        assert run.scalars["final_hosts"] == pytest.approx(hosts, rel=1e-8)
        assert run.scalars["final_mean_burden"] == pytest.approx(m_star, rel=1e-8)
        assert run.scalars["late_hosts_range"] < 1e-6
    cycle = _run("linear", "poisson", 2.0, 80.0)
    assert cycle.scalars["late_hosts_range"] > 100.0
    # the equilibrium exists for a smaller range of parameters than in model A (text to Fig. 7)
    for spread, k in SPREADS:
        assert (analytic.macroparasite_threshold("quadratic", spread, A, B, ALPHA, MU, k)
                > analytic.macroparasite_threshold("linear", spread, A, B, ALPHA, MU, k))


def _drift(form: str, spread: str, k: float, alpha: float, mu: float = MU) -> float:
    """Distance from the equilibrium late in a run started 1% beside it, over the distance early."""
    point = analytic.macroparasite_equilibrium(form, spread, A, B, alpha, LAM, mu, H0, k)
    assert point is not None
    run = simulate("PM-309", form=form, distribution=spread, clumping=k, pathogenicity=alpha,
                   parasite_death=mu, hosts_0=1.01 * point[0], parasites_0=point[1], max_time=30.0)
    x = np.abs(run.series["hosts"] - point[0])
    return float(x[150:].max() / x[:50].max())


def test_underdispersed_parasites_stability_conditions() -> None:
    """Positive binomial distribution.  Model A: 'can have no stable equilibrium'
    (Eq. 3.19).  Model C: stable if k' > (alpha + mu)/mu (Eq. 3.21).  Model B:
    stable if k' > 1.5 and 4 m* < k'(2k' - 3)/(k' - 1) (Eq. 3.30)."""
    for k in (6.0, 20.0):
        assert _drift("linear", "positive-binomial", k, ALPHA) > 2.0
    # model C with mu = 0.1, alpha = 0.5: the boundary is k' = 6
    assert _drift("crowding", "positive-binomial", 8.0, ALPHA) < 0.5
    assert _drift("crowding", "positive-binomial", 5.0, ALPHA) > 2.0
    assert _drift("crowding", "positive-binomial", 5.0, ALPHA, mu=0.2) < 0.5      # (0.5 + 0.2)/0.2 = 3.5
    # model B with k' = 6: 4 m* < 10.8
    for alpha, stable in ((0.14, False), (0.18, False), (0.3, True), (0.5, True)):
        point = analytic.macroparasite_equilibrium("quadratic", "positive-binomial", A, B, alpha, LAM, MU, H0, 6.0)
        assert point is not None
        assert (4.0 * point[1] / point[0] < 6.0 * 9.0 / 5.0) == stable
        drift = _drift("quadratic", "positive-binomial", 6.0, alpha)
        assert (drift < 1.0) == stable
    # overdispersed and random parasites: always stable in models B and C
    for form in ("quadratic", "crowding"):
        for spread, k in (("negative-binomial", 8.0), ("poisson", 2.0)):
            assert _drift(form, spread, k, 0.3) < 0.5
    # a run that leaves an unstable point ends early once the mean burden has run away
    away = _run("linear", "positive-binomial", 6.0, 60.0)
    assert away.stop_reason == "size-limit" and away.scalars["duration"] < 60.0


def test_unregulated_hosts_grow_and_the_mean_burden_falls() -> None:
    """Below the threshold 'the host population grows exponentially ... The
    parasite will also grow exponentially but at a slower rate than the host
    population and thus the mean number of parasites per host will tend to zero.'

    The run confirms this for lambda < a + mu + alpha (the threshold of the
    Basic model, Eq. 12).  Between that value and the larger threshold of
    models A, B and C the hosts also grow without bound, but more slowly than
    at a - b, and the mean burden tends to a positive constant (own algebra
    from the printed equations with H/(H0 + H) -> 1; the source does not
    mention this case)."""
    assert MU + ALPHA + A == pytest.approx(3.6)
    for form, spread, k, lam in (("linear", "negative-binomial", 2.0, 3.0), ("linear", "poisson", 2.0, 2.8),
                                 ("quadratic", "poisson", 2.0, 3.0), ("crowding", "negative-binomial", 4.0, 3.2)):
        run = _run(form, spread, k, 12.0, parasite_birth=lam)
        assert "equilibrium_hosts" not in run.scalars and run.scalars["regulation_threshold"] > lam
        h, p, m = run.series["hosts"], run.series["parasites"], run.series["mean_burden"]
        half = len(h) // 2
        assert np.all(np.diff(h[half:]) > 0) and np.all(np.diff(m[half:]) < 0)
        # with many hosts and few parasites per host the printed equations reduce to
        # dH/dt = (a - b) H and dP/dt = (lambda - b - mu - alpha) P
        span = run.t[-1] - run.t[-11]
        host_rate, parasite_rate = np.log(h[-1] / h[-11]) / span, np.log(p[-1] / p[-11]) / span
        assert host_rate == pytest.approx(A - B, rel=1e-2)
        assert parasite_rate == pytest.approx(lam - B - MU - ALPHA, rel=1e-2)
        assert 0 < parasite_rate < host_rate
        assert np.log(m[-11] / m[-1]) / span == pytest.approx(MU + ALPHA + A - lam, rel=1e-2)
    # the window between the two thresholds, models A and C: m -> (lambda - c3 - c1)/(c4 - c2)
    for form, k, alpha, lam in (("linear", 2.0, ALPHA, 4.0), ("crowding", 2.0, 0.14, 6.0)):
        c1, c2, c3, c4 = analytic.macroparasite_coefficients(form, "negative-binomial", A, B, alpha, MU, k)
        assert c3 + c1 < lam < c3 + c1 * c4 / c2
        burden = (lam - c3 - c1) / (c4 - c2)
        # many hosts from the start, so that H/(H0 + H) is 1 to within 0.001
        run = _run(form, "negative-binomial", k, 12.0, pathogenicity=alpha, parasite_birth=lam,
                   hosts_0=1e4, parasites_0=1e4)
        assert "equilibrium_hosts" not in run.scalars and run.stop_reason == "time-limit"
        h, m = run.series["hosts"], run.series["mean_burden"]
        # the burden approaches its limit at the rate (c4 - c2) times the limit: 0.4 for the
        # first case, which leaves e^-4.8 = 0.8% of the starting distance after 12 time units
        assert m[-1] == pytest.approx(burden, rel=1e-2)
        assert abs(m[-1] - burden) < abs(m[-41] - burden) < abs(m[-81] - burden)   # still closing in
        rate = np.log(h[-1] / h[-11]) / (run.t[-1] - run.t[-11])
        assert rate == pytest.approx(c1 - c2 * burden, rel=1e-2) and 0 < rate < A - B
    assert (LAM - 3.6) / (ALPHA * 1.5 - ALPHA) > 0 and (4.0 - 3.6) / (ALPHA * 1.5 - ALPHA) == pytest.approx(1.6)
    # left to run, the hosts reach the ceiling of the library and the run says so
    long = _run("linear", "negative-binomial", 2.0, 200.0, parasite_birth=4.0)
    assert long.stop_reason == "size-limit" and long.scalars["duration"] < 200.0
    assert long.scalars["final_hosts"] == pytest.approx(1e12, rel=1e-6)
    # without parasites the hosts grow at exactly a - b
    free = _run("linear", "negative-binomial", 2.0, 5.0, parasites_0=0.0)
    assert np.allclose(free.series["hosts"], 100.0 * np.exp((A - B) * free.t), rtol=1e-8)
    assert np.all(free.series["parasites"] == 0.0)


def test_moment_factors_against_the_distributions() -> None:
    """Appendix 1: E(i^2) = q2 m^2 + m and E(i^3) = q3 m^3 + 3 q2 m^2 + m, summed
    here over the probabilities of the three distributions."""
    i = np.arange(0, 4000, dtype=float)
    for spread, k, mean in (("negative-binomial", 2.0, 4.0), ("negative-binomial", 0.5, 3.0),
                            ("poisson", 1.0, 4.0), ("positive-binomial", 6.0, 4.0),
                            ("positive-binomial", 20.0, 1.5)):
        if spread == "negative-binomial":      # mean k p', variance k p'(1 + p')
            prob = stats.nbinom.pmf(i, k, k / (k + mean))
        elif spread == "poisson":
            prob = stats.poisson.pmf(i, mean)
        else:
            prob = stats.binom.pmf(i, int(k), mean / k)
        assert prob.sum() == pytest.approx(1.0, abs=1e-12)
        q2, q3 = analytic.macroparasite_moment_factors(spread, k)
        assert (prob * i ** 2).sum() == pytest.approx(q2 * mean ** 2 + mean, rel=1e-9)
        assert (prob * i ** 3).sum() == pytest.approx(q3 * mean ** 3 + 3 * q2 * mean ** 2 + mean, rel=1e-9)
        assert _moments(mean, spread, k) == pytest.approx((q2 * mean ** 2 + mean,
                                                          q3 * mean ** 3 + 3 * q2 * mean ** 2 + mean))


@pytest.mark.parametrize(("form", "spread", "k"), [("linear", "poisson", 2.0), ("linear", "negative-binomial", 2.0),
                                                  ("quadratic", "poisson", 2.0), ("quadratic", "negative-binomial", 8.0),
                                                  ("crowding", "positive-binomial", 8.0)])
def test_run_against_an_independent_integration_in_h_and_p(form: str, spread: str, k: float) -> None:
    """The printed equations in H and P, integrated here with another method
    (LSODA), against the library's run in ln H and P/H (the first two cases are
    the parameters of Figs. 2 and 4)."""
    run = _run(form, spread, k, 15.0)
    other = solve_ivp(lambda t, y: _rhs(y[0], y[1], form, spread, k), (0.0, 15.0), [100.0, 200.0],
                      method="LSODA", t_eval=run.t, rtol=1e-11, atol=1e-11)
    assert other.success
    assert np.allclose(run.series["hosts"], other.y[0], rtol=2e-6, atol=1e-7)
    assert np.allclose(run.series["parasites"], other.y[1], rtol=2e-6, atol=1e-7)
    assert run.series["hosts"][0] == pytest.approx(100.0) and run.series["parasites"][0] == pytest.approx(200.0)
