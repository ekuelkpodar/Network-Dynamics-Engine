"""Verification of PM-323, the integrodifference model of an invasion, against
Kot, Lewis, van den Driessche, Ecology 77, 2027 (1996).

Exact checks: linear growth with the normal kernel (a normal curve whose
variance grows by one kernel variance per generation) and with the Cauchy
kernel (the source's Eq. 23); one generation of the stepwise Allee growth
with the Laplace kernel (Eq. B.6).  Results of the source: the speeds of
Eqs. 13 and 9a-b, the acceleration that follows from Eq. 21, and the numbers
printed in the captions of Figs. 7 and 9.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from unde import analytic, simulate
from unde.engines.e4_dispersal import dispersal_kernel, disperse, trapezoid_weights

R0, ALPHA, LAPLACE_B, NORMAL_B = 10.0, 6.730678, 27.8, 608.1  # Figs. 1 and 2, Eq. 20
N0, THRESHOLD = 50.0 / 32767.0, 0.05                           # captions of Figs. 2 and 3


def test_linear_growth_with_normal_kernel_is_a_widening_normal_curve() -> None:
    """Convolving normal curves adds their variances: after t generations of
    linear growth from a point source, N_t(x) = N0 R0^t sqrt(b / (pi t)) exp(-b x^2 / t)."""
    for t in (1, 5):
        run = simulate("PM-323", growth="linear", kernel="normal", domain_length=4.0,
                       grid_points=2049, source_strength=3.0, max_steps=t)
        x, density = run.events["position"], run.events["density"]
        exact = 3.0 * R0 ** t * math.sqrt(NORMAL_B / (math.pi * t)) * np.exp(-NORMAL_B * x * x / t)
        near = np.abs(x) < 0.3
        assert np.allclose(density[near], exact[near], rtol=1e-9, atol=0.0)
        assert run.scalars["final_total_population"] == pytest.approx(3.0 * R0 ** t, rel=1e-9)


def test_linear_growth_with_cauchy_kernel_follows_equation_23() -> None:
    beta, t, strength, level = 0.036, 4, 1.0, 100.0
    run = simulate("PM-323", growth="linear", kernel="cauchy", cauchy_beta=beta, grid_points=8193,
                   source_strength=strength, extent_threshold=level, max_steps=t)
    x, density = run.events["position"], run.events["density"]
    exact = beta * t / (math.pi * (beta * beta * t * t + x * x)) * strength * R0 ** t  # Eq. 23
    near = np.abs(x) < 5.0
    # what is lost beyond the ends of the domain (25 km away) is below 1e-4 of these values
    assert np.allclose(density[near], exact[near], rtol=1e-4, atol=0.0)
    # Eq. 24, the extent; the grid spacing is 0.006 km
    eq24 = math.sqrt(beta * t * strength * R0 ** t / (math.pi * level) - beta * beta * t * t)
    assert analytic.invasion_extent_cauchy(t, R0, beta, strength, level) == pytest.approx(eq24)
    assert run.scalars["final_extent"] == pytest.approx(eq24, abs=2e-4)


@pytest.mark.parametrize(("kernel", "scale"), [("normal", NORMAL_B), ("laplace", LAPLACE_B)],
                         ids=["normal", "laplace"])
def test_constant_speeds_of_equations_13_and_9(kernel: str, scale: float) -> None:
    speed = analytic.invasion_speed(kernel, R0, scale)
    if kernel == "normal":
        # Eq. 13 with sigma^2 = 1 / (2 b)
        assert speed == pytest.approx(math.sqrt(1.0 / (2.0 * scale)) * math.sqrt(2.0 * math.log(R0)))
    else:
        # Eqs. 9a-b with M(s) = b^2 / (b^2 - s^2), solved here by bisection on s
        lo, hi = 0.0, scale
        for _ in range(200):
            s = 0.5 * (lo + hi)
            m, dm = scale ** 2 / (scale ** 2 - s * s), 2 * s * scale ** 2 / (scale ** 2 - s * s) ** 2
            lo, hi = (s, hi) if math.exp(s * dm / m) / m < R0 else (lo, s)
        assert speed == pytest.approx(dm / m, rel=1e-9)
    # the source's grid spacing (50 km / 32 767) on half its domain, 60 generations
    run = simulate("PM-323", kernel=kernel, domain_length=25.0, grid_points=16385, max_steps=60)
    assert run.stop_reason == "step-limit"
    advance = run.series["advance"]
    gap = speed - advance
    # a front of this kind approaches its speed from below, with a gap that shrinks in
    # proportion to 1/t
    assert np.all(gap[10:] > 0) and np.all(np.diff(advance[10:]) > 0)
    assert gap[60] / speed < 0.008
    assert gap[30] / gap[60] == pytest.approx(2.0, rel=0.05)
    assert abs(run.scalars["last_acceleration"]) < 1e-4 * speed * 10


def test_root_exponential_kernel_accelerates_as_equation_21() -> None:
    """Eq. 21: x_t = [t ln R0 + ln(alpha^2 N0 / (4 threshold))]^2 / alpha^2, so
    alpha sqrt(x_t) rises by ln R0 per generation and the advance per
    generation grows by 2 (ln R0 / alpha)^2 every generation.  Only this rate
    is checked: the constant inside the bracket depends on how the point
    source is put on the grid, which the source does not say (REGISTRY_ISSUES
    15.C.3)."""
    rate = 2.0 * (math.log(R0) / ALPHA) ** 2
    # 20 generations need a longer domain than the source's; twice its grid spacing
    run = simulate("PM-323", domain_length=100.0, grid_points=32769, max_steps=20)
    assert run.stop_reason == "step-limit"
    extent = run.series["extent"]
    second = np.diff(extent, 2)[11:]  # the change of the advance, generations 13 to 20
    assert np.all(np.abs(second / rate - 1.0) < 0.02)
    # it overshoots the rate by 1.6 % at generation 14 and closes in on it from then on
    assert np.all(np.diff(second[1:]) < 0) and second[-1] > rate
    assert second[-1] / rate - 1.0 < 0.007
    # alpha sqrt(x_t) rises by a little less than ln R0 per generation, ever closer to it
    rise = np.diff(ALPHA * np.sqrt(extent[12:])) / math.log(R0)
    assert np.all(rise < 1.0) and np.all(np.diff(rise) > 0)
    assert rise[0] > 0.985 and rise[-1] > 0.997
    # the source's own grid and 12 generations (Fig. 2, model 4; the default run)
    fig2 = simulate("PM-323")
    assert fig2.stop_reason == "step-limit" and fig2.scalars["generations"] == 12
    assert np.all(np.diff(fig2.series["advance"][3:]) > 0), "the invasion accelerates throughout"
    assert fig2.scalars["last_acceleration"] == pytest.approx(rate, rel=0.02)
    eq21 = (12 * math.log(R0) + math.log(ALPHA ** 2 * N0 / (4 * THRESHOLD))) ** 2 / ALPHA ** 2
    assert analytic.invasion_extent_root_exponential(12, R0, ALPHA, N0, THRESHOLD) == pytest.approx(eq21)
    # a kernel with an exponential tail does not accelerate
    steady = simulate("PM-323", kernel="laplace")
    assert abs(steady.scalars["last_acceleration"]) < 0.01 * rate


def _allee(half: float, steps: int, **more: float) -> object:
    # grid spacing 1 km / 32 768
    return simulate("PM-323", growth="allee-step", kernel="laplace", start="interval",
                    initial_half_range=half, domain_length=1.0, grid_points=32769, max_steps=steps,
                    **more)


def test_allee_step_follows_appendix_b() -> None:
    half, share, b = 0.0688, 0.2, LAPLACE_B  # captions of Figs. 7 and 9
    run = _allee(half, 1)
    x, density = run.events["position"], run.events["density"]  # type: ignore[attr-defined]
    # Eq. B.6 with K = 1
    inside = 1.0 - np.exp(-b * half) * np.cosh(b * x)
    outside = np.sinh(b * half) * np.exp(-b * np.abs(x))
    exact = np.where(np.abs(x) < half, inside, outside)
    assert np.abs(density - exact).max() < 5e-4
    # Eq. B.8
    nxt = math.log(math.sinh(b * half) / share) / b
    assert analytic.allee_laplace_next_range(half, share, b) == pytest.approx(nxt)
    assert run.scalars["final_extent"] == pytest.approx(nxt, abs=5e-5)  # type: ignore[attr-defined]


def test_allee_numbers_of_figures_7_and_9() -> None:
    share, b = 0.2, LAPLACE_B
    # caption of Fig. 7: 'Δx = −0.0330 km, F(0) = 0.5, and 2x_c = 0.0184 km'
    assert round(analytic.allee_spread_per_generation("laplace", share, b), 4) == 0.0330
    assert analytic.kernel_cdf("laplace", 0.0, b) == 0.5
    assert round(analytic.allee_critical_range("laplace", share, b), 4) == 0.0184
    # caption of Fig. 9: 'The spatial extent x_t was chosen to be 0.0688 km, and thus
    # x_(t+1) = 0.101 km'
    assert round(analytic.allee_laplace_next_range(0.0688, share, b), 3) == 0.101
    run = _allee(0.0688, 10)
    extent = run.series["extent"]  # type: ignore[attr-defined]
    assert round(float(extent[1]), 3) == 0.101
    # the simulated range follows the map of Eq. B.8 generation by generation ...
    expected = [0.0688]
    for _ in range(10):
        expected.append(analytic.allee_laplace_next_range(expected[-1], share, b))
    assert np.allclose(extent, expected, atol=1e-4)
    # ... and its advance settles on the 0.0330 km per generation of Fig. 7
    assert round(float(run.series["advance"][-1]), 4) == 0.0330  # type: ignore[attr-defined]
    # an Allee threshold above half the capacity: the range retreats (Eq. 27)
    assert analytic.allee_spread_per_generation("laplace", 0.7, b) == pytest.approx(
        -math.log(0.5 / 0.3) / b)
    back = _allee(0.2, 3, allee_threshold=0.7)
    assert np.allclose(back.series["advance"][1:],  # type: ignore[attr-defined]
                       analytic.allee_spread_per_generation("laplace", 0.7, b), atol=1e-4)


def test_allee_critical_range_decides_success() -> None:
    critical = 0.5 * analytic.allee_critical_range("laplace", 0.2, LAPLACE_B)
    assert critical == pytest.approx(0.5 * math.log(1.0 / 0.6) / LAPLACE_B)  # F(2 x_c) = 0.7
    wide = _allee(1.1 * critical, 8)
    assert wide.stop_reason == "step-limit"  # type: ignore[attr-defined]
    assert np.all(np.diff(wide.series["extent"]) > 0)  # type: ignore[attr-defined]
    narrow = _allee(0.9 * critical, 8)
    assert narrow.stop_reason == "absorbed"  # type: ignore[attr-defined]
    assert narrow.scalars["final_total_population"] == 0.0  # type: ignore[attr-defined]
    # an Allee threshold above half the capacity: no range is wide enough
    with pytest.raises(ValueError, match="critical range"):
        analytic.allee_critical_range("laplace", 0.6, LAPLACE_B)


@pytest.mark.parametrize(("kernel", "scale"), [("normal", NORMAL_B), ("laplace", LAPLACE_B),
                                               ("root-exponential", ALPHA), ("cauchy", 0.036)],
                         ids=["normal", "laplace", "root-exponential", "cauchy"])
def test_kernels_are_probability_densities(kernel: str, scale: float) -> None:
    def k(v: float) -> float:
        return float(dispersal_kernel(kernel, v, scale))

    for upper in (0.01, 0.05, 0.3):
        part = quad(k, 0.0, upper, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
        cdf = analytic.kernel_cdf(kernel, upper, scale)
        assert part == pytest.approx(cdf - 0.5, abs=1e-10)
        assert analytic.kernel_cdf(kernel, -upper, scale) == pytest.approx(1.0 - cdf, abs=1e-12)
    assert k(0.02) == k(-0.02)
    assert analytic.kernel_cdf(kernel, 1e9, scale) == pytest.approx(1.0, abs=1e-9)
    # the formulas of the source at one point
    v = 0.03
    by_hand = {"normal": math.sqrt(scale / math.pi) * math.exp(-scale * v * v),
               "laplace": 0.5 * scale * math.exp(-scale * v),
               "root-exponential": 0.25 * scale ** 2 * math.exp(-scale * math.sqrt(v)),
               "cauchy": scale / (math.pi * (scale ** 2 + v * v))}[kernel]
    assert k(v) == pytest.approx(by_hand, rel=1e-14)


def test_dispersal_is_the_trapezoidal_sum() -> None:
    """The dispersal step against the double sum written out."""
    n, dx = 41, 0.01
    rng = np.random.default_rng(5)
    grown = rng.uniform(0.0, 1.0, n)
    weights = trapezoid_weights(n, dx)
    assert weights.sum() == pytest.approx((n - 1) * dx)
    kernel = dispersal_kernel("laplace", np.arange(-(n - 1), n) * dx, LAPLACE_B)
    x = np.arange(n) * dx
    by_hand = [sum(weights[j] * 0.5 * LAPLACE_B * math.exp(-LAPLACE_B * abs(x[i] - x[j])) * grown[j]
                   for j in range(n)) for i in range(n)]
    assert np.allclose(disperse(grown, kernel, weights), by_hand, rtol=1e-13)
