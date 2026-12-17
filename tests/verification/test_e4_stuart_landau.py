"""Verification of the limit-cycle oscillators with all-to-all coupling (PM-061)
against Matthews, Mirollo, Strogatz, 'Dynamics of a large system of coupled
nonlinear oscillators', Physica D 52, 293-331 (1991).  Equation, section,
table and figure references are that paper's.  K is the coupling strength and
Δ = 1/(π g(0)) the width of the distribution g of natural frequencies."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from unde import analytic, simulate

KINDS = ("uniform", "triangle", "gaussian", "lorentzian")


def _density(kind: str, width: float):  # type: ignore[no-untyped-def]
    """g(ω) of Table 1, written with SciPy's distributions."""
    if kind == "uniform":
        return stats.uniform(-math.pi * width / 2, math.pi * width)
    if kind == "triangle":
        return stats.triang(0.5, -math.pi * width, 2 * math.pi * width)
    if kind == "gaussian":
        return stats.norm(0.0, width * math.sqrt(math.pi / 2))
    return stats.cauchy(0.0, width)


def _eq_2_2(z: np.ndarray, omega: np.ndarray, k: float) -> np.ndarray:
    """Eq. 2.2 as printed, with the double sum over pairs."""
    n = z.size
    return (1 - np.abs(z) ** 2 + 1j * omega) * z + k / n * (z[None, :] - z[:, None]).sum(axis=1)


def _run(**kw):  # type: ignore[no-untyped-def]
    kw.setdefault("max_time", 100.0)
    return simulate("PM-061", **kw)


def _points(result) -> np.ndarray:  # type: ignore[no-untyped-def]
    return np.asarray(result.events["x"] + 1j * result.events["y"])


def _go_on(result, length: float, **kw):  # type: ignore[no-untyped-def]
    """A further run that starts where ``result`` ended.  A run records 201
    rows whatever its length, so a short continuation shows the motion finely."""
    start = [*result.events["x"], *result.events["y"]]
    return _run(initial=start, max_time=length, **kw)


# ------------------------------------------------------------------ Table 1
@pytest.mark.parametrize("kind", KINDS)
def test_frequencies_are_the_quantiles_of_table_1(kind: str) -> None:
    """Table 1: ω_j for j = 1..N, and Δ = 1/(π g(0)) for each distribution."""
    n, width = 801, 0.7
    omega = analytic.stuart_landau_frequencies(kind, n, width)
    dist = _density(kind, width)
    assert dist.pdf(0.0) == pytest.approx(1 / (math.pi * width))
    j = np.arange(1, n + 1)
    # the uniform and triangle rows place j at the quantile (j - 1)/(N - 1), the other two at j/(N + 1)
    level = (j - 1) / (n - 1) if kind in ("uniform", "triangle") else j / (n + 1)
    # relative: the outermost Lorentzian frequencies are hundreds of Δ
    assert np.allclose(omega, dist.ppf(level), rtol=1e-10, atol=1e-12)
    assert omega.sum() == pytest.approx(0.0, abs=1e-9) and np.all(np.diff(omega) > 0)
    assert np.allclose(omega, -omega[::-1], rtol=0, atol=1e-12)
    # an even number has no middle oscillator
    even = analytic.stuart_landau_frequencies(kind, 10, width)
    assert np.allclose(even, -even[::-1], rtol=0, atol=1e-12) and np.all(np.diff(even) > 0)


# ------------------------------------------------------------- the equation
@pytest.mark.parametrize(("kind", "start"), [("uniform", "square"), ("lorentzian", "aligned"),
                                             ("triangle", "circle"), ("gaussian", "square")])
def test_against_an_independent_integration_of_eq_2_2(kind: str, start: str) -> None:
    """The engine against Eq. 2.2 integrated here with the classical fourth-order
    Runge-Kutta scheme the paper used (Sec. 3), with a step of 0.002."""
    n, k, width, end = 30, 0.7, 0.5, 12.0
    first = _run(oscillators=n, coupling=k, width=width, frequencies=kind, start=start, seed=3,
                 max_time=1e-9)
    z = _points(first)
    if start == "aligned":
        assert np.allclose(z, 1.0, rtol=0, atol=1e-8)
    elif start == "circle":
        assert np.allclose(np.abs(z), math.sqrt(1 - k), rtol=0, atol=1e-8)
    else:
        assert np.all(np.abs(z.real) < 1) and np.all(np.abs(z.imag) < 1) and np.abs(z).max() > 1
    omega = analytic.stuart_landau_frequencies(kind, n, width)
    assert np.array_equal(first.events["natural_frequency"], omega)
    late = _run(oscillators=n, coupling=k, width=width, frequencies=kind, start=start, seed=3, max_time=end)
    h = 0.002  # the fastest Lorentzian oscillator turns at 9.8: RK4 errs by about (ωh)^5/120 a step
    for _ in range(round(end / h)):
        k1 = _eq_2_2(z, omega, k)
        k2 = _eq_2_2(z + h / 2 * k1, omega, k)
        k3 = _eq_2_2(z + h / 2 * k2, omega, k)
        k4 = _eq_2_2(z + h * k3, omega, k)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert np.allclose(_points(late), z, rtol=0, atol=2e-7)
    centre = z.mean()
    assert late.series["R"][-1] == pytest.approx(abs(centre), abs=2e-7)
    assert late.series["X"][-1] == pytest.approx(centre.real, abs=2e-7)
    assert late.series["Y"][-1] == pytest.approx(centre.imag, abs=2e-7)
    assert late.series["mean_amplitude"][-1] == pytest.approx(np.abs(z).mean(), abs=2e-7)
    assert late.series["max_amplitude"][-1] == pytest.approx(np.abs(z).max(), abs=2e-7)
    assert late.series["max_speed"][-1] == pytest.approx(np.abs(_eq_2_2(z, omega, k)).max(), abs=1e-6)


@pytest.mark.parametrize(("k", "width", "locked"), [(0.8, 0.2, True), (0.8, 0.25, True), (1.6, 0.3, True),
                                                    (0.8, 0.6, False)])
def test_two_oscillators_exact_locked_state(k: float, width: float, locked: bool) -> None:
    """Two oscillators with the frequencies ∓γ, γ = πΔ/2 (Table 1, uniform, N = 2).
    A state at rest with the centroid on the real axis is z = r exp(∓iθ) with
    R = r cos θ, so Eqs. 7.1.1-7.1.2 become sin 2θ = 2γ/K and r² = 1 − K sin²θ:
    locking needs γ ≤ K/2."""
    gamma = math.pi * width / 2
    assert locked == (gamma <= k / 2)
    out = _run(oscillators=2, coupling=k, width=width, start="aligned", max_time=400.0)
    if not locked:
        assert out.scalars["final_max_speed"] > 0.1 and out.scalars["late_max_R"] - out.scalars["late_min_R"] > 0.1
        return
    theta = 0.5 * math.asin(2 * gamma / k)
    r = math.sqrt(1 - k * math.sin(theta) ** 2)
    z = _points(out)
    assert out.scalars["final_max_speed"] < 1e-9
    assert np.abs(z) == pytest.approx([r, r], abs=1e-9)
    assert out.scalars["final_R"] == pytest.approx(r * math.cos(theta), abs=1e-9)
    # the faster one leads: phase difference 2θ
    assert np.angle(z[1] / z[0]) == pytest.approx(2 * theta, abs=1e-9)


# ---------------------------------------------------------- boundedness (Sec. 4)
@pytest.mark.parametrize(("k", "width", "kind"), [(0.8, 0.4, "uniform"), (0.3, 1.5, "lorentzian"),
                                                  (1.2, 0.8, "gaussian"), (0.0, 0.5, "triangle")])
def test_every_oscillator_ends_inside_the_unit_circle(k: float, width: float, kind: str) -> None:
    """Sec. 4: the largest amplitude decreases while it is above 1, and all
    oscillators eventually lie inside the unit circle (on it without coupling)."""
    out = _run(coupling=k, width=width, frequencies=kind, oscillators=200, seed=2, max_time=40.0)
    top = out.series["max_amplitude"]
    assert top[0] > 1.2  # the square start reaches beyond the circle
    above = top > 1.0 + 1e-9  # without coupling the amplitude ends at 1 to within the integration error
    assert np.all(np.diff(top)[above[:-1]] < 0)
    assert top[-1] <= 1.0 + 1e-9
    if k == 0:  # uncoupled: every oscillator on its own limit cycle, the unit circle (Eq. 2.1)
        assert out.events["amplitude"] == pytest.approx(np.ones(200), abs=1e-9)
        assert out.events["speed"] == pytest.approx(np.abs(out.events["natural_frequency"]), abs=1e-9)


# ------------------------------------------------------ amplitude death (Sec. 5)
@pytest.mark.parametrize("kind", KINDS)
def test_death_and_incoherence_boundaries_against_quadrature(kind: str) -> None:
    """Eqs. 5.1 and 6.1.14 with the integrals done numerically here; the corner
    of the death region at K = 1, Δ = 1 (Sec. 5), the limit K = 2Δ of the
    incoherence boundary for small K and its end at K = 1, Δ = 1 (Sec. 6.1)."""
    def kernel(a: float, width: float) -> float:
        g = _density(kind, width).pdf
        edge = {"uniform": math.pi * width / 2, "triangle": math.pi * width}.get(kind, math.inf)
        return float(integrate.quad(lambda w: a / (a * a + w * w) * g(w), -edge, edge, points=[0.0]
                                    if math.isfinite(edge) else None, limit=400, epsabs=1e-13,
                                    epsrel=1e-12)[0])

    for a, width in ((0.3, 0.8), (2.0, 0.4), (0.05, 1.3)):
        assert analytic.stuart_landau_kernel_integral(a, kind, width) == pytest.approx(kernel(a, width), rel=1e-8)
    for k in (1.2, 2.0, 5.0):
        width = analytic.stuart_landau_death_width(k, kind)
        assert kernel(k - 1, width) == pytest.approx(1 / k, rel=1e-8)  # Eq. 5.1 as an equality
    for k in (0.2, 0.5, 0.8, 0.95):
        width = analytic.stuart_landau_incoherence_width(k, kind)
        assert 1 / width + kernel(2 * (1 - k), width) == pytest.approx(2 / k, rel=1e-8)  # Eq. 6.1.14
    assert analytic.stuart_landau_death_width(1 + 1e-7, kind) == pytest.approx(1.0, abs=1e-5)
    assert analytic.stuart_landau_incoherence_width(1 - 1e-7, kind) == pytest.approx(1.0, abs=1e-5)
    assert analytic.stuart_landau_incoherence_width(1e-5, kind) == pytest.approx(0.5e-5, rel=1e-3)
    if kind == "lorentzian":  # the integrals in closed form: 1/(a + Δ)
        assert analytic.stuart_landau_death_width(3.0, kind) == pytest.approx(1.0)
        k = 0.8  # 2/K = 1/Δ + 1/(2(1 − K) + Δ)
        width = analytic.stuart_landau_incoherence_width(k, kind)
        assert 1 / width + 1 / (2 * (1 - k) + width) == pytest.approx(2 / k)


@pytest.mark.parametrize(("kind", "k"), [("uniform", 1.5), ("lorentzian", 1.5), ("gaussian", 1.2),
                                         ("triangle", 2.0)])
def test_amplitude_death_sets_in_at_the_width_of_eq_5_1(kind: str, k: float) -> None:
    """Sec. 3.1 and Eq. 5.1: for K > 1 the population collapses into the origin
    when Δ is above the boundary and stays alive below it.  For the N oscillators
    of a run the origin is stable exactly when all eigenvalues of the
    linearisation dz_j/dt = (1 − K + iω_j) z_j + K z̄ have negative real part;
    R then shrinks at the rate of the eigenvalue nearest zero, once the faster
    modes have died out (for the Gaussian they are only a fifth faster, so the
    rate is read where R is below 1e-6)."""
    edge = analytic.stuart_landau_death_width(k, kind)
    n = 800
    for factor, dies in ((1.1, True), (0.9, False)):
        width = factor * edge
        omega = analytic.stuart_landau_frequencies(kind, n, width)
        growth = np.linalg.eigvals(np.diag(1 - k + 1j * omega) + k / n).real.max()
        assert (growth < 0) == dies
        out = _run(coupling=k, width=width, frequencies=kind, oscillators=n, seed=4, max_time=200.0)
        if not dies:
            assert out.scalars["final_R"] > 0.05 and out.scalars["final_mean_amplitude"] > 0.05
            continue
        assert out.scalars["final_max_amplitude"] < 1e-6
        r, t = out.series["R"], out.t
        fit = (r < 1e-6) & (r > 1e-11)
        assert fit.sum() >= 10
        assert np.polyfit(t[fit], np.log(r[fit]), 1)[0] == pytest.approx(growth, rel=0.02)


# ---------------------------------------------------- frequency locking (Sec. 7)
@pytest.mark.parametrize(("k", "width", "kind"), [(0.8, 0.4, "uniform"), (0.8, 0.38, "uniform"),
                                                  (1.5, 1.0, "uniform"), (1.3, 0.6, "lorentzian"),
                                                  (0.6, 0.2, "triangle")])
def test_locked_state_satisfies_the_equations_of_sec_7_1(k: float, width: float, kind: str) -> None:
    """Figs. 2 and 3 (K = 0.8, Δ = 0.38 and 0.4, uniform) and other locked
    states: every oscillator at rest, with Eqs. 7.1.1, 7.1.2, 7.1.5 and the
    self-consistency condition 7.1.9 (as a sum over the oscillators) holding,
    the extreme frequencies at the ends of the arc and nearest the origin
    (Sec. 3.2), and the state equal to the one solved for directly."""
    out = _run(coupling=k, width=width, frequencies=kind, max_time=300.0)
    assert out.scalars["final_max_speed"] < 1e-9
    z, omega = _points(out), out.events["natural_frequency"]
    big_r = abs(z.mean())
    z = z * np.exp(-1j * np.angle(z.mean()))  # centroid on the real axis: φ = 0
    r, theta = np.abs(z), np.angle(z)
    assert np.allclose(k * big_r * np.sin(theta), omega * r, rtol=0, atol=1e-9)  # 7.1.1
    assert np.allclose(k * big_r * np.cos(theta), r * (k - 1 + r * r), rtol=0, atol=1e-9)  # 7.1.2
    assert np.allclose(r * r * ((r * r + k - 1) ** 2 + omega ** 2), (k * big_r) ** 2, rtol=0, atol=1e-9)  # 7.1.5
    assert k * big_r ** 2 == pytest.approx(float((r * r * (r * r + k - 1)).mean()), abs=1e-10)  # 7.1.9
    assert np.all(np.diff(theta) > 0) and np.all(np.diff(r[: r.size // 2]) > 0)
    assert np.allclose(r, r[::-1], rtol=0, atol=1e-9)
    solved = analytic.stuart_landau_locked_state(omega, k)
    assert solved is not None
    assert solved[0] == pytest.approx(big_r, abs=1e-9)
    assert np.allclose(solved[1], z, rtol=0, atol=1e-8)


def test_locked_order_parameter_for_infinitely_many_oscillators() -> None:
    """Eq. 7.1.7 as the integral over the uniform density, solved here by
    quadrature and bisection, against runs at K = 0.8, Δ = 0.4 (Fig. 3).  The
    N quantiles of Table 1 include both ends of the uniform distribution, so a
    sum over them differs from the integral in proportion to 1/N: the runs with
    800 and 3200 oscillators are 9e-4 and 2e-4 from the limit."""
    k, width = 0.8, 0.4
    edge = math.pi * width / 2

    def consistency(big_r: float) -> float:
        def integrand(w: float) -> float:
            s = max(root.real for root in np.roots([1, 2 * (k - 1), (k - 1) ** 2 + w * w, -(k * big_r) ** 2])
                    if abs(root.imag) < 1e-9)
            return s * (s + k - 1) / (math.pi * width)  # r² (r² + K − 1) g(ω)
        return float(integrate.quad(integrand, -edge, edge, epsabs=1e-12)[0]) - k * big_r * big_r  # 7.1.9

    lo, hi = 0.6, 0.9
    assert consistency(lo) > 0 > consistency(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if consistency(mid) > 0 else (lo, mid)
    gap_800 = lo - _run(max_time=200.0).scalars["final_R"]
    gap_3200 = lo - _run(max_time=200.0, oscillators=3200).scalars["final_R"]
    assert 0 < gap_3200 < gap_800 < 1e-3
    assert gap_800 / gap_3200 == pytest.approx(4.0, rel=0.02)


def test_locking_boundary_of_eq_7_7_6_at_small_coupling() -> None:
    """Eq. 7.7.6, the boundary of frequency locking for the uniform distribution
    as a series in K.  For K = 0.1, 0.2 and 0.3 the population is locked 1.5%
    below the series and not locked 1% above it.  (At K of 0.5 and more the
    boundary found here lies 2 to 4% below the series, which is recorded in
    the notes of the model and not asserted.)"""
    assert analytic.stuart_landau_locking_width(0.3, "uniform") == pytest.approx(
        0.15 + 0.0075 + (7 / 72 - math.pi / 128) * 0.027)
    for k in (0.1, 0.2, 0.3):
        series = analytic.stuart_landau_locking_width(k, "uniform")
        below = _run(coupling=k, width=0.985 * series, start="aligned", max_time=4000.0)
        above = _run(coupling=k, width=1.01 * series, start="aligned", max_time=4000.0)
        assert below.scalars["final_max_speed"] < 1e-6
        assert below.scalars["late_max_R"] - below.scalars["late_min_R"] < 1e-6
        assert above.scalars["final_max_speed"] > 0.05
    # the series starts as K/2, the incoherence boundary of small K (Sec. 7.7: the two are tangent)
    assert analytic.stuart_landau_locking_width(1e-4, "uniform") == pytest.approx(
        analytic.stuart_landau_incoherence_width(1e-4, "uniform"), rel=1e-3)


def test_no_stable_locking_below_k_1_for_a_distribution_with_tails() -> None:
    """Secs. 3.4, 3.10 and 7.2: for K < 1 a distribution with tails (Gaussian,
    Lorentzian) gives partial locking, not locking: the oscillators of extreme
    frequency keep drifting while the order parameter is steady (Fig. 7:
    K = 0.8, Δ = 0.42, Gaussian).  The uniform distribution at the same K and Δ
    locks completely."""
    partial = _run(coupling=0.8, width=0.42, frequencies="gaussian", max_time=400.0)
    speed, omega = partial.events["speed"], partial.events["natural_frequency"]
    # the steady order parameter still jitters with so few drifting oscillators, and the locked
    # ones follow it at speeds below 0.02; the drifting ones are ten times faster
    moving = speed > 0.02
    assert 0 < moving.sum() < 0.1 * moving.size
    assert np.median(speed[moving]) > 10 * speed[~moving].max()
    # the drifting ones are those of the largest |ω|: beyond the slowest of them nearly all are
    # moving fast at the end of the run (a drifting oscillator near the edge lingers once per turn)
    tail = np.abs(omega) >= np.abs(omega[moving]).min()
    assert moving[tail].mean() > 0.9
    # read off Fig. 7 (ticks 0.2 apart, read to 0.02): the centroid at x = 0.37, the arc of locked
    # oscillators reaching x = 0.76 on the axis and y = ±0.57 at its ends
    assert partial.scalars["late_mean_R"] == pytest.approx(0.37, abs=0.02)
    z = _points(partial)
    z = z * np.exp(-1j * np.angle(z.mean()))
    assert z.real.max() == pytest.approx(0.76, abs=0.02)
    assert np.abs(z.imag).max() == pytest.approx(0.57, abs=0.02)
    assert partial.scalars["late_max_R"] - partial.scalars["late_min_R"] < 0.02
    full = _run(coupling=0.8, width=0.42, frequencies="uniform", max_time=400.0)
    assert full.scalars["final_max_speed"] < 1e-9


# ------------------------------------------------- incoherence and chaos (Sec. 3)
def test_incoherent_state_of_fig_5_and_chaotic_state_of_fig_12() -> None:
    """Sec. 3.3 and Fig. 5 (K = 0.8, Δ = 0.76, 100 time units from a random
    start): in the incoherent state every oscillator moves on the circle
    |z|² = 1 − K and the order parameter only fluctuates.  Sec. 3.7, test
    (iii): 'When the number of oscillators is increased from 800 to 3200, the
    amplitude of the motion of the centroid falls by a factor of two for the
    incoherent state but remains constant for the chaotic state' (Fig. 12:
    K = 0.8, Δ = 0.64).  Both widths are on the sides of the incoherence
    boundary that Eq. 6.1.14 gives, Δ = 0.713.

    The factor for the incoherent state is taken over the span of Fig. 5,
    t = 20 to 100, as the ratio of the root-mean-square R of 12 starts each:
    2.10 with a standard error of 0.18, compared with 2 to within three
    standard errors.  (Later in a run R keeps sinking slowly and the factor is
    smaller, about 1.6 for t = 300 to 1500: recorded in the notes of the model.)"""
    edge = analytic.stuart_landau_incoherence_width(0.8, "uniform")
    assert edge == pytest.approx(0.7126, abs=1e-4) and 0.64 < edge < 0.76

    def motion(width: float, n: int, end: float, since: float, seeds: range) -> tuple[float, float]:
        squares = []
        for seed in seeds:
            out = _run(coupling=0.8, width=width, oscillators=n, seed=seed, max_time=end)
            squares.append(float((out.series["R"][out.t >= since] ** 2).mean()))
        return float(np.mean(squares)), float(np.std(squares) / np.mean(squares) / math.sqrt(len(squares)))

    seeds = range(1, 13)
    (quiet_800, err_800), (quiet_3200, err_3200) = (motion(0.76, n, 100.0, 20.0, seeds) for n in (800, 3200))
    factor = math.sqrt(quiet_800 / quiet_3200)
    error = 0.5 * factor * math.hypot(err_800, err_3200)
    assert error < 0.25
    assert abs(factor - 2.0) < 3 * error
    for n in (800, 3200):
        circle = _run(coupling=0.8, width=0.76, oscillators=n, seed=1, max_time=100.0)
        assert circle.scalars["final_mean_amplitude"] == pytest.approx(math.sqrt(0.2), abs=0.02)
    (wild_800, _), (wild_3200, _) = (motion(0.64, n, 600.0, 100.0, range(1, 4)) for n in (800, 3200))
    assert math.sqrt(wild_800) > 0.15 > 2 * math.sqrt(quiet_800)
    assert math.sqrt(wild_800 / wild_3200) == pytest.approx(1.0, rel=0.1)


def test_largest_lyapunov_exponent_in_the_chaotic_state_of_fig_13() -> None:
    """Sec. 3.7 (a) and Fig. 13 (K = 0.8, Δ = 0.65): after several hundred time
    units a small perturbation of every oscillator is followed; the separation
    of the two centroids grows exponentially, 'The largest Lyapunov exponent is
    typically around 0.04'.  Measured here as the slope of the logarithm of that
    separation while it is between 1e-9 and 1e-4, averaged over three
    perturbations (0.042 for these)."""
    base = _run(coupling=0.8, width=0.65, seed=1, max_time=500.0)
    y0 = np.concatenate([base.events["x"], base.events["y"]])
    slopes = []
    for seed in (1, 2, 3):
        kick = 1e-8 * np.random.default_rng(seed).normal(size=y0.size)
        a = _run(coupling=0.8, width=0.65, initial=list(y0), max_time=400.0)
        b = _run(coupling=0.8, width=0.65, initial=list(y0 + kick), max_time=400.0)
        gap = np.hypot(a.series["X"] - b.series["X"], a.series["Y"] - b.series["Y"])
        fit = (gap > 1e-9) & (gap < 1e-4) & (a.t > 20)
        assert fit.sum() > 60  # rows 2 time units apart
        slopes.append(np.polyfit(a.t[fit], np.log(gap[fit]), 1)[0])
    assert 0.03 < float(np.mean(slopes)) < 0.05
    # no such growth in the incoherent state (Sec. 3.7, test (i)) ...
    calm = _run(coupling=0.8, width=0.9, seed=1, max_time=300.0)
    y1 = np.concatenate([calm.events["x"], calm.events["y"]])
    a = _run(coupling=0.8, width=0.9, initial=list(y1), max_time=400.0)
    b = _run(coupling=0.8, width=0.9, initial=list(y1 + 1e-8 * np.random.default_rng(1).normal(size=y1.size)),
             max_time=400.0)
    assert np.hypot(a.series["X"] - b.series["X"], a.series["Y"] - b.series["Y"]).max() < 1e-7


# ------------------------------------------------- unsteady states (Secs. 3.5-3.6)
def test_symmetrical_large_oscillations_of_fig_8() -> None:
    """Sec. 3.5 and Fig. 8 (K = 1.0, Δ = 0.75): the centroid oscillates
    periodically and symmetrically along a line through the origin; the eight
    snapshots of Fig. 8b, 2 time units apart, 'show half a cycle', so the
    period is between 28 and 32, and 'the frequency of the oscillation is
    smaller than Δ by a factor of 3' (a period of 25)."""
    kw = {"coupling": 1.0, "width": 0.75}
    out = _run(seed=1, max_time=400.0, **kw)
    x, y, t = [], [], []
    for part in range(10):  # 400 more time units in rows 0.2 apart
        out = _go_on(out, 40.0, **kw)
        x, y, t = [*x, *out.series["X"][1:]], [*y, *out.series["Y"][1:]], [*t, *(40.0 * part + out.t[1:])]
    xs, ys, ts = np.array(x), np.array(y), np.array(t)
    axis = np.linalg.svd(np.c_[xs, ys], full_matrices=False)[2]
    along, across = xs * axis[0, 0] + ys * axis[0, 1], xs * axis[1, 0] + ys * axis[1, 1]
    # motion on a line of constant φ; the line itself turns by about 0.003 in these 400 time units
    assert np.abs(across).max() < 0.01 * np.abs(along).max()
    assert along.max() == pytest.approx(-along.min(), rel=1e-3)  # symmetrical
    rising = np.flatnonzero((along[:-1] < 0) & (along[1:] >= 0))
    periods = np.diff(ts[rising])
    assert periods.size >= 10 and np.ptp(periods) <= 0.2 + 1e-9  # periodic to within the spacing of the rows
    assert 25.0 < periods.mean() < 32.0
    assert 3.0 < 0.75 / (2 * math.pi / periods.mean()) < 3.5


def test_oscillations_about_the_locked_state_of_fig_10() -> None:
    """Sec. 3.6 and Fig. 10 (K = 1.1, Δ = 0.8): above K = 1 the locked state
    gives way to small, smooth oscillations in which the order parameter moves
    radially and never comes near the origin, and all the oscillators move."""
    kw = {"coupling": 1.1, "width": 0.8}
    out = _go_on(_run(seed=1, max_time=600.0, **kw), 100.0, **kw)
    r, x, y = out.series["R"], out.series["X"], out.series["Y"]
    assert r.min() > 0.05 and r.max() - r.min() > 0.02
    angle = np.unwrap(np.arctan2(y, x))
    assert angle.max() - angle.min() < 1e-3  # radial: the phase of the centroid stays put
    assert out.events["speed"].min() > 1e-4
    # nearly sinusoidal: R spends as long above its mid-level as below it
    assert np.mean(r > 0.5 * (r.max() + r.min())) == pytest.approx(0.5, abs=0.1)
    # The locked state still exists but is unstable (Sec. 3.6: 'the locked solution loses
    # stability via a Hopf bifurcation').  Its linearisation, written out here from Eq. 2.4, has
    # one pair of eigenvalues to the right of the imaginary axis; the oscillation seen has
    # nearly the frequency of that pair.
    omega = out.events["natural_frequency"]
    solved = analytic.stuart_landau_locked_state(omega, 1.1)
    assert solved is not None
    rest = [*solved[1].real, *solved[1].imag]
    assert _run(initial=rest, max_time=1e-9, **kw).scalars["final_max_speed"] < 1e-9
    n, a, b = omega.size, solved[1].real, solved[1].imag
    jac = np.zeros((2 * n, 2 * n))
    jac[:n, :n] = np.diag(1 - 1.1 - 3 * a * a - b * b) + 1.1 / n
    jac[:n, n:] = np.diag(-omega - 2 * a * b)
    jac[n:, :n] = np.diag(omega - 2 * a * b)
    jac[n:, n:] = np.diag(1 - 1.1 - a * a - 3 * b * b) + 1.1 / n
    values = np.linalg.eigvals(jac)
    growing = values[values.real > 1e-6]
    assert growing.size == 2 and growing[0] == pytest.approx(np.conj(growing[1]))
    assert 0 < growing[0].real < 0.01
    above = r > r.mean()
    crossings = out.t[np.flatnonzero(~above[:-1] & above[1:])]
    assert crossings.size >= 4
    assert 2 * math.pi / np.diff(crossings).mean() == pytest.approx(abs(growing[0].imag), rel=0.05)
