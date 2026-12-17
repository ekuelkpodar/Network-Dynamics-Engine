"""Verification of the quadratic integrate-and-fire population (PM-185) against
Montbrió, Pazó, Roxin, 'Macroscopic description for networks of spiking
neurons', Phys. Rev. X 5, 021028 (2015), read as arXiv:1506.06581v1.  Equation,
figure and appendix references are that paper's.  J = 15, η̄ = −5, Δ = 1 are
the values of its Figs. 1(d) and 2 and the model's defaults."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from unde import analytic, simulate

ETA, J, DELTA = -5.0, 15.0, 1.0
RATE = "rate-equations"


def _eq12(eta: float, j: float, delta: float, current: float = 0.0):  # type: ignore[no-untyped-def]
    """Eq. 12 written independently of the engine."""
    def f(t: float, y: list[float]) -> list[float]:
        r, v = y
        return [delta / math.pi + 2 * r * v, v * v + eta + j * r + current - math.pi ** 2 * r * r]
    return f


# ----------------------------------------------------------- rate equations
def test_fixed_points_are_zeros_of_eq_12_and_fig_1d_has_three() -> None:
    """Fig. 1(d): at η̄ = −5, J = 15, Δ = 1 there are 'three fixed points: a
    stable focus, a stable node, and a saddle point'."""
    points = analytic.qif_fixed_points(ETA, J, DELTA)
    assert [kind for _, _, kind in points] == ["stable node", "saddle", "stable focus"]
    f = _eq12(ETA, J, DELTA)
    for r, v, kind in points:
        assert f(0.0, [r, v]) == pytest.approx([0.0, 0.0], abs=1e-10)
        # the kind, from the Jacobian of Eq. 12 worked out here
        eig = np.linalg.eigvals(np.array([[2 * v, 2 * r], [J - 2 * math.pi ** 2 * r, 2 * v]]))
        if kind == "saddle":
            assert eig.real.min() < 0 < eig.real.max()
        else:
            assert eig.real.max() < 0
            assert (abs(eig.imag).max() > 0) == (kind == "stable focus")


@pytest.mark.parametrize("r", [0.2, 0.4, 0.7, 1.0])
def test_saddle_node_curve_of_fig_1(r: float) -> None:
    """Caption of Fig. 1: the saddle-node curve in parametric form.  On it two
    fixed points of Eq. 12 coincide at rate r; a step into the wedge gives
    three fixed points, a step out of it one."""
    eta, j = analytic.qif_saddle_node(r, DELTA)
    # a double zero of the stationarity condition g(r) = pi^2 r^2 - j r - delta^2/(4 pi^2 r^2) - eta
    g = math.pi ** 2 * r ** 2 - j * r - DELTA ** 2 / (4 * math.pi ** 2 * r ** 2) - eta
    dg = 2 * math.pi ** 2 * r - j + DELTA ** 2 / (2 * math.pi ** 2 * r ** 3)
    assert g == pytest.approx(0.0, abs=1e-12) and dg == pytest.approx(0.0, abs=1e-12)
    counts = {len(analytic.qif_fixed_points(eta + step, j, DELTA)) for step in (-1e-3, 1e-3)}
    assert counts == {1, 3}


def test_focus_boundary_of_fig_1() -> None:
    """Caption of Fig. 1: to the right of η_f = −[J/(2π)]² − (πΔ/J)² there is a
    stable focus.  At J = 15 the high-activity state is a node just left of the
    line and a focus just right of it."""
    eta_f = analytic.qif_focus_boundary(J, DELTA)
    assert analytic.qif_fixed_points(eta_f - 1e-3, J, DELTA)[-1][2] == "stable node"
    assert analytic.qif_fixed_points(eta_f + 1e-3, J, DELTA)[-1][2] == "stable focus"


def test_rate_equations_against_an_independent_integration() -> None:
    """The step of Fig. 2 (left): I = 3 from t = 10 to t = 40 (the source's 0 to
    30), integrated here with another method (LSODA) from one recorded time to
    the next, stopping at the two switches of the current."""
    run = simulate("PM-185", None, variant=RATE, max_time=60.0)
    y = [0.0, -2.0]
    for k in range(1, run.t.size):
        t0, t1 = float(run.t[k - 1]), float(run.t[k])
        cuts = [t0, *(c for c in (10.0, 40.0) if t0 < c < t1), t1]
        for a, b in itertools.pairwise(cuts):
            current = 3.0 if 10.0 <= 0.5 * (a + b) < 40.0 else 0.0
            y = solve_ivp(_eq12(ETA, J, DELTA, current), (a, b), y, method="LSODA", rtol=1e-12,
                          atol=1e-14).y[:, -1].tolist()
        assert (run.series["r"][k], run.series["v"][k]) == pytest.approx(y, abs=1e-7)


def test_bistability_and_the_switch_of_fig_2() -> None:
    """Sec. II D: the system starts in the low-activity state of the bistable
    regime; the step current takes it to the high-activity state, and when the
    current is removed it stays in the high-activity state that coexists with
    the one it started from."""
    low, _, high = analytic.qif_fixed_points(ETA, J, DELTA)
    run = simulate("PM-185", None, variant=RATE, max_time=200.0)
    before = int(np.searchsorted(run.t, 10.0))
    assert (run.series["r"][before], run.series["v"][before]) == pytest.approx(low[:2], abs=1e-5)
    assert (run.series["r"][-1], run.series["v"][-1]) == pytest.approx(high[:2], abs=1e-6)
    # while the current is on, the only state is the focus of eta = -5 + 3
    (on,) = analytic.qif_fixed_points(ETA + 3.0, J, DELTA)
    during = int(np.searchsorted(run.t, 40.0)) - 1
    assert run.series["r"][during] == pytest.approx(on[0], abs=2e-3)
    # without any stimulus the low state is kept
    quiet = simulate("PM-185", None, variant=RATE, stimulus="none", max_time=200.0)
    assert quiet.scalars["final_r"] == pytest.approx(low[0], abs=1e-8)
    # damped oscillations on the way to the focus: r overshoots it repeatedly
    window = run.series["r"][before:during]
    crossings = np.count_nonzero(np.diff(np.sign(window - on[0])))
    assert crossings >= 6


@pytest.mark.parametrize("side", ["left", "right"])
def test_engine_finds_two_states_inside_the_wedge_and_one_outside(side: str) -> None:
    """Fig. 1(a) at J = 15: the two saddle-node points bound the bistable range
    of η̄.  0.05 inside it, a start in the low state and a start in the high
    state end differently; 0.05 outside, they end the same."""
    def j_of(r: float) -> float:
        return analytic.qif_saddle_node(r, DELTA)[1] - J

    r_min = (3 * DELTA ** 2 / (4 * math.pi ** 4)) ** 0.25  # where J along the curve is smallest
    r_sn = brentq(j_of, 1e-3, r_min) if side == "right" else brentq(j_of, r_min, 5.0)
    edge = analytic.qif_saddle_node(r_sn, DELTA)[0]
    inward = -0.05 if side == "right" else 0.05

    # a start at no activity, and one at a rate above the upper saddle-node point
    r_high = brentq(j_of, r_min, 5.0) + 0.1
    starts = ([0.0, -3.0], [r_high, -DELTA / (2 * math.pi * r_high)])

    def ends(eta: float) -> tuple[float, float]:
        out = [simulate("PM-185", None, variant=RATE, stimulus="none", eta_mean=eta, max_time=600.0,
                        initial=start).scalars["final_r"] for start in starts]
        return out[0], out[1]

    inside, outside = ends(edge + inward), ends(edge - inward)
    assert inside[1] - inside[0] > 0.1
    assert abs(outside[1] - outside[0]) < 1e-6


# ------------------------------------------------------------------ network
def test_inputs_are_the_quantiles_of_the_lorentzian() -> None:
    """Eq. 11 and Appendix A: N values at the quantiles j/(N + 1) of a
    Lorentzian of centre η̄ and half-width Δ, whose distribution function is
    1/2 + arctan((η − η̄)/Δ)/π."""
    n = 999
    eta = analytic.qif_lorentzian_inputs(n, ETA, DELTA)
    cdf = 0.5 + np.arctan((eta - ETA) / DELTA) / math.pi
    assert cdf == pytest.approx(np.arange(1, n + 1) / (n + 1), abs=1e-12)
    assert eta[n // 2] == pytest.approx(ETA) and eta[3 * (n + 1) // 4 - 1] == pytest.approx(ETA + DELTA)


def test_one_neuron_fires_with_the_period_of_the_quadratic_neuron() -> None:
    """Eq. 1 for one neuron with constant input I > 0 and V_p → ∞: the time
    from −∞ to +∞ is π/√I.  Two uncoupled neurons (J = 0, Δ tiny) with η̄ = 4
    must each fire T √I / π times in a time T, to within one spike and the
    error of the scheme (finite V_p and step; below 1% here)."""
    t_end = 200.0
    run = simulate("PM-185", None, coupling=0.0, eta_mean=4.0, delta=1e-9, stimulus="none",
                   neurons=2, max_time=t_end)
    expected = t_end * 2.0 / math.pi
    assert run.events["spikes"].tolist() == pytest.approx([expected, expected], abs=1.0 + 0.01 * expected)


def test_network_approaches_the_rate_equations_as_it_grows() -> None:
    """The claim of Fig. 2 and of the abstract: Eq. 12 describes the population
    exactly for N → ∞.  For the step of Fig. 2 the root-mean-square distance
    between the firing rate of the network and that of Eq. 12 over the whole
    run must shrink as N goes from 2500 to the source's 10^4, and at 10^4 the
    network must show the same bursts and plateaus:

    * rate while the current is on (t from 30 to 40): the focus of η̄ + 3;
    * rate before the current (t from 6 to 10): the low state;
    * the same number of bursts in the first six time units of the current,
      at times that differ by no more than two recorded rows.

    The limits used (5% on the low state, 1% on the plateau, 0.15 on the
    distance) are finite-size allowances: with the N quantile inputs the tail of
    the Lorentzian beyond |η − η̄| = N Δ / π is missing, which lowers the rate by
    an amount of order N^(-1/2); measured distances are 0.19 (N = 2500), 0.10
    (N = 10^4) and 0.06 (N = 4 × 10^4, not run here)."""
    exact = simulate("PM-185", None, variant=RATE, max_time=50.0)
    r = exact.series["r"]
    on, low = (exact.t >= 30) & (exact.t <= 40), (exact.t >= 6) & (exact.t <= 10)

    def bursts(series: np.ndarray) -> list[int]:
        return [k for k in range(1, series.size - 1)
                if 10 < exact.t[k] < 16 and series[k] > 1.5 and series[k - 1] < series[k] >= series[k + 1]]

    distance = {}
    for n in (2500, 10_000):
        net = simulate("PM-185", None, neurons=n, max_time=50.0)
        distance[n] = float(np.sqrt(np.mean((net.series["r"] - r) ** 2)))
    assert distance[10_000] < 0.7 * distance[2500]
    assert distance[10_000] < 0.15
    rate = net.series["r"]
    assert rate[on].mean() == pytest.approx(analytic.qif_fixed_points(ETA + 3, J, DELTA)[0][0], rel=0.01)
    assert rate[low].mean() == pytest.approx(analytic.qif_fixed_points(ETA, J, DELTA)[0][0], rel=0.05)
    theirs, ours = bursts(r), bursts(rate)
    assert len(theirs) == len(ours) == 3
    assert max(abs(a - b) for a, b in zip(theirs, ours, strict=True)) <= 2
    assert float(np.corrcoef(rate, r)[0, 1]) > 0.97


def test_kuramoto_order_parameter_of_eq_18() -> None:
    """Eq. 18: Z = (1 − W*)/(1 + W*) with W = π r + i v, for the phases
    θ_j = 2 arctan V_j.  Checked on the potentials of the network at the end of
    the step protocol of Fig. 2 (the high-activity state, t = 60), against r and
    v of Eq. 12 at that time.  The allowance of 0.02 is the finite-size distance
    between network and Eq. 12 seen in the test above, carried through the map
    (|dZ/dW| = 2/|1 + W|², about 0.11 here)."""
    net = simulate("PM-185", None, max_time=60.0)
    exact = simulate("PM-185", None, variant=RATE, max_time=60.0)
    assert exact.scalars["final_r"] == pytest.approx(analytic.qif_fixed_points(ETA, J, DELTA)[2][0], abs=5e-3)
    z_net = complex(np.exp(2j * np.arctan(net.events["potential"])).mean())
    z = analytic.qif_kuramoto_order(exact.scalars["final_r"], exact.scalars["final_v"])
    assert abs(z_net - z) < 0.02
    # the map itself: W = 1 is the uniform distribution of phases, and r = 0 gives |Z| = 1
    assert analytic.qif_kuramoto_order(1 / math.pi, 0.0) == 0
    assert abs(analytic.qif_kuramoto_order(0.0, 0.7)) == pytest.approx(1.0)
