"""Verification of the second-order Kuramoto model (swing equation, PM-117)
against Filatrella, Nielsen, Pedersen, 'Analysis of a power grid using a
Kuramoto-like model', Eur. Phys. J. B 61, 485 (2008), read as arXiv:0705.1305v2.
Equation and figure numbers below are that paper's."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from unde import analytic, simulate
from unde.substrates import erdos_renyi, path
from unde.substrates.static import StaticGraph

Vec = NDArray[np.float64]

#: Fig. 3a: a consumer (node 0, the paper's machine 1) joined to two generators
FIG_3A = StaticGraph.from_edges(3, np.array([0, 0]), np.array([1, 2]))
#: Fig. 4 caption: each generator produces one unit, the machine consumes two
POWER_3A = [-2.0, 1.0, 1.0]


def test_swing_matches_independent_integration() -> None:
    """The engine against an independent integration of Eq. (20),
    d2 theta_i/dt2 = W_i - alpha_i d theta_i/dt + K sum_j a_ij sin(theta_j - theta_i),
    on a weighted random graph of 12 nodes with a power and a damping per node,
    given initial phases and velocities, and a fault (node 4 absorbs 0.7 more
    during [3, 5.5)).

    The reference writes the right-hand side as a plain loop over the edges,
    takes the fault from the time argument, uses SciPy's LSODA (a multistep
    method, not the engine's Runge-Kutta) and is restarted at the two jumps.
    Compared at all 201 output times: the order parameter, the spread of the
    velocities and the power received by the fault node; at the end: every
    phase and velocity.  Both run at relative tolerance 1e-10 or tighter; 1e-6
    leaves room for the growth of those errors (measured: below 1e-8)."""
    rng = np.random.default_rng(5)
    n = 12
    base = erdos_renyi(n, 4.0, seed=2)
    a = base.to_scipy().tocoo()
    keep = a.row < a.col
    g = StaticGraph.from_edges(n, a.row[keep], a.col[keep], rng.uniform(0.5, 1.5, int(keep.sum())))
    power, damping = rng.normal(0.0, 1.0, n), rng.uniform(0.05, 0.4, n)
    y0 = np.concatenate([rng.uniform(-np.pi, np.pi, n), rng.normal(0.0, 0.5, n)])
    k, node, extra, t_on, t_off = 1.3, 4, 0.7, 3.0, 5.5

    w = g.to_scipy().tocoo()
    edges = list(zip(w.row.tolist(), w.col.tolist(), w.data.tolist(), strict=True))

    def flow(th: Vec) -> Vec:
        out = np.zeros(n)
        for i, j, weight in edges:
            out[i] += k * weight * np.sin(th[j] - th[i])
        return out

    def rhs(t: float, y: Vec, faulty: bool) -> Vec:
        acc = power - damping * y[n:] + flow(y[:n])
        if faulty:
            acc[node] -= extra
        return np.concatenate([y[n:], acc])

    r = simulate("PM-117", g, power=power, damping=damping, coupling=k, fault_node=node,
                 fault_power=extra, fault_start=t_on, fault_duration=t_off - t_on,
                 initial=y0, max_time=20.0)
    assert r.t.size == 201 and r.stop_reason == "time-limit"
    ref = np.empty((r.t.size, 2 * n))
    ref[0] = y = y0
    for (lo, hi), faulty in zip([(0.0, t_on), (t_on, t_off), (t_off, 20.0)], [False, True, False],
                                strict=True):
        at = r.t[(r.t > lo + 1e-12) & (r.t <= hi + 1e-12)]
        ends = at if abs(at[-1] - hi) < 1e-12 else np.append(at, hi)
        sol = solve_ivp(rhs, (lo, hi), y, method="LSODA", t_eval=ends, rtol=1e-12, atol=1e-13,
                        args=(faulty,))
        assert sol.success
        ref[np.searchsorted(r.t, at[0]):np.searchsorted(r.t, at[0]) + at.size] = sol.y.T[:at.size]
        y = sol.y[:, -1]
    th, vel = ref[:, :n], ref[:, n:]
    assert np.max(np.abs(r.series["r"] - np.abs(np.exp(1j * th).mean(axis=1)))) < 1e-6
    assert np.max(np.abs(r.series["frequency_spread"] - (vel.max(axis=1) - vel.min(axis=1)))) < 1e-6
    received = np.array([flow(row)[node] for row in th])
    assert np.max(np.abs(r.series["power_received"] - received)) < 1e-6
    assert np.max(np.abs(r.node["frequency"] - vel[-1])) < 1e-6
    assert np.max(np.abs(r.node["phase_change"] - (th[-1] - y0[:n]))) < 1e-6
    # the fault matters: without it the run ends elsewhere
    plain = simulate("PM-117", g, power=power, damping=damping, coupling=k, initial=y0, max_time=20.0)
    assert np.max(np.abs(plain.node["frequency"] - r.node["frequency"])) > 1e-3


def test_swing_uncoupled_rotors_closed_form() -> None:
    """Without lines (K = 0) each machine obeys d2 theta/dt2 = P - alpha d theta/dt,
    which is solved exactly: velocity P/alpha + (v0 - P/alpha) e^{-alpha t} and the
    matching phase.  Three machines with different power, damping and start.

    With a fault on node 0 (it absorbs 0.6 more during [2, 5)) the solution is
    the same formula applied to the three stretches in turn, with P lowered by
    0.6 on the middle one.  This checks the sign, the timing and the restart of
    the integration at the jumps, to integration accuracy."""
    g = path(3)
    power, damping = np.array([0.8, -1.1, 0.3]), np.array([0.25, 0.1, 0.6])
    th0, v0 = np.array([0.4, -1.0, 2.0]), np.array([0.5, 0.0, -0.7])
    t_end = 9.0
    r = simulate("PM-117", g, power=power, damping=damping, coupling=0.0,
                 initial=np.concatenate([th0, v0]), max_time=t_end)
    for i in range(3):
        th, vel = analytic.swing_free_rotor(t_end, power[i], damping[i], th0[i], v0[i])
        assert r.node["frequency"][i] == pytest.approx(float(vel), abs=1e-9)
        assert r.node["phase_change"][i] == pytest.approx(float(th) - th0[i], abs=1e-9)
    assert np.all(np.abs(r.series["power_received"]) == 0.0)

    f = simulate("PM-117", g, power=power, damping=damping, coupling=0.0, fault_node=0,
                 fault_power=0.6, fault_start=2.0, fault_duration=3.0,
                 initial=np.concatenate([th0, v0]), max_time=t_end)
    th, vel = th0[0], v0[0]
    for span, p_now in ((2.0, power[0]), (3.0, power[0] - 0.6), (4.0, power[0])):
        th, vel = (float(x) for x in analytic.swing_free_rotor(span, p_now, damping[0], th, vel))
    assert f.node["frequency"][0] == pytest.approx(vel, abs=1e-9)
    assert f.node["phase_change"][0] == pytest.approx(th - th0[0], abs=1e-9)
    # the other machines are not affected (the solver takes other steps, hence not bit for bit)
    assert np.max(np.abs(f.node["frequency"][1:] - r.node["frequency"][1:])) < 1e-9


def test_swing_mean_frequency_closed_form() -> None:
    """Summing Eq. (20) over the nodes of an undirected network cancels the
    coupling terms in pairs, so with one damping alpha for all nodes the mean
    velocity obeys a linear equation whatever the network and the coupling:
    mean velocity = P/alpha + (v0 - P/alpha) e^{-alpha t}, P the mean power.

    Checked on a weighted random graph of 40 nodes with unbalanced powers,
    strong coupling and random phases, at five times, to integration accuracy.
    Also: the velocity of a phase-locked state is sum(P)/sum(alpha) with a
    damping per node, checked on the state the run starts from by default."""
    rng = np.random.default_rng(8)
    n = 40
    base = erdos_renyi(n, 5.0, seed=3)
    a = base.to_scipy().tocoo()
    keep = a.row < a.col
    g = StaticGraph.from_edges(n, a.row[keep], a.col[keep], rng.uniform(0.2, 2.0, int(keep.sum())))
    power = rng.normal(0.3, 1.0, n)
    y0 = np.concatenate([rng.uniform(-np.pi, np.pi, n), rng.normal(0.2, 1.0, n)])
    for t_end in (0.5, 2.0, 5.0, 12.0, 30.0):
        r = simulate("PM-117", g, power=power, damping=0.3, coupling=2.5, initial=y0, max_time=t_end)
        want = float(analytic.swing_mean_frequency(t_end, float(power.mean()), 0.3, float(y0[n:].mean())))
        assert float(r.node["frequency"].mean()) == pytest.approx(want, abs=1e-9)

    damping = rng.uniform(0.05, 0.5, n)
    r = simulate("PM-117", g, power=0.2 * power, damping=damping, coupling=6.0, max_time=10.0)
    v = analytic.swing_synchronous_frequency(0.2 * power, damping)
    assert abs(v) > 1e-3
    # started in the locked state: every node keeps the common velocity, nothing moves relatively
    assert np.max(np.abs(r.node["frequency"] - v)) < 1e-9
    assert np.max(r.series["frequency_spread"]) < 1e-9
    assert np.max(np.abs(r.node["phase_change"] - v * 10.0)) < 1e-8


def test_swing_locked_state_of_fig_3a() -> None:
    """The circuit of Fig. 3a, Eq. (21), with the powers of the Fig. 4 caption
    (machine -2, generators +1 each).  At rest Eq. (21) gives
    0 = P_1 + 2 P^MAX sin(theta_2 - theta_1), so the generators lead the machine
    by arcsin(1/P^MAX) and a locked state exists only for P^MAX >= 1 (the point
    where the curves of Fig. 5a start).

    * The default start is that state: phase differences as computed, the
      machine receives exactly the 2 units it consumes, and nothing moves.
    * A run started elsewhere (all phases equal, at rest) settles on it.
    * For P^MAX < 1 the default start is refused."""
    for pmax in (1.05, 1.5, 4.0):
        lead = analytic.swing_star_locked_difference(-2.0, 2, pmax)
        assert lead == pytest.approx(np.arcsin(1.0 / pmax))
        r = simulate("PM-117", FIG_3A, power=POWER_3A, coupling=pmax, max_time=40.0)
        assert np.max(r.series["frequency_spread"]) < 1e-9
        assert np.max(np.abs(r.series["power_received"] - 2.0)) < 1e-9
        assert np.max(np.abs(r.node["phase_change"])) < 1e-8
        assert r.node["phase"][1] - r.node["phase"][0] == pytest.approx(lead, abs=1e-10)
        assert r.node["phase"][2] - r.node["phase"][0] == pytest.approx(lead, abs=1e-10)

    r = simulate("PM-117", FIG_3A, power=POWER_3A, coupling=4.0, damping=0.5, initial=[0.0, 0.0, 0.0],
                 max_time=150.0)
    lead = analytic.swing_star_locked_difference(-2.0, 2, 4.0)
    assert r.node["phase"][1] - r.node["phase"][0] == pytest.approx(lead, abs=1e-8)
    assert r.scalars["final_frequency_spread"] < 1e-8
    assert r.scalars["final_power_received"] == pytest.approx(2.0, abs=1e-8)

    with pytest.raises(ValueError, match="no phase-locked state"):
        simulate("PM-117", FIG_3A, power=POWER_3A, coupling=0.9, max_time=10.0)
    with pytest.raises(ValueError, match="more than the lines can carry"):
        analytic.swing_star_locked_difference(-2.0, 2, 0.9)
    # with start = 'random' the same grid runs, and cannot be in step
    r = simulate("PM-117", FIG_3A, power=POWER_3A, coupling=0.9, start="random", max_time=200.0)
    assert r.scalars["late_max_frequency_spread"] > 1.0


def test_swing_fig_4_fault_outcomes() -> None:
    """Fig. 4: the circuit of Fig. 3a in steady operation, alpha = 0.1; from
    time 50 the machine absorbs dP more for a time dt = 2.

    The paper does not print P^MAX for this figure.  1.5 is used here because
    two things drawn in the figure fix it: the phase difference theta_1 - theta_2
    before the fault is about -0.73 (panel b; arcsin(1/1.5) = 0.730), and the
    delivered power swings between -3 and +3 once the grid is out of step
    (panel c; the amplitude is 2 P^MAX).

    * dP = 1 (panel b): 'the network after the perturbation returns to stable
      operation'.  At time 200 the velocities agree again, the machine receives
      2 units, and theta_1 - theta_2 is back at its value before the fault (the
      paper allows a shift by a multiple of 2 pi; the shift here is 0).
    * dP = 1.5 (panel c): 'does not return to stable operation'.  The phase
      difference keeps running; panel c shows it near -4150 at time 200.  This
      run gives -4144; the test allows 100 either way for reading the figure.

    Not asserted: the 'average slope of about 24 rad/time unit' of the text,
    see docs/REGISTRY_ISSUES.md 9.x."""
    lead = analytic.swing_star_locked_difference(-2.0, 2, 1.5)
    ok = simulate("PM-117", FIG_3A, power=POWER_3A, coupling=1.5, fault_power=1.0, max_time=200.0)
    assert lead == pytest.approx(0.730, abs=5e-4)
    # before the fault: steady
    before = ok.t < 50.0
    assert np.max(ok.series["frequency_spread"][before]) < 1e-9
    assert np.max(np.abs(ok.series["power_received"][before] - 2.0)) < 1e-9
    # the fault shakes it
    assert np.max(ok.series["frequency_spread"]) > 0.5
    # ... and it recovers
    assert ok.scalars["final_frequency_spread"] < 2e-3
    assert ok.scalars["final_power_received"] == pytest.approx(2.0, abs=2e-3)
    shift = ok.node["phase_change"][0] - ok.node["phase_change"][1]
    assert abs(shift) < 2e-3

    lost = simulate("PM-117", FIG_3A, power=POWER_3A, coupling=1.5, fault_power=1.5, max_time=200.0)
    assert lost.scalars["final_frequency_spread"] > 20.0
    drift = lost.node["phase_change"][0] - lost.node["phase_change"][1]
    assert drift == pytest.approx(-4150.0, abs=100.0)
    # the delivered power keeps swinging with amplitude 2 P^MAX = 3
    late = lost.series["power_received"][lost.t > 100.0]
    assert late.max() > 2.5 and late.min() < -2.5 and np.abs(late).max() <= 3.0 + 1e-9
    # after the fault the generators run ahead and the machine behind; the mean
    # velocity returns to 0 as exp(-alpha t) because supply and demand balance
    assert lost.node["frequency"][0] < -15.0 and lost.node["frequency"][1] > 5.0
    assert abs(float(lost.node["frequency"].mean())) < 1e-6


#: Fig. 5a: smallest fault dP that leaves the circuit of Fig. 3a out of step, read
#: off the plot (axis ticks every 5 units; reading accuracy about 0.3):
#: (duration dt, P^MAX, threshold)
FIG_5A = [(0.25, 1.4, 6.7), (0.25, 4.2, 24.3), (0.5, 7.8, 21.8), (0.75, 7.8, 17.5), (2.0, 7.8, 15.2),
          (5.0, 7.8, 15.2)]


@pytest.mark.parametrize(("duration", "pmax", "threshold"), FIG_5A)
def test_swing_fig_5a_thresholds(duration: float, pmax: float, threshold: float) -> None:
    """Fig. 5a: the threshold fault for the circuit of Fig. 3a (alpha = 0.1,
    machine -2, generators +1) as a function of P^MAX, for several durations.

    For each value read off the plot, a fault 0.6 below it must leave the grid
    in step and a fault 0.6 above it must not (0.6: twice the reading accuracy
    of the plot).  'In step' is judged 150 time units after the start of the
    fault by the spread of the velocities, which is then either below 0.01 or
    above 10; the paper does not state its criterion.  The curves for dt = 2
    and dt = 5 coincide in the plot, as the text says for long pulses."""
    def spread(extra: float) -> float:
        r = simulate("PM-117", FIG_3A, power=POWER_3A, coupling=pmax, fault_power=extra,
                     fault_duration=duration, max_time=200.0)
        return float(r.scalars["final_frequency_spread"])

    assert spread(threshold - 0.6) < 0.01
    assert spread(threshold + 0.6) > 10.0
