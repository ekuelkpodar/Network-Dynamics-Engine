"""Verification of the tipping-element network (PM-206) against Krönke et al.,
'Dynamics of tipping cascades on complex networks', Phys. Rev. E 101, 042311
(2020), read as arXiv:1905.05476v2.  Section, equation and figure numbers are
that paper's.  a = 4, b = 1, x0 = 0.5, Δr = 0.01 and ε = 0.005 are its values
(Sec. II C) and the model's defaults."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from unde import analytic, simulate
from unde.substrates import generators
from unde.substrates.static import StaticGraph

A, B, X0, EPS = 4.0, 1.0, 0.5, 0.005
R_CRIT = analytic.cusp_critical_control(A, B)


def _slope(x: float) -> float:
    """d/dx of the right-hand side of Eq. 1."""
    return -3 * A * (x - X0) ** 2 + B


def _chain() -> StaticGraph:
    """Two elements, 0 -> 1."""
    return StaticGraph.from_edges(2, [0], [1], directed=True)


def test_fold_of_the_cubic() -> None:
    """Eq. 1 written out: at r_crit the lower resting state and the unstable one
    coincide where the slope is zero; for a = 4, b = 1 the resting states at
    r = 0 are 0 and 1 (Sec. II C) and r_crit is 0.19245, not the 0.183 printed."""
    assert pytest.approx(0.19245008972987526, rel=1e-12) == R_CRIT
    y = -math.sqrt(B / (3 * A))
    assert -A * y ** 3 + B * y + R_CRIT == pytest.approx(0.0, abs=1e-15)
    assert analytic.cusp_resting_states(0.0, A, B, X0) == pytest.approx((0.0, 0.5, 1.0), abs=1e-9)
    assert len(analytic.cusp_resting_states(R_CRIT - 1e-6, A, B, X0)) == 3
    assert len(analytic.cusp_resting_states(R_CRIT + 1e-6, A, B, X0)) == 1


@pytest.mark.parametrize("step", [0.01, 0.004, 0.003, 0.02])
def test_an_uncoupled_element_tips_at_the_first_raise_that_beats_the_rest_speed(step: float) -> None:
    """Without coupling the start node is Eq. 1 alone.  Its state creeps past the
    vanished resting state at speed r - r_crit, so the procedure of Sec. II C
    (raise r by Δr whenever every |dx/dt| < ε) keeps raising r until
    r - r_crit > ε: the element tips at the first multiple of Δr above
    r_crit + ε.  It then rests within ε / |slope| of the exact upper root."""
    run = simulate("PM-206", _chain(), coupling=0.0, ramp_step=step, initial=[0])
    expected = step * math.ceil((R_CRIT + EPS) / step)
    assert run.stop_reason == "absorbed"
    assert run.scalars["control_parameter"] == pytest.approx(expected, abs=1e-12)
    upper = analytic.cusp_resting_states(expected, A, B, X0)[-1]
    assert abs(run.node["x"][0] - upper) <= EPS / abs(_slope(upper))
    assert run.node["x"][1] == 0.0 and run.scalars["n_tipped"] == 1
    assert run.scalars["cascade_size"] == 0.0 and run.scalars["n_reachable"] == 1


@pytest.mark.parametrize(("coupling", "follows"), [(0.10, False), (0.17, False), (0.185, True),
                                                   (0.19, True), (0.25, True)])
def test_two_elements_exact_resting_states(coupling: float, follows: bool) -> None:
    """Element 0 drives element 1 and feels nothing back, so its resting state
    x_0 is the upper root of Eq. 1 at r = 0.20, and element 1 obeys Eq. 1 with
    control parameter d x_0 (Sec. II A).  Element 1 follows when d x_0 exceeds
    r_crit by more than ε; when d x_0 < r_crit it rests at the lower root."""
    run = simulate("PM-206", _chain(), coupling=coupling, initial=[0])
    x0 = analytic.cusp_resting_states(0.20, A, B, X0)[-1]
    assert follows == (coupling * x0 > R_CRIT + EPS)
    assert follows or coupling * x0 < R_CRIT
    assert abs(run.node["x"][0] - x0) <= EPS / abs(_slope(x0))
    roots = analytic.cusp_resting_states(coupling * x0, A, B, X0)
    target = roots[-1] if follows else roots[0]
    # the control parameter of element 1 is known to coupling * (error of x_0)
    slack = (EPS + coupling * EPS / abs(_slope(x0))) / abs(_slope(target))
    assert abs(run.node["x"][1] - target) <= slack
    assert run.scalars["cascade_size"] == (1.0 if follows else 0.0)
    assert run.node["final_state"].tolist() == [1, int(follows)]


def test_between_the_fold_and_the_rest_speed_the_second_element_is_left_creeping() -> None:
    """For r_crit < d x_0 < r_crit + ε element 1 has no lower resting state any
    more, but passes the place where it was at a speed d x_0 - r_crit < ε.  The
    procedure of Sec. II C, taken literally, calls that rest and stops: the
    element is counted as not tipped, close to the vanished resting state
    x0 - sqrt(b / (3a)) = 0.211, and moving slower than ε."""
    d = 0.18
    run = simulate("PM-206", _chain(), coupling=d, initial=[0])
    x0, x1 = float(run.node["x"][0]), float(run.node["x"][1])
    assert R_CRIT < d * x0 < R_CRIT + EPS
    speed = -A * (x1 - X0) ** 3 + B * (x1 - X0) + d * x0
    assert 0.0 < speed < EPS
    # where the speed of Eq. 1 is below ε: within sqrt((ε - (d x_0 - r_crit)) / sqrt(3ab)) of the fold
    assert abs(x1 - (X0 - math.sqrt(B / (3 * A)))) <= math.sqrt((EPS - (d * x0 - R_CRIT)) / math.sqrt(3 * A * B))
    assert run.scalars["cascade_size"] == 0.0 and run.stop_reason == "absorbed"


def test_critical_coupling_of_two_elements_is_the_published_0183() -> None:
    """Sec. II A and the caption of Fig. 3: for two elements with one-way
    coupling the critical coupling strength is d_c ≈ 0.183.  With the
    procedure of Sec. II C it is (r_crit + ε) / x_0 = 0.18284, x_0 = 1.07985
    being where the first element rests; bisection on the engine must give
    that, and it rounds to the published three digits."""
    lo, hi = 0.17, 0.20
    while hi - lo > 2e-5:
        mid = 0.5 * (lo + hi)
        tipped = simulate("PM-206", _chain(), coupling=mid, initial=[0]).scalars["cascade_size"] == 1.0
        lo, hi = (lo, mid) if tipped else (mid, hi)
    d_c = 0.5 * (lo + hi)
    x0 = analytic.cusp_resting_states(0.20, A, B, X0)[-1]
    # x_0 is reached only to within ε / |slope|
    assert d_c == pytest.approx((R_CRIT + EPS) / x0, abs=2e-4)
    assert round(d_c, 3) == 0.183


def test_a_link_acts_from_its_tail_to_its_head_only() -> None:
    """Text after Fig. 1: with a_21 = 1 and a_12 = 0 element 1 acts on element 2
    and not the reverse.  Started at the driven element, the driver is not
    touched at all, however strong the coupling."""
    run = simulate("PM-206", _chain(), coupling=0.5, initial=[1])
    assert run.node["final_state"].tolist() == [0, 1]
    assert run.node["x"][0] == 0.0
    assert run.scalars["n_reachable"] == 0 and run.scalars["cascade_size"] == 0.0


def _reference(drive: NDArray[np.float64], start: int, d: float) -> tuple[NDArray[np.bool_], float]:
    """The four steps of Sec. II C written independently of the engine, with a
    different integrator (LSODA, the method behind the source's 'odeint') and a
    dense matrix.  ``drive[i, j]`` = 1 when j has a link to i."""
    n = drive.shape[0]
    x, r = np.zeros(n), np.zeros(n)

    def rhs(t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(-A * (x - X0) ** 3 + B * (x - X0) + r + d * drive @ x)

    while True:
        r[start] += 0.01
        while True:
            x = solve_ivp(rhs, (0.0, 0.5), x, method="LSODA", rtol=1e-10, atol=1e-12).y[:, -1]
            if np.abs(rhs(0.0, x)).max() < EPS:
                break
        if (x > X0).any():
            return x > X0, float(r[start])


@pytest.mark.parametrize(("seed", "coupling"), [(1, 0.12), (2, 0.15), (3, 0.17), (4, 0.2), (5, 0.3)])
def test_small_networks_against_an_independent_integration(seed: int, coupling: float) -> None:
    g = generators.directed_random(14, 3.0, seed=seed)
    drive = np.asarray(g.to_scipy().todense(), np.float64).T
    run = simulate("PM-206", g, coupling=coupling, initial=[0])
    tipped, control = _reference(drive, 0, coupling)
    assert run.node["final_state"].astype(bool).tolist() == tipped.tolist()
    assert run.scalars["control_parameter"] == pytest.approx(control, abs=1e-12)
    # the cascade size counts tipped nodes other than the start among those it can reach
    reach = np.linalg.matrix_power(np.eye(14) + drive.T, 14)[0] > 0
    assert run.scalars["n_reachable"] == int(reach.sum()) - 1
    if run.scalars["n_reachable"]:
        assert run.scalars["cascade_size"] == pytest.approx(
            (int(tipped.sum()) - 1) / run.scalars["n_reachable"])


def test_cascade_statistics_on_random_networks_of_fig_6() -> None:
    """Fig. 6, first row: random networks with N = 100 and <k> ≈ 5, one cascade
    on each of 100 networks.  The caption: the three coupling strengths are 'one
    where almost no cascades occur; one where in about half of the simulations
    cascades are triggered; and one where in almost all simulations cascades
    are triggered'; the panels are labelled d = 0.14, 0.16 and (misprinted as
    0.14 again; the step between panels is 0.02) 0.18.  The distribution of L
    is 'bimodal ... very small cascades (L ≈ 0) and very large cascades
    (L ≈ 1)' (Sec. III A).

    Here 50 networks per coupling strength, with link probability 5/(N - 1)
    (the source's '<k> ≈ p(N - 1)').  The bounds are four binomial standard
    deviations for 50 trials: around 1/2 for 'about half' (sd 0.07), and from
    0.05 and 0.95 for 'almost none' and 'almost all' (sd 0.03)."""
    share = {}
    for d in (0.14, 0.16, 0.18):
        sizes = []
        for k in range(50):
            g = generators.directed_random(100, 5.0, seed=1000 + k)
            sizes.append(simulate("PM-206", g, coupling=d, initial=1, seed=k).scalars["cascade_size"])
        arr = np.asarray(sizes)
        share[d] = float(np.mean(arr > 0.9))
        assert float(np.mean((arr > 0.1) & (arr < 0.9))) <= 0.1  # bimodal
    assert share[0.14] <= 0.05 + 4 * 0.03
    assert abs(share[0.16] - 0.5) <= 4 * 0.07
    assert share[0.18] >= 0.95 - 4 * 0.03
