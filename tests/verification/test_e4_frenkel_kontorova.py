"""Verification of the Frenkel-Kontorova model (PM-171) against Braun and
Kivshar, Physics Reports 306, 1-108 (1998): the equation of motion and the
Hamiltonian (Eqs. 2.11, 2.13, 2.15, 5.7), the wave spectrum (Eqs. 2.17-2.19),
the static kink and its Peierls-Nabarro barrier (Eqs. 2.34, 2.50, 2.58, 2.62,
2.64, 2.65), the sine-Gordon kink and breather energies (Eqs. 2.32, 2.38), and
the simulation results the source reports in its Sec. 2.4 (Fig. 6 and the
trapping of a narrow kink).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import root

from unde import analytic, simulate
from unde.engines.e4_chains import fk_energy, fk_force, fk_kink_coordinate, sg_kink_chain

TWO_PI = 2.0 * math.pi


def _independent_static_kink(g: float, saddle: bool) -> tuple[float, np.ndarray]:
    """Eq. 2.58 on a chain with fixed ends (2 pi to the left, 0 to the right),
    solved here with a general-purpose root finder and a dense Jacobian:
    nothing is shared with ``unde.analytic.fk_static_kink``."""
    n = 121 if saddle else 120
    sites = np.arange(n)
    start = 4.0 * np.arctan(np.exp(-(sites - (n - 1) / 2.0) / math.sqrt(g)))

    def equations(u: np.ndarray) -> np.ndarray:
        padded = np.concatenate([[TWO_PI], u, [0.0]])
        return g * (padded[2:] + padded[:-2] - 2.0 * u) - np.sin(u)

    def jacobian(u: np.ndarray) -> np.ndarray:
        return np.diag(-2.0 * g - np.cos(u)) + g * (np.eye(n, k=1) + np.eye(n, k=-1))

    found = root(equations, start, jac=jacobian, method="hybr", tol=1e-15)
    u = found.x
    assert np.abs(equations(u)).max() < 1e-12
    padded = np.concatenate([[TWO_PI], u, [0.0]])
    return float(np.sum(1.0 - np.cos(u)) + 0.5 * g * np.sum(np.diff(padded) ** 2)), u


def test_force_is_minus_the_gradient_of_the_hamiltonian_of_eq_2_11() -> None:
    """Eq. 2.13 follows from Eq. 2.11: the force the engine integrates is the
    numerical derivative of the energy it reports, on a ring with kinks."""
    rng = np.random.default_rng(3)
    for kinks in (0, 1, -2):
        u = rng.normal(0.0, 1.5, 9)
        v = np.zeros(9)
        force = fk_force(u, 0.37, kinks)
        for i in range(9):
            step = np.zeros(9)
            step[i] = 1e-5
            slope = (fk_energy(u + step, v, 0.37, kinks)[0] - fk_energy(u - step, v, 0.37, kinks)[0]) / 2e-5
            assert force[i] == pytest.approx(-slope, abs=1e-8)
    # shifting every atom by one site (u_n -> u_(n+1) with the boundary condition) changes nothing
    u = rng.normal(0.0, 1.5, 9)
    moved = np.roll(u, -1)
    moved[-1] -= TWO_PI * 2
    assert fk_energy(moved, np.zeros(9), 0.37, 2)[0] == pytest.approx(fk_energy(u, np.zeros(9), 0.37, 2)[0])
    assert np.allclose(np.roll(fk_force(u, 0.37, 2), -1), fk_force(moved, 0.37, 2))


@pytest.mark.parametrize(("atoms", "mode"), [(16, 0), (16, 3), (16, 8), (25, 12)])
def test_small_waves_follow_the_dispersion_relation_of_eq_2_17(atoms: int, mode: int) -> None:
    """A standing wave of amplitude A stays A cos(kappa n) cos(omega t) with
    omega^2 = 1 + 2 g (1 - cos kappa); the nonlinear correction is of relative
    order A^2 = 1e-12."""
    g, amplitude, until = 0.7, 1e-6, 37.3
    kappa = TWO_PI * mode / atoms
    omega = math.sqrt(1.0 + 2.0 * g * (1.0 - math.cos(kappa)))
    assert analytic.fk_phonon_frequency(g, kappa) == pytest.approx(omega, rel=1e-14)
    run = simulate("PM-171", max_time=until, coupling=g, atoms=atoms, kinks=0, start="wave",
                   amplitude=amplitude, mode=mode)
    shape = amplitude * np.cos(kappa * np.arange(atoms))
    assert np.allclose(run.events["displacement"], shape * math.cos(omega * until), rtol=0, atol=1e-14)
    assert np.allclose(run.events["velocity"], -omega * shape * math.sin(omega * until), rtol=0, atol=1e-14)
    # the edges of the band, Eqs. 2.18 and 2.19
    assert analytic.fk_phonon_frequency(g, 0.0) == 1.0
    assert analytic.fk_phonon_frequency(g, math.pi) == pytest.approx(math.sqrt(1.0 + 4.0 * g))


def test_friction_damps_a_small_wave_as_eq_5_7_says() -> None:
    """Eq. 5.7 without the random force, linearised: every mode is a damped
    oscillator, u(t) = A exp(-eta t / 2) [cos(w t) + eta / (2 w) sin(w t)] with
    w^2 = omega^2 - eta^2 / 4."""
    g, eta, amplitude, until, atoms, mode = 0.7, 0.3, 1e-6, 21.7, 12, 2
    omega2 = 1.0 + 2.0 * g * (1.0 - math.cos(TWO_PI * mode / atoms))
    w = math.sqrt(omega2 - eta * eta / 4.0)
    run = simulate("PM-171", max_time=until, coupling=g, atoms=atoms, kinks=0, start="wave",
                   amplitude=amplitude, mode=mode, friction=eta)
    factor = math.exp(-eta * until / 2.0) * (math.cos(w * until) + eta / (2.0 * w) * math.sin(w * until))
    shape = amplitude * np.cos(TWO_PI * mode * np.arange(atoms) / atoms)
    assert np.allclose(run.events["displacement"], shape * factor, rtol=0, atol=1e-14)
    rate = -math.exp(-eta * until / 2.0) * omega2 / w * math.sin(w * until)
    assert np.allclose(run.events["velocity"], shape * rate, rtol=0, atol=1e-14)
    # the energy lost is the work of the friction: d(energy)/dt = -eta sum of v_n^2 = -2 eta (kinetic energy)
    energy, kinetic, t = run.series["energy"], run.series["kinetic_energy"], run.t
    work = -2.0 * eta * float(np.sum(0.5 * (kinetic[1:] + kinetic[:-1]) * np.diff(t)))
    assert energy[-1] - energy[0] == pytest.approx(work, rel=2e-3)  # trapezoid rule on 200 intervals


def test_energy_is_conserved_without_friction() -> None:
    """The isolated chain is Hamiltonian: a fast kink that sheds waves and a
    large breather keep their total energy."""
    kink = simulate("PM-171", max_time=200.0)
    assert abs(kink.scalars["energy_change"]) < 1e-8 * kink.series["energy"][0]
    assert np.ptp(kink.series["energy"]) < 1e-8 * kink.series["energy"][0]
    assert kink.series["kinetic_energy"].max() > 1.0  # and a good part of it moves about
    breather = simulate("PM-171", max_time=200.0, kinks=0, start="breather", breather_frequency=0.3)
    assert np.ptp(breather.series["energy"]) < 1e-8 * breather.series["energy"][0]


@pytest.mark.parametrize("g", [0.5, 1.0])
def test_a_kink_with_friction_comes_to_rest_in_the_static_states_of_eq_2_58(g: float) -> None:
    """With friction the chain relaxes to a stationary state.  Started with its
    centre between two atoms it ends in the state of lowest energy; started
    with its centre on an atom it stays, by symmetry, on the saddle state of
    the source's Fig. 2b for as long as rounding takes to break the symmetry.
    Both are compared with an independent solution of Eq. 2.58."""
    low_energy, low = _independent_static_kink(g, saddle=False)
    top_energy, top = _independent_static_kink(g, saddle=True)

    rest = simulate("PM-171", max_time=400.0, coupling=g, atoms=120, position=59.5, velocity=0.0, friction=0.5)
    assert rest.series["kinetic_energy"][-1] < 1e-20
    assert np.all(np.diff(rest.series["energy"]) < 1e-12)  # friction only takes energy out
    assert rest.series["energy"][-1] == pytest.approx(low_energy, rel=1e-12)
    assert np.allclose(rest.events["displacement"], low, rtol=0, atol=1e-9)
    assert rest.scalars["final_kink_position"] == pytest.approx(59.5, abs=1e-9)

    perched = simulate("PM-171", max_time=60.0, coupling=g, atoms=121, position=60.0, velocity=0.0, friction=0.5)
    assert perched.series["energy"][-1] == pytest.approx(top_energy, rel=1e-9)
    assert np.allclose(perched.events["displacement"], top, rtol=0, atol=1e-6)
    assert perched.events["displacement"][60] == pytest.approx(math.pi, abs=1e-6)  # the atom on top

    # the closed-form module's own solver gives the same two states
    assert analytic.fk_static_kink(g).energy == pytest.approx(low_energy, rel=1e-13)
    assert analytic.fk_static_kink(g, saddle=True).energy == pytest.approx(top_energy, rel=1e-13)
    assert analytic.fk_pn_barrier(g) == pytest.approx(top_energy - low_energy, rel=1e-9)
    # one is a minimum of the energy, the other a saddle with one falling direction
    assert analytic.fk_static_kink(g).lowest_squared_frequency > 0
    assert analytic.fk_static_kink(g, saddle=True).lowest_squared_frequency < 0


def test_kink_energy_and_barrier_in_the_limits_of_the_source() -> None:
    """Sec. 2.3: for large g the kink's energy is that of the sine-Gordon kink,
    8 sqrt(g) (Eq. 2.34); for small g it is 2 pi^2 g (1 - 2 g) (Eq. 2.64) and
    the barrier is 2 - pi^2 g (Eq. 2.65)."""
    # the correction to Eq. 2.34 falls as 1/g: 1.4e-3 at g = 9, 1.4e-4 at g = 100 (relative)
    for g, bound in ((9.0, 2e-3), (100.0, 2e-4), (2500.0, 1e-5)):
        low = analytic.fk_kink_energy(g)
        assert low < analytic.fk_sg_kink_energy(g)
        assert low == pytest.approx(8.0 * math.sqrt(g), rel=bound)
    # the weak-coupling forms are the lowest approximation: their error falls faster than g
    for g, bound in ((0.01, 1e-3), (0.002, 1e-4)):
        assert analytic.fk_kink_energy(g) == pytest.approx(analytic.fk_kink_energy_weak_coupling(g), rel=bound)
        assert analytic.fk_kink_energy_weak_coupling(g) == pytest.approx(2 * math.pi ** 2 * g * (1 - 2 * g))
    for g, bound in ((0.01, 2e-3), (0.002, 1e-4)):
        assert analytic.fk_pn_barrier(g) == pytest.approx(analytic.fk_pn_barrier_weak_coupling(g), rel=bound)
    assert analytic.fk_pn_barrier_weak_coupling(0.01) == pytest.approx(2.0 - math.pi ** 2 * 0.01)
    # the barrier falls steeply with g (Fig. 3): about 1.57 at sqrt(g) = 0.22, below 1e-5 at sqrt(g) = 2
    assert 1.5 < analytic.fk_pn_barrier(0.05) < 1.6
    assert analytic.fk_pn_barrier(4.0) < 1e-5


def test_barrier_at_strong_coupling_has_the_prefactor_of_eq_2_62() -> None:
    """Eq. 2.62: E_PN = A g exp(-pi^2 sqrt(g)) for g to infinity, with
    A = 712.26784 (Lazutkin et al., quoted by the source).  The barrier is
    computed from the two static states at sqrt(g) = 2, 2.5 and 3 (beyond that
    it is lost in the rounding of double precision), and
    E_PN exp(pi^2 sqrt(g)) / g is extrapolated to 1 / sqrt(g) = 0 with the
    parabola through the three values.  The parabola leaves out the higher
    powers of 1 / sqrt(g): the extrapolation gives 712.06, within 0.03% of A.
    (With 60-digit arithmetic and sqrt(g) = 5, 6, 7 the same extrapolation gave
    712.27; that calculation is not part of the test suite.)"""
    x = np.array([1 / 2.0, 1 / 2.5, 1 / 3.0])
    scaled = np.array([analytic.fk_pn_barrier(1 / xi ** 2) * math.exp(math.pi ** 2 / xi) * xi ** 2 for xi in x])
    assert np.all(np.diff(scaled) > 0) and scaled[-1] < 712.26784  # rises towards A from below
    limit = float(np.polyval(np.polyfit(x, scaled, 2), 0.0))
    assert limit == pytest.approx(712.26784, rel=1e-3)
    assert analytic.fk_pn_barrier_strong_coupling(4.0) == pytest.approx(712.26784 * 4.0 * math.exp(-2 * math.pi ** 2))
    # "the kink dressing leads to increasing of the PN energy in 1.13 times" over Eq. 2.50, for g to infinity
    assert analytic.fk_pn_barrier_strong_coupling(400.0) / analytic.fk_pn_barrier_bare(400.0) == pytest.approx(
        1.13, abs=0.005)
    assert analytic.fk_pn_barrier_bare(1.0) == pytest.approx(
        32 * math.pi ** 2 / math.sinh(math.pi ** 2) * (1 + 1 / (2 * math.pi ** 2)), rel=1e-12)


def test_a_trapped_kink_swings_with_the_peierls_nabarro_frequency() -> None:
    """Sec. 2.4.3: a kink displaced a little from the bottom of the
    Peierls-Nabarro well oscillates about it.  The frequency measured in a
    run is the one obtained from the matrix of second derivatives of the energy
    at the static kink (no dynamics involved).  The kink starts 0.02 sites from
    the bottom, an amplitude of 0.13 in the units in which the well has period
    2 pi; a pendulum of that amplitude is slower than the small-amplitude limit
    by the factor 1 - 0.13^2 / 16 = 0.9989."""
    g = 1.0
    run = simulate("PM-171", max_time=200.0, coupling=g, atoms=100, position=49.52, velocity=0.0)
    x, t = run.series["kink_position"] - 49.5, run.t
    rising = [t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i]) for i in range(x.size - 1) if x[i] < 0 <= x[i + 1]]
    assert len(rising) >= 7
    measured = TWO_PI / float(np.mean(np.diff(rising)))
    expected = analytic.fk_pn_frequency(g)
    assert expected == pytest.approx(0.24584, abs=1e-5)
    assert measured == pytest.approx(expected * (1.0 - (0.0215 * TWO_PI) ** 2 / 16.0), rel=2e-3)
    assert 0.019 < x.max() < 0.023 and -0.023 < x.min() < -0.019  # it stays in its well


def test_fast_kink_slows_down_as_in_figure_6() -> None:
    """Fig. 6 (after Peyrard and Kruskal): a kink launched at 0.8 c in the
    chain with sqrt(g) = 0.95 loses most of its velocity at once, settles on a
    slowly falling plateau that starts near v1 = 0.14 c, and drops to a second
    plateau near v2 = 0.08 c at about tau = t sqrt(g) = 1350.  The values are
    read off the figure (to about 0.02 c and 100 in tau).  The same run on
    rings of 1200 and of 2400 atoms gave the same velocities to 3e-4 c."""
    root_g = 0.95
    run = simulate("PM-171", max_time=1700.0 / root_g, coupling=root_g ** 2, velocity=0.8, atoms=1200)
    tau, x = run.t * root_g, run.series["kink_position"]
    # the kink coordinate is a sum over the atoms; for a profile 0.57 sites wide (0.95 / gamma) its
    # rate differs from the 0.8 of the continuous profile by a little over 1%
    assert run.series["kink_velocity"][0] == pytest.approx(0.8, abs=0.02)

    def mean_velocity(start: float, end: float) -> float:
        a, b = int(np.searchsorted(tau, start)), int(np.searchsorted(tau, end))
        return float((x[b] - x[a]) / (tau[b] - tau[a]))  # sites per unit of tau = units of c

    assert mean_velocity(0.0, 85.0) > 0.3          # the first, fast loss is still under way
    assert 0.12 < mean_velocity(170.0, 510.0) < 0.16    # first plateau, v1
    assert mean_velocity(1020.0, 1190.0) > 0.10         # still on it shortly before t2
    assert 0.06 < mean_velocity(1530.0, 1700.0) < 0.10  # second plateau, v2
    # the fall between the plateaus happens between tau = 1190 and 1530
    steps = [mean_velocity(a, a + 85.0) for a in np.arange(170.0, 1700.0 - 85.0, 85.0)]
    drops = -np.diff(steps)
    assert 1190.0 - 85.0 <= 170.0 + 85.0 * (int(np.argmax(drops)) + 1) <= 1530.0
    assert abs(run.scalars["energy_change"]) < 1e-6


def test_narrow_kink_is_trapped_at_once() -> None:
    """Sec. 2.4.2: for sqrt(g) = 0.75 a kink launched at 0.8 c is 'immediately
    trapped by the lattice discreteness'.  (The source's 'not more than two
    lattice spacings' is not reproduced with the start used here: the kink
    comes to rest about seven sites on; see the spec's notes.)"""
    run = simulate("PM-171", max_time=300.0, coupling=0.75 ** 2, velocity=0.8, atoms=400, position=100.5)
    x = run.series["kink_position"]
    late = x[run.t > 60.0]
    # caught in one well of the Peierls-Nabarro potential: it swings between two neighbouring
    # atoms (the tops of the barrier are at the whole numbers) about the bottom midway between them
    assert np.floor(late.min()) == np.floor(late.max())
    assert abs(late.mean() - np.floor(late.min()) - 0.5) < 0.1
    assert 0.0 < run.scalars["distance_travelled"] < 10.0
    # the wider kink of Fig. 6 is still travelling at that time
    wide = simulate("PM-171", max_time=300.0, coupling=0.95 ** 2, velocity=0.8, atoms=400, position=100.5)
    assert wide.scalars["distance_travelled"] > 40.0


def test_sine_gordon_kink_and_breather_energies_for_strong_springs() -> None:
    """For g much larger than 1 the chain is the sine-Gordon equation with
    corrections of order 1/g: a moving kink has the energy 8 sqrt(g) gamma
    (Eqs. 2.32 and 2.34) and moves at its velocity; a breather has the energy
    16 sqrt(g) sqrt(1 - Omega^2) (Eq. 2.38) and comes back to rest after every
    half period pi / Omega."""
    for g, bound in ((25.0, 1e-3), (100.0, 2.5e-4)):
        run = simulate("PM-171", max_time=20.0, coupling=g, velocity=0.6, atoms=400, position=100.5)
        assert run.series["energy"][0] == pytest.approx(8.0 * math.sqrt(g) / 0.8, rel=bound)
        assert run.scalars["distance_travelled"] == pytest.approx(0.6 * math.sqrt(g) * 20.0, rel=4 * bound)
    omega = 0.8
    for g, bound in ((25.0, 2e-4), (100.0, 5e-5)):
        run = simulate("PM-171", max_time=10 * math.pi / omega, coupling=g, kinks=0, start="breather",
                       breather_frequency=omega, atoms=400, position=200.0)
        energy = run.series["energy"][0]
        assert energy == pytest.approx(analytic.fk_sg_breather_energy(g, omega), rel=bound)
        assert analytic.fk_sg_breather_energy(g, omega) == pytest.approx(16.0 * math.sqrt(g) * 0.6)
        kinetic = run.series["kinetic_energy"]
        at_rest = kinetic[::20]      # multiples of the half period
        moving = kinetic[10::20]     # midway between them
        assert at_rest.max() < 2e-3 * energy and moving.min() > 0.3 * energy
        # largest excursion of Eq. 2.36 at the centre: 4 arctan(sqrt(1 - Omega^2) / Omega)
        # (the run lasts five full periods)
        assert run.events["displacement"][200] == pytest.approx(4.0 * math.atan(0.75), abs=0.02)


def test_kink_coordinate_of_eq_2_46() -> None:
    """The sum of the displacements gives the position of the kink (Eq. 2.46),
    for kinks and antikinks, and the closed chain obeys Eq. 2.15.  The sum is
    exact for a kink centred on an atom or midway between two (by symmetry);
    elsewhere a sum over atoms differs from the integral it stands for by a
    term that falls as exp(-pi^2 sqrt(g)): 4e-7 sites at g = 2."""
    for kinks, position, exact in ((1, 30.0, True), (1, 30.37, False), (-1, 12.5, True), (3, 7.25, False),
                                   (-2, 40.0, True)):
        u, v = sg_kink_chain(90, 2.0, kinks, position, 0.0)
        count = abs(kinks)
        centres = position + np.arange(count) * 90 / count
        assert fk_kink_coordinate(u, kinks) == pytest.approx(float(centres.mean()), abs=1e-9 if exact else 1e-6)
        assert not v.any()
        # the profile continues smoothly across the join of the ring
        beyond = sg_kink_chain(90, 2.0, kinks, position - 1.0, 0.0)[0]   # the same chain seen one site on
        assert beyond[:-1] == pytest.approx(u[1:], abs=1e-9)
        assert beyond[-1] == pytest.approx(u[0] - TWO_PI * kinks, abs=1e-9)  # u_N = u_0 - 2 pi p
