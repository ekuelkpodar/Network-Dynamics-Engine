"""Verification of the burglary model of repeat victimization (PM-261) against
Short, D'Orsogna, Pasour, Tita, Brantingham, Bertozzi, Chayes, 'A statistical
model of criminal behavior', Math. Models Methods Appl. Sci. 18, Suppl.,
1249-1267 (2008).  Equation and figure numbers are that paper's."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from unde import analytic, simulate
from unde.engines.e12_flock import burglary_steps, spread_and_decay
from unde.engines.rng import seed_state
from unde.substrates import generators

Arr = NDArray[np.float64]

#: Sec. 2.2: the values common to the four runs of Fig. 3, and those of each panel (eta, theta, Gamma)
OMEGA, A0, DT = 1.0 / 15.0, 1.0 / 30.0, 0.01
FIG3 = {"a": (0.2, 0.56, 0.019), "b": (0.2, 5.6, 0.002), "c": (0.03, 0.56, 0.019),
        "d": (0.03, 5.6, 0.002)}


def _csr(graph: object) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    return graph.indptr.astype(np.int64), graph.indices.astype(np.int64)  # type: ignore[attr-defined]


def _kernel(indptr: NDArray[np.int64], indices: NDArray[np.int64], b: Arr, n: NDArray[np.int64],
            a0: float, eta: float, omega: float, theta: float, rate: float, dt: float, steps: int,
            seed: int) -> tuple[int, NDArray[np.int64]]:
    """Run the engine's kernel on given arrays; returns the burglaries and where they happened."""
    sites = b.size
    totals = np.zeros(sites, np.int64)
    count = burglary_steps(indptr, indices, b, np.empty(sites), n, np.zeros(sites, np.int64),
                           np.zeros(sites, np.int64), totals, a0, eta, omega, theta, rate, dt, steps,
                           seed_state(np.uint64(seed)))
    return int(count), totals


def test_house_update_is_eq_2_5() -> None:
    """B(t+dt) = [(1 - eta) B + (eta / z) (sum over neighbours)] (1 - omega dt) + theta E,
    with the sum written as a matrix product."""
    g = generators.lattice((5, 6), periodic=True)
    indptr, indices = _csr(g)
    adjacency = np.zeros((30, 30))
    for s in range(30):
        adjacency[s, indices[indptr[s]:indptr[s + 1]]] = 1.0
    assert np.all(adjacency.sum(axis=1) == 4)
    rng = np.random.default_rng(1)
    b, events = rng.random(30) * 3, rng.integers(0, 4, 30)
    out = np.empty(30)
    spread_and_decay(b, events, indptr, indices, 0.3, 1 - 0.2 * 0.5, 0.7, out)
    want = ((1 - 0.3) * b + 0.3 / 4 * adjacency @ b) * (1 - 0.2 * 0.5) + 0.7 * events
    assert out == pytest.approx(want, abs=1e-14)
    # the same thing in the form of Eqs. 2.6-2.7, with the discrete Laplacian
    laplacian = adjacency @ b - 4 * b
    assert out == pytest.approx((b + 0.3 / 4 * laplacian) * (1 - 0.2 * 0.5) + 0.7 * events, abs=1e-14)


def test_attractiveness_budget_is_exact() -> None:
    """Summed over the houses, Eq. 2.5 gives
    sum B(t+dt) = (1 - omega dt) sum B(t) + theta (burglaries in the step)."""
    g = generators.lattice((20, 20), periodic=True)
    eta, theta, rate = FIG3["c"]
    run = simulate("PM-261", g, seed=3, steps_per_record=1, max_steps=3000)
    total = run.series["mean dynamic attractiveness"] * 400
    events = run.series["burglaries"]
    assert events.sum() > 100 and events.sum() == run.scalars["burglaries"]
    assert total[1:] == pytest.approx((1 - OMEGA * DT) * total[:-1] + theta * events[1:], abs=1e-10)
    assert total[0] == pytest.approx(400 * theta * rate / OMEGA)
    assert eta == 0.03


def test_burglar_burgles_or_moves_with_the_probabilities_of_eqs_2_2_and_2_3() -> None:
    """Many burglars at one house of a ring of four, one time step: the number
    that burgle is binomial with p = 1 - exp(-A dt) and the others go to the two
    neighbours in the ratio of the neighbours' attractiveness."""
    g = generators.ring(4)
    indptr, indices = _csr(g)
    assert sorted(indices[indptr[0]:indptr[1]].tolist()) == [1, 3]
    a0, dt, crowd = 0.3, 0.4, 400_000
    b = np.array([0.5, 2.0, 0.1, 0.7])
    n = np.array([crowd, 0, 0, 0], np.int64)
    count, where = _kernel(indptr, indices, b.copy(), n, a0, 0.0, 0.1, 0.0, 0.0, dt, 1, seed=5)
    p = 1 - math.exp(-(a0 + 0.5) * dt)
    assert where.tolist() == [count, 0, 0, 0]
    assert abs(count - crowd * p) < 4 * math.sqrt(crowd * p * (1 - p))
    movers = crowd - count
    assert n.tolist()[0] == 0 and n[2] == 0 and n[1] + n[3] == movers
    q = (a0 + 2.0) / (a0 + 2.0 + a0 + 0.7)
    assert abs(n[1] - movers * q) < 4 * math.sqrt(movers * q * (1 - q))


def test_new_burglars_arrive_at_rate_gamma() -> None:
    """With houses nobody burgles, the burglars on the grid after one step are
    the arrivals of that step: Poisson with mean Gamma dt per house."""
    g = generators.lattice((100, 100), periodic=True)
    indptr, indices = _csr(g)
    rate, dt, sites = 0.5, 0.1, 10_000
    totals, empty = [], []
    for seed in range(200):
        n = np.zeros(sites, np.int64)
        count, _ = _kernel(indptr, indices, np.zeros(sites), n, 1e-300, 0.0, 0.1, 0.0, rate, dt, 1, seed)
        assert count == 0
        totals.append(int(n.sum()))
        empty.append(int(np.count_nonzero(n == 0)))
    mean = rate * dt * sites
    assert abs(np.mean(totals) - mean) < 4 * math.sqrt(mean / 200)
    assert 0.75 * mean < np.var(totals) < 1.3 * mean  # 200 samples: the variance estimate is good to 10%
    p0 = math.exp(-rate * dt)
    assert abs(np.mean(empty) - sites * p0) < 4 * math.sqrt(sites * p0 * (1 - p0) / 200)


def test_homogeneous_equilibrium_of_eq_2_10() -> None:
    """Parameters of Fig. 3(a), where the homogeneous state is stable.  In a
    steady state the burglaries per step equal the arrivals, so by the budget of
    Eq. 2.5 the mean of B is theta Gamma / omega exactly in expectation.  The
    number of burglars Gamma dt / (1 - exp(-A dt)) per house assumes every
    burglar faces the mean attractiveness; burglars drift towards more
    attractive houses, so slightly fewer are needed (measured: about 2% fewer),
    hence the one-sided 5% band."""
    g = generators.lattice((64, 64), periodic=True)
    eta, theta, rate = FIG3["a"]
    b_eq = analytic.burglary_equilibrium_attractiveness(theta, rate, OMEGA)
    n_eq = analytic.burglary_equilibrium_burglars(theta, rate, OMEGA, A0, DT) * 4096
    assert b_eq == pytest.approx(0.1596) and n_eq == pytest.approx(403.76, abs=0.01)
    means_b, means_n = [], []
    for seed in range(6):
        run = simulate("PM-261", g, seed=seed, eta=eta, theta=theta, Gamma=rate, max_steps=500)
        assert run.scalars["equilibrium_dynamic_attractiveness"] == pytest.approx(b_eq)
        assert run.scalars["equilibrium_burglars"] == pytest.approx(n_eq)
        means_b.append(run.series["mean dynamic attractiveness"][100:].mean())
        means_n.append(run.series["burglars"][100:].mean())
        assert run.series["hotspot share"].max() < 0.02
    error = np.std(means_b, ddof=1) / math.sqrt(6)
    assert abs(np.mean(means_b) - b_eq) < 4 * error and error < 0.01 * b_eq
    assert 0.95 * n_eq < np.mean(means_n) < n_eq


@pytest.mark.parametrize("panel", ["a", "b"])
def test_burglar_numbers_of_fig_3a_and_3b(panel: str) -> None:
    """Fig. 3 prints the number of burglars on its 128 x 128 grid at three
    times: (a) 1619, 1603, 1575 and (b) 175, 165, 156 after 10, 365 and 730 days.
    Each is one value of one run; it is compared with the mean and the spread
    over time of one run here."""
    published = {"a": (1619, 1603, 1575), "b": (175, 165, 156)}[panel]
    eta, theta, rate = FIG3[panel]
    g = generators.lattice((128, 128), periodic=True)
    run = simulate("PM-261", g, seed=1, eta=eta, theta=theta, Gamma=rate, max_steps=730)
    burglars = run.series["burglars"][10:]
    mean, spread = burglars.mean(), burglars.std()
    for value in published:
        assert abs(value - mean) < 3.5 * spread
    assert spread < 0.12 * mean
    assert run.scalars["time"] == pytest.approx(730.0)


@pytest.mark.parametrize(("eta", "grows"), [(0.2, False), (0.03, True)])
def test_hotspots_appear_where_eq_3_19_says(eta: float, grows: bool) -> None:
    """Fig. 3(a) against 3(c): the same theta and Gamma, and eta on either side
    of the limit of Eq. 3.21.  Hotspots are counted as in the colour scale of
    Fig. 3: houses with B at least twice the equilibrium value."""
    _, theta, rate = FIG3["c"]
    limit = analytic.burglary_hotspot_eta_limit(theta, rate, OMEGA, A0)
    assert limit == pytest.approx(0.1144, abs=1e-4)
    assert analytic.burglary_hotspots_grow(eta, theta, rate, OMEGA, A0) is grows
    assert (eta < limit) is grows
    # Eq. 3.21 is Eq. 3.19 solved for eta
    assert analytic.burglary_hotspots_grow(limit * 0.999, theta, rate, OMEGA, A0)
    assert not analytic.burglary_hotspots_grow(limit * 1.001, theta, rate, OMEGA, A0)
    g = generators.lattice((64, 64), periodic=True)
    for seed in range(3):
        run = simulate("PM-261", g, seed=seed, eta=eta, theta=theta, Gamma=rate, max_steps=150)
        share = run.series["hotspot share"][100:].mean()
        if grows:
            assert share > 0.08 and run.scalars["attractiveness_variation"] > 1.0
            assert run.scalars["burglars"] < 0.7 * run.scalars["equilibrium_burglars"]
        else:
            assert share < 0.01 and run.scalars["attractiveness_variation"] < 0.5


def test_no_instability_without_enough_burglaries() -> None:
    """Eq. 3.20: no eta gives hotspots unless B > A0 / 2."""
    assert analytic.burglary_hotspot_eta_limit(0.56, 0.0019, OMEGA, A0) == 0.0
    assert analytic.burglary_hotspot_eta_limit(0.56, 0.019, OMEGA, A0) > 0.0
    assert not analytic.burglary_hotspots_grow(1e-6, 0.56, 0.0019, OMEGA, A0)
    assert math.isinf(analytic.burglary_hotspot_spacing(0.2, 0.56, 0.019, OMEGA, A0, DT))


def _growth_rate(k2: float, eta: float, a: float, rho: float) -> float:
    """Largest real part of the eigenvalues of the matrix of Eq. 3.17."""
    matrix = np.array([[-eta * k2 - 1 + rho, a], [2 * rho / a * k2 - rho, -k2 - a]])
    return float(np.linalg.eigvals(matrix).real.max())


def test_eq_3_23_is_the_peak_of_the_growth_rate() -> None:
    _, theta, rate = FIG3["c"]
    b = theta * rate / OMEGA ** 2
    a = A0 / OMEGA + b
    rho = b / a  # Eq. 3.14 in the units of Eq. 3.8
    for eta in (0.01, 0.03, 0.06, 0.1):
        best = minimize_scalar(lambda k2, e=eta: -_growth_rate(k2, e, a, rho), bounds=(1e-3, 200.0),
                               method="bounded", options={"xatol": 1e-9})
        assert -best.fun > 0
        assert analytic.burglary_fastest_wavenumber_squared(eta, theta, rate, OMEGA, A0) == \
            pytest.approx(best.x, rel=1e-5)
    assert analytic.burglary_fastest_wavenumber_squared(0.2, theta, rate, OMEGA, A0) == 0.0


def test_hotspot_spacing_of_fig_6() -> None:
    """The black line of Fig. 6 (lambda* = 2 pi / |k*| against eta, parameters of
    Fig. 4(b), which are those of Fig. 3(c)), read off the graph to about one
    unit: 29.5 at eta = 0.02, 37 at 0.04, 43 at 0.06.  The values come out in
    lattice spacings."""
    _, theta, rate = FIG3["c"]
    for eta, read in ((0.02, 29.5), (0.04, 37.0), (0.06, 43.0)):
        assert analytic.burglary_hotspot_spacing(eta, theta, rate, OMEGA, A0, DT) == \
            pytest.approx(read, abs=1.0)


def test_hotspot_spacing_in_the_simulation() -> None:
    """The discrete model on the 128 x 128 grid against the prediction of
    Eq. 3.23, which the source derives for the continuum limit and compares with
    its continuum simulations only.  The power spectrum of B, averaged over
    directions and over eight runs, peaks at a wavelength 128 / m with a whole
    m.  That m lies within one of 128 / lambda* and falls as eta grows.
    Measured: m = 6, 4, 3 for eta = 0.01, 0.03, 0.06, where 128 / lambda* is
    5.33, 3.79, 3.00 (single runs scatter by one)."""
    _, theta, rate = FIG3["c"]
    side = 128
    g = generators.lattice((side, side), periodic=True)
    freq = np.fft.fftfreq(side) * side
    shell = np.rint(np.hypot(freq[:, None], freq[None, :])).astype(int).ravel()
    peaks = []
    for eta in (0.01, 0.03, 0.06):
        predicted = analytic.burglary_hotspot_spacing(eta, theta, rate, OMEGA, A0, DT)
        spectrum = np.zeros(int(shell.max()) + 1)
        for seed in range(8):
            run = simulate("PM-261", g, seed=seed, eta=eta, theta=theta, Gamma=rate, max_steps=50)
            # a lattice of the generator is numbered row by row, so this is the grid
            field = (run.node["attractiveness"] - A0).reshape(side, side)
            power = np.abs(np.fft.fft2(field - field.mean())) ** 2
            spectrum += np.bincount(shell, power.ravel()) / np.bincount(shell)
        peaks.append(int(spectrum[1:side // 2].argmax()) + 1)
        assert abs(peaks[-1] - side / predicted) < 1.0
    assert peaks[0] > peaks[1] > peaks[2]
