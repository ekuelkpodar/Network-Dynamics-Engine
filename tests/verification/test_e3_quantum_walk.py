"""Verification of PM-148 Continuous-time quantum walk (linear rule of engine
E3 with ``coherent``).

Source: Mülken, Blumen, 'Continuous-time quantum walks: Models for coherent
transport on complex networks', Phys. Rep. 502, 37 (2011), read as
arXiv:1101.2572v1.  The Hamiltonian is H = gamma A with A the connectivity
matrix (number of bonds on the diagonal, -1 for every bond); the amplitudes are
alpha_kj(t) = <k| exp(-iHt) |j> and the probabilities pi_kj(t) = |alpha_kj(t)|^2
(Sec. 2.3).  The classical counterpart is p_kj(t) = <k| exp(-gamma A t) |j>
(Sec. 2.2).
"""

from __future__ import annotations

from math import cos, exp, pi

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.linalg import expm

from unde import analytic, simulate
from unde.substrates import barabasi_albert, complete, ring, star
from unde.substrates.static import StaticGraph


def _connectivity(g: StaticGraph) -> NDArray[np.float64]:
    adj = g.to_scipy().toarray()
    return np.asarray(np.diag(adj.sum(axis=1)) - adj, np.float64)


def _final(g: StaticGraph, start: int, t: float, **kw: object) -> NDArray[np.float64]:
    return np.asarray(simulate("PM-148", g, initial=[start], max_time=t, n_grid=2, **kw).node["final_value"])


def test_engine_matches_exact_eigendecomposition() -> None:
    """The engine advances the amplitudes with the action of the matrix
    exponential on a sparse matrix; here against the dense matrix exponential
    and against the eigenvalue form of pi_kj(t)."""
    g = barabasi_albert(40, 2, seed=4)
    a = _connectivity(g)
    for gamma, t in ((1.0, 2.5), (0.3, 11.0)):
        exact = np.abs(expm(-1j * gamma * t * a)) ** 2
        assert np.allclose(exact.sum(axis=0), 1.0)
        assert np.allclose(analytic.ctqw_transition_probabilities(g, t, gamma), exact, rtol=0, atol=1e-11)
        for start in (0, 7, 39):
            run = simulate("PM-148", g, initial=[start], max_time=t, gamma=gamma, n_grid=6)
            assert run.stop_reason == "time-limit"
            assert np.allclose(run.node["final_value"], exact[:, start], rtol=0, atol=1e-10)
            assert np.allclose(run.series["sum"], 1.0, rtol=0, atol=1e-10)   # unitary evolution
            for row, time in zip(run.series["x"], run.t, strict=True):
                assert np.allclose(row, np.abs(expm(-1j * gamma * time * a))[:, start] ** 2, rtol=0, atol=1e-10)
    # time and coupling enter only as their product
    assert np.allclose(_final(g, 3, 4.0, gamma=0.5), _final(g, 3, 2.0), rtol=0, atol=1e-10)


@pytest.mark.parametrize("n", [3, 6, 13])
def test_star_return_probabilities_of_the_source(n: int) -> None:
    """Sec. 4.1.2: pi_11(t) = (N^2 - 2N + 2)/N^2 + 2(N-1)/N^2 cos(Nt) from the
    core, and the four-term expression for pi_22(t) from a leaf."""
    g = star(n)
    core = int(np.argmax(g.out_degree))
    leaf = (core + 1) % n
    for t in (0.2, 1.0, 2 * pi / n, pi / n, 7.7):
        from_core = _final(g, core, t)
        printed = (n * n - 2 * n + 2) / n ** 2 + 2 * (n - 1) / n ** 2 * cos(n * t)
        assert from_core[core] == pytest.approx(printed, abs=1e-10)
        assert analytic.ctqw_star_return_probability(n, t) == pytest.approx(printed, abs=1e-12)
        from_leaf = _final(g, leaf, t)
        expected = ((n ** 4 - 4 * n ** 3 + 5 * n ** 2 - 2 * n + 2) + (2 * n ** 3 - 6 * n ** 2 + 4 * n) * cos(t)
                    + (2 * n ** 2 - 4 * n) * cos((n - 1) * t) + (2 * n - 2) * cos(n * t)) / (n ** 2 * (n - 1) ** 2)
        assert from_leaf[leaf] == pytest.approx(expected, abs=1e-10)
        assert analytic.ctqw_star_return_probability(n, t, core=False) == pytest.approx(expected, abs=1e-12)
    # 'for t = 2 pi r / N ... there is a perfect revival'.  The source adds that at
    # t = (2r+1) pi / N all the probability is off the core node; its own formula gives
    # (N-2)^2 / N^2 on the core at that time, which is what the walk does (REGISTRY_ISSUES 14.A.1)
    assert _final(g, core, 2 * pi / n)[core] == pytest.approx(1.0, abs=1e-10)
    assert _final(g, core, pi / n)[core] == pytest.approx((n - 2) ** 2 / n ** 2, abs=1e-10)


@pytest.mark.parametrize("n", [2, 5, 9])
def test_complete_graph_probabilities_of_the_source(n: int) -> None:
    """Sec. 4.1.3: pi_kj(t) = (N^2 - 2N + 2)/N^2 + 2(N-1)/N^2 cos(Nt) for k = j
    and 2/N^2 - 2/N^2 cos(Nt) for k != j."""
    g = complete(n)
    for t in (0.3, 1.1, 5.0):
        got = _final(g, 1, t)
        same = (n * n - 2 * n + 2) / n ** 2 + 2 * (n - 1) / n ** 2 * cos(n * t)
        other = 2 / n ** 2 - 2 / n ** 2 * cos(n * t)
        assert got[1] == pytest.approx(same, abs=1e-10)
        assert np.allclose(np.delete(got, 1), other, rtol=0, atol=1e-10)
        assert analytic.ctqw_complete_graph_probability(n, t) == pytest.approx(same)
        assert analytic.ctqw_complete_graph_probability(n, t, same=False) == pytest.approx(other)
    if n == 2:  # the dimer: cos^2 t and sin^2 t
        assert _final(g, 0, 0.9) == pytest.approx([cos(0.9) ** 2, 1 - cos(0.9) ** 2], abs=1e-10)


@pytest.mark.parametrize("n", [5, 8, 21])
def test_ring_amplitudes_of_the_source(n: int) -> None:
    """Sec. 2.4: alpha_jk(t) = exp(-2it)/N sum_n exp(2it cos(2 pi n / N)) exp(-2 pi i n (k-j)/N),
    with the energies E = 2 - 2 cos(theta)."""
    g = ring(n)
    for t in (0.4, 3.0, 12.5):
        got = _final(g, 2, t)
        for k in range(n):
            m = np.arange(1, n + 1)
            amplitude = np.exp(-2j * t) / n * np.sum(np.exp(2j * t * np.cos(2 * pi * m / n))
                                                     * np.exp(-2j * pi * m * (k - 2) / n))
            assert got[k] == pytest.approx(abs(amplitude) ** 2, abs=1e-10)
            assert abs(analytic.ctqw_ring_amplitude(n, k - 2, t) - amplitude) < 1e-12
    assert np.allclose(np.sort(np.linalg.eigvalsh(_connectivity(g))),
                       np.sort(2 - 2 * np.cos(2 * pi * np.arange(n) / n)), rtol=0, atol=1e-12)


def _time_average(g: StaticGraph, start: int, period: float, points: int) -> NDArray[np.float64]:
    run = simulate("PM-148", g, initial=[start], max_time=period, n_grid=points + 1)
    return np.asarray(run.series["x"][:-1].mean(axis=0))


def test_long_time_averages_of_the_star_and_the_ring() -> None:
    """Sec. 2.3: chi_kj, the long-time average of pi_kj(t).  Sec. 4.1.2 gives it
    for the star.  Where all energies are whole numbers the probabilities have
    period 2 pi and the average over one period is the long-time average."""
    n = 7
    g = star(n)
    core = int(np.argmax(g.out_degree))
    leaves = [u for u in range(n) if u != core]
    chi = analytic.ctqw_long_time_average(g)
    assert np.allclose(chi.sum(axis=0), 1.0)
    printed = {"11": (n * n - 2 * n + 2) / n ** 2, "21": 2 / n ** 2,
               "22": (n ** 4 - 4 * n ** 3 + 5 * n ** 2 - 2 * n + 2) / (n ** 2 * (n - 1) ** 2),
               "32": 2 * (n * n - n + 1) / (n ** 2 * (n - 1) ** 2)}
    from_core = _time_average(g, core, 2 * pi, 400)
    from_leaf = _time_average(g, leaves[0], 2 * pi, 400)
    assert from_core[core] == pytest.approx(printed["11"], abs=1e-9) == pytest.approx(chi[core, core])
    assert from_core[leaves[2]] == pytest.approx(printed["21"], abs=1e-9) == pytest.approx(chi[leaves[2], core])
    assert from_leaf[leaves[0]] == pytest.approx(printed["22"], abs=1e-9) == pytest.approx(chi[leaves[0], leaves[0]])
    assert from_leaf[leaves[3]] == pytest.approx(printed["32"], abs=1e-9) == pytest.approx(chi[leaves[3], leaves[0]])
    # ring with whole-number energies (N = 3, 4, 6).  The values printed in the source
    # (1/N^2 off the start node, 1/N or 1/2N on it) do not sum to 1 and are not asserted;
    # see REGISTRY_ISSUES 14.A.1.  The exact averages are checked instead.
    for size in (3, 4, 6):
        r = ring(size)
        average = _time_average(r, 0, 2 * pi, 400)
        assert average.sum() == pytest.approx(1.0, abs=1e-9)
        assert np.allclose(average, analytic.ctqw_long_time_average(r)[:, 0], rtol=0, atol=1e-9)
        if size % 2:
            expected = np.full(size, (size - 1) / size ** 2)
            expected[0] = (2 * size - 1) / size ** 2
        else:
            expected = np.full(size, (size - 2) / size ** 2)
            expected[[0, size // 2]] = (2 * size - 2) / size ** 2
        assert np.allclose(average, expected, rtol=0, atol=1e-9)
    # an odd ring whose energies are not commensurate: a long average instead of a period
    r = ring(5)
    long_run = simulate("PM-148", r, initial=[0], max_time=3000.0, n_grid=6001).series["x"].mean(axis=0)
    assert np.allclose(long_run, analytic.ctqw_long_time_average(r)[:, 0], rtol=0, atol=2e-3)
    assert np.allclose(analytic.ctqw_long_time_average(r)[:, 0], [9 / 25, 4 / 25, 4 / 25, 4 / 25, 4 / 25])


def test_average_return_probability_and_its_lower_bound() -> None:
    """Sec. 3: pi-bar(t) = (1/N) sum_j pi_jj(t) >= |alpha-bar(t)|^2 =
    |(1/N) sum_n exp(-i E_n t)|^2; on the ring the bound is exact; for the star
    it is |1 + (N-2) exp(-it) + exp(-iNt)|^2 / N^2."""
    for g, kind in ((ring(9), "ring"), (star(8), "star"), (barabasi_albert(25, 2, seed=2), "other")):
        n = g.n_nodes
        energies = np.linalg.eigvalsh(_connectivity(g))
        for t in (0.6, 2.9, 9.0):
            returned = np.mean([_final(g, j, t)[j] for j in range(n)])
            bound = abs(np.mean(np.exp(-1j * energies * t))) ** 2
            quantum, lower, classical = analytic.ctqw_average_return(g, t)
            assert returned == pytest.approx(quantum, abs=1e-10)
            assert lower == pytest.approx(bound, abs=1e-12)
            assert classical == pytest.approx(np.mean(np.exp(-energies * t)), abs=1e-12)
            assert returned >= bound - 1e-12
            if kind == "ring":
                closed = abs(np.mean(np.exp(-2j * t * (1 - np.cos(2 * pi * np.arange(1, n + 1) / n))))) ** 2
                assert returned == pytest.approx(closed, abs=1e-10) == pytest.approx(bound, abs=1e-10)
            if kind == "star":
                # with the star's eigenvalues 0, 1 (N-2 times) and N; the source prints the
                # last exponent as (N-2)t, a misprint (REGISTRY_ISSUES 14.A.1)
                assert bound == pytest.approx(abs(1 + (n - 2) * np.exp(-1j * t) + np.exp(-1j * n * t)) ** 2 / n ** 2)
                assert classical == pytest.approx((1 + (n - 2) * exp(-t) + exp(-n * t)) / n)
        average, lowest = analytic.ctqw_long_time_return(g)
        assert average >= lowest - 1e-12
        if kind == "star":
            # one level of multiplicity N-2: the bound is ((N-2)^2 + 2) / N^2, close to 1 - 4/N
            assert lowest == pytest.approx(((n - 2) ** 2 + 2) / n ** 2)


def test_classical_variant_reaches_equipartition_and_the_quantum_walk_does_not() -> None:
    """Sec. 2.2: 'the long-time limit of all transition probabilities is 1/N';
    Sec. 2.3: for the quantum walk 'there is no unique long-time limit'.  For
    the star (Sec. 3.1) the quantum walk stays near its start node while the
    classical one spreads."""
    n = 12
    g = star(n)
    core = int(np.argmax(g.out_degree))
    leaf = (core + 1) % n
    a = _connectivity(g)
    for t in (0.5, 3.0):
        run = simulate("PM-148", g, variant="classical", initial=[leaf], max_time=t)
        assert np.allclose(run.node["final_value"], expm(-t * a)[:, leaf], rtol=0, atol=1e-10)
        assert np.allclose(run.node["final_value"], analytic.ctrw_transition_probabilities(g, t)[:, leaf],
                           rtol=0, atol=1e-10)
    late = simulate("PM-148", g, variant="classical", initial=[leaf], max_time=60.0)
    assert np.allclose(late.node["final_value"], 1.0 / n, rtol=0, atol=1e-9)
    quantum = simulate("PM-148", g, initial=[leaf], max_time=60.0, n_grid=1201)
    back = quantum.series["x"][:, leaf]
    # the smallest value of pi_22(t) is where all three cosines are -1 at once, at most
    low = ((n ** 4 - 4 * n ** 3 + 5 * n ** 2 - 2 * n + 2) - (2 * n ** 3 - 6 * n ** 2 + 4 * n)
           - (2 * n ** 2 - 4 * n) - (2 * n - 2)) / (n ** 2 * (n - 1) ** 2)
    assert back.min() >= low - 1e-9 > 0.4
    assert back.max() - back.min() > 0.2      # it keeps oscillating
    assert back.mean() == pytest.approx(analytic.ctqw_long_time_average(g)[leaf, leaf], abs=0.01)
    with pytest.raises(ValueError, match="exactly one node"):
        simulate("PM-148", g, initial=[0, 1], max_time=1.0)
