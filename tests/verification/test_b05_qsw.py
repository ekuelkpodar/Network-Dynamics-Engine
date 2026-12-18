"""Verification of PM-436, the quantum stochastic walk (Phys. Rev. A, 2010;
arXiv 0905.2942)."""

from __future__ import annotations

import numpy as np
import pytest

from unde import simulate
from unde.analytic_qsw import qsw_line_classical, qsw_line_quantum
from unde.models.catalogue import SPECS
from unde.run.config import InitSpec
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-436")
N = 81
MID = 40
LINE = StaticGraph.from_edges(N, np.arange(N - 1), np.arange(1, N))
J = np.arange(N) - MID


def _walk(omega: float, variant: str | None = None, t: float = 5.0) -> np.ndarray:
    r = simulate(M, LINE, {"omega": omega, "dt": 0.5}, seed=0, variant=variant, max_steps=int(t / 0.5),
                 initial=InitSpec(mode="nodes", nodes=[MID]))
    return np.asarray(r.node["population"])


def test_omega_zero_is_the_quantum_walk() -> None:
    """omega = 0 is the quantum walk of Eq. (2): on the line from vertex 0,
    p_j(t) = J_j(2 gamma t)^2 (Fig. 2, heavy line, t = 5); it spreads
    ballistically, with variance 2 gamma^2 t^2."""
    p = _walk(0.0)
    assert p == pytest.approx(qsw_line_quantum(J, 1.0, 5.0), abs=1e-6)
    assert p @ J**2 == pytest.approx(2 * 25.0, rel=1e-4)


def test_omega_one_is_the_classical_walk() -> None:
    """omega = 1 with L_(k, k') = M_kk' |k><k'| is the classical random walk
    of Eq. (1): p_j(t) = e^(-2t) I_j(2t) at gamma = 1 (Fig. 2, thin line);
    variance 2 t, diffusive."""
    p = _walk(1.0)
    assert p == pytest.approx(qsw_line_classical(J, 1.0, 5.0), abs=1e-6)
    assert p @ J**2 == pytest.approx(10.0, rel=1e-4)


def test_single_operator_gives_a_new_distribution() -> None:
    """Fig. 2 (dotted line): the single operator L = sum M_kk' |k><k'| gives a
    distribution that is neither the quantum nor the classical walk's."""
    q, c = qsw_line_quantum(J, 1.0, 5.0), qsw_line_classical(J, 1.0, 5.0)
    p = _walk(1.0, "single")
    assert p.sum() == pytest.approx(1.0)
    assert np.abs(p - q).sum() > 0.2 and np.abs(p - c).sum() > 0.2
    assert p == pytest.approx(p[::-1], abs=1e-9)  # symmetric about the start


def test_density_matrix_stays_valid() -> None:
    """The Kossakowski-Lindblad equation keeps rho a density matrix: trace 1,
    Hermitian, no negative eigenvalue; purity falls once jumps act."""
    g = StaticGraph.from_edges(12, np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 3]),
                               np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 6, 9]))
    for variant in (None, "single"):
        for omega in (0.0, 0.3, 1.0):
            r = simulate(M, g, {"omega": omega}, seed=0, variant=variant, max_steps=30)
            s = r.scalars
            assert s["trace"] == pytest.approx(1.0, abs=1e-9)
            assert s["smallest_eigenvalue"] > -1e-7
            if omega == 0.0:
                assert s["purity"] == pytest.approx(1.0, abs=1e-8)
            else:
                assert s["purity"] < 0.99
