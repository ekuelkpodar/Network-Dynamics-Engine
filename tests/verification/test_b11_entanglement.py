"""PM-435, entanglement percolation.

Checked against A. Acin, J. I. Cirac and M. Lewenstein, 'Entanglement
percolation in quantum networks', arXiv:quant-ph/0612167v1 (Nature
Physics 3 (2007) 256): the bond thresholds of Table I as reached by
classical entanglement percolation on the doubled honeycomb (Eq. 2) and
by the swapping strategy of Fig. 3 (Eq. 3), the finite configurations of
the 1D and 2D sections, and the concurrence decay of Eqs. 9 and 11.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from unde import simulate
from unde.analytic_entanglement import (
    chain_concurrence,
    honeycomb_bond_threshold,
    one_repeater_concurrence,
    singlet_conversion_probability,
    square_diagonal_classical,
    square_diagonal_repeater,
    swapping_window,
    triangular_bond_threshold,
)
from unde.engines.e10_entanglement import honeycomb_bonds, swapped_bonds
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-435")


def _crossing_point(lam: np.ndarray, cross: np.ndarray) -> float:
    """Where the crossing probability falls through one half (linear interpolation)."""
    i = int(np.flatnonzero((cross[:-1] >= 0.5) & (cross[1:] < 0.5))[0])
    return float(lam[i] + (cross[i] - 0.5) / (cross[i] - cross[i + 1]) * (lam[i + 1] - lam[i]))


def _sweep(**params: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    runs = [simulate(MODEL, None, params, seed=s) for s in range(3)]
    return runs[0].t[1:], {k: np.mean([r.series[k][1:] for r in runs], axis=0)
                           for k in runs[0].series}


def test_classical_percolation_fails_at_the_honeycomb_threshold() -> None:
    """Each doubled bond is a singlet with chance 2 (1 - lambda_1^2); the lattice is a
    honeycomb, so crossing stops at 1 - 2 sin(pi/18) = 0.6527, lambda_1 = 0.8208 (Eq. 2)."""
    bonds = honeycomb_bonds(8)
    degree = np.bincount(bonds.ravel(), minlength=64)
    inner = degree.reshape(8, 8)[1:-1, 1:-1]
    assert degree.max() == 3 and np.all(inner == 3)  # every inner node of a honeycomb
    assert math.isclose(honeycomb_bond_threshold(), 0.6527, abs_tol=5e-5)
    lo, _ = swapping_window()
    assert math.isclose(lo, 0.8208, abs_tol=5e-5)
    assert math.isclose(singlet_conversion_probability(lo, copies=2), honeycomb_bond_threshold())
    lam, s = _sweep(min_schmidt=0.81, max_schmidt=0.835, steps=26, trials=40)
    assert abs(_crossing_point(lam, s["crossing (classical)"]) - lo) < 0.003
    # distant nodes are joined only on the supercritical side, and less often than the
    # lattice is crossed (theta^2 in an infinite lattice)
    assert np.all(s["pair joined (classical)"] <= s["crossing (classical)"] + 0.05)
    assert np.all(s["pair joined (classical)"][lam > lo + 0.004] < 0.02)


def test_swapping_gets_across_where_classical_fails() -> None:
    """The swapping strategy leaves a triangular lattice with bonds of chance 2 lambda_2
    (Eq. 3), which crosses up to lambda_1 = 1 - sin(pi/18) = 0.8264; between the two
    thresholds only swapping gets across."""
    tri = swapped_bonds(8)
    nodes = np.unique(tri)
    assert np.all((nodes // 8 + nodes % 8) % 2 == 1)  # only sublattice B is left
    degree = np.bincount(tri.ravel())[nodes]
    assert degree.max() == 6  # a triangular lattice
    hc = np.bincount(honeycomb_bonds(8).ravel(), minlength=64)
    a_nodes = [v for v in range(64) if (v // 8 + v % 8) % 2 == 0]
    assert len(tri) == sum(math.comb(int(hc[v]), 2) for v in a_nodes)  # a pair per two bonds
    _, hi = swapping_window()
    assert math.isclose(singlet_conversion_probability(hi), triangular_bond_threshold())
    assert math.isclose(2 * (1 - math.sqrt(0.5 + math.sin(math.pi / 18))), 0.358, abs_tol=5e-4)
    lam, s = _sweep(min_schmidt=0.815, max_schmidt=0.84, steps=26, trials=40)
    assert abs(_crossing_point(lam, s["crossing (swapping)"]) - hi) < 0.003
    middle = simulate(MODEL, None, {"side": 512, "min_schmidt": 0.8236, "max_schmidt": 0.8236,
                                    "steps": 1, "trials": 30}, seed=9).scalars
    assert middle["crossing_swapping"] > 0.8 and middle["crossing_classical"] < 0.3, middle


def test_the_small_networks_beat_classical_percolation() -> None:
    """One repeater: CEP gives p_ok^2, the optimal measurement p_ok. The 2 x 2 square's
    opposite corners: 1 - (1 - p^2)^2 with CEP (checked by enumerating the 16 bond
    configurations), 1 - (1 - p)^2 with the repeater on each side."""
    for lam in (0.55, 0.7, 0.9):
        p = singlet_conversion_probability(lam)
        assert math.isclose(p, 2 * (1 - lam))
        assert p > p**2
        # the 4-cycle 0-1-3-2-0: corners 0 and 3
        total = 0.0
        for bits in itertools.product((0, 1), repeat=4):
            w = math.prod(p if b else 1 - p for b in bits)
            if (bits[0] and bits[1]) or (bits[2] and bits[3]):
                total += w
        assert math.isclose(total, square_diagonal_classical(p))
        assert square_diagonal_repeater(p) > square_diagonal_classical(p)
    assert singlet_conversion_probability(0.5) == 1.0  # a singlet is already one


def test_chain_concurrence_decays_exponentially() -> None:
    """Eq. 9 for one repeater and Eq. 11 for N: the concurrence falls by sqrt(p_ok (2 -
    p_ok)) < 1 per repeater, unless the links are singlets."""
    lam = 0.8
    p = singlet_conversion_probability(lam)
    first = 2 * math.sqrt(lam * (1 - lam))
    assert math.isclose(chain_concurrence(lam, 1), one_repeater_concurrence(
        math.sqrt(lam * (1 - lam)), p))
    ratio = chain_concurrence(lam, 11) / chain_concurrence(lam, 10)
    assert math.isclose(ratio, math.sqrt(p * (2 - p))) and ratio < 1
    assert chain_concurrence(lam, 50) < first * 1e-3
    assert all(math.isclose(chain_concurrence(0.5, n), 1.0) for n in (1, 10, 100))
