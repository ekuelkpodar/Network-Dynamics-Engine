"""Verification of PM-254 Allen-Gale interbank contagion (engine E11).

Source: F. Allen and D. Gale, "Financial Contagion", working paper revised
October 1998 (the preprint of J. Political Economy 108, 2000).

Network convention of the engine: an arrow u -> v of weight w means that bank
v holds w of deposits in bank u.  Regions A, B, C, D are nodes 0, 1, 2, 3; the
shock hits A.  The run is deterministic once the start node is given, so all
comparisons are exact up to rounding.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from unde import analytic, simulate
from unde.substrates import complete
from unde.substrates.static import StaticGraph

R, r, GAMMA, Y, Z, EPS = 1.5, 0.25, 0.5, 0.5, 0.25, 0.1
X = 1.0 - Y
C1, C2 = Y / GAMMA, R * X / (1.0 - GAMMA)
SOLVENT, INSOLVENT, BANKRUPT = 0, 1, 2


def _buffer(omega: float, scrap: float = r) -> float:
    """b(omega) of the source's Sec. 5.3."""
    return scrap * (X - (1.0 - omega) * C1 / R)


def _directed(edges: list[tuple[int, int]], n: int, weights: list[float] | None = None) -> StaticGraph:
    src, dst = (np.asarray(c) for c in zip(*edges, strict=True))
    w = None if weights is None else np.asarray(weights, float)
    return StaticGraph.from_edges(n, src, dst, w, directed=True)


def _ring() -> StaticGraph:
    """The source's Fig. 2: A holds deposits in B, B in C, C in D, D in A.
    In the engine's convention the arrows run from the bank that owes."""
    return _directed([(1, 0), (2, 1), (3, 2), (0, 3)], 4)


def _pairs() -> StaticGraph:
    """The source's Fig. 3: A and B hold deposits in each other, C and D likewise."""
    return StaticGraph.from_edges(4, np.array([0, 2]), np.array([1, 3]))


def test_defaults_are_the_constants_used_here() -> None:
    from unde import models

    spec = models.get("PM-254")
    got = {p.name: p.default for p in spec.params}
    assert got == {"long_return": R, "scrap_value": r, "early_fraction": GAMMA, "short_asset": Y,
                   "shock": EPS, "deposit": Z}
    assert analytic.deposit_run_contract(GAMMA, Y, R) == (C1, C2)
    assert R / r > C2 / C1  # the source's condition (6)


def test_ring_of_four_all_bankrupt_at_y_plus_rx() -> None:
    """Proposition 2: under conditions (9) and (11) every region goes bankrupt
    on the ring, and (Step 3 of the proof) every deposit is then worth y + r x.
    The run reaches D, then C, then B (Sec. 5.3)."""
    q_bar = (Y + r * X + Z * C1) / (1.0 + Z)                 # Eq. (10)
    assert EPS * C1 > _buffer(GAMMA + EPS)                    # condition (9)
    assert Z * (C1 - q_bar) > _buffer(GAMMA)                  # condition (11)
    res = simulate("PM-254", _ring(), initial=[0])
    assert res.stop_reason == "absorbed"
    assert np.array_equal(res.node["final_state"], [BANKRUPT] * 4)
    assert np.allclose(res.node["deposit_value"], Y + r * X, rtol=1e-12)
    assert np.array_equal(res.node["bankruptcy_round"], [1.0, 4.0, 3.0, 2.0])
    assert res.scalars["n_bankrupt"] == 4 and res.scalars["contagion"] == 1.0
    assert res.scalars["long_asset_liquidated"] == pytest.approx(4 * X)
    # after round 1 only A is bankrupt and its deposits are worth the bound of Eq. (10)
    assert res.series["lowest deposit value"][1] == pytest.approx(q_bar, rel=1e-12)
    assert res.series["bankrupt"][1] == 1.0


def test_complete_network_contains_the_run() -> None:
    """Sec. 6: with deposits of z/2 in each of the other three regions and the
    same parameters only A goes bankrupt; its deposits are worth Eq. (12) and
    each other bank loses (z/2)(c1 - q), within its buffer (condition 13)."""
    q = (Y + r * X + 3 * (Z / 2) * C1) / (1.0 + 3 * Z / 2)   # Eq. (12)
    loss = (Z / 2) * (C1 - q)
    assert loss <= _buffer(GAMMA)                             # condition (13)
    res = simulate("PM-254", complete(4), initial=[0], deposit=Z / 2)
    assert np.array_equal(res.node["final_state"], [BANKRUPT, INSOLVENT, INSOLVENT, INSOLVENT])
    assert res.node["deposit_value"] == pytest.approx([q, C1, C1, C1], rel=1e-12)
    assert res.node["need"][1:] == pytest.approx([loss] * 3, rel=1e-12)
    assert q == pytest.approx(analytic.deposit_run_liquidation_value(3 * Z / 2, GAMMA, Y, r, R))
    assert res.scalars["n_rounds"] == 1 and res.scalars["contagion"] == 0.0
    # an insolvent bank sells loss / r of the long asset; its late consumers get less than c2
    assert res.node["long_asset_liquidated"][1] == pytest.approx(loss / r)
    late = R * (X - loss / r) / (1.0 - GAMMA)
    assert res.node["late_consumption"][1] == pytest.approx(late) and C1 <= late < C2
    assert res.node["late_consumption"][0] == 0.0


def test_disconnected_pairs_contain_the_run() -> None:
    """Sec. 7: with the structure of Fig. 3 the crisis is restricted to regions
    A and B; C and D are not connected to them and stay solvent."""
    res = simulate("PM-254", _pairs(), initial=[0])
    assert np.array_equal(res.node["final_state"], [BANKRUPT, BANKRUPT, SOLVENT, SOLVENT])
    # both bankrupt and holding only each other's deposits: q = (y + r x + z q) / (1 + z)
    assert res.node["deposit_value"] == pytest.approx([Y + r * X, Y + r * X, C1, C1], rel=1e-12)
    assert res.node["late_consumption"][2:] == pytest.approx([C2, C2])
    assert res.scalars["n_bankrupt_others"] == 1


def test_small_shock_is_absorbed_by_the_buffer() -> None:
    """Sec. 5.3: when epsilon c1 <= b(gamma + epsilon) (condition 8) the banks
    of region A are insolvent 'but there are no repercussions for the banks in
    other regions'.  The largest such shock is b(gamma) / (c1 (1 - r/R))."""
    limit = analytic.deposit_run_shock_threshold(GAMMA, Y, R, r)
    assert limit == pytest.approx(0.05) and limit * C1 == pytest.approx(_buffer(GAMMA + limit))
    for eps, expected in ((0.04, INSOLVENT), (limit - 1e-9, INSOLVENT), (limit + 1e-6, BANKRUPT)):
        res = simulate("PM-254", _ring(), initial=[0], shock=eps)
        assert res.node["final_state"][0] == expected, eps
        if expected == INSOLVENT:
            assert np.array_equal(res.node["final_state"][1:], [SOLVENT] * 3)
            assert np.allclose(res.node["deposit_value"], C1) and res.scalars["n_rounds"] == 0
            assert res.node["long_asset_liquidated"][0] == pytest.approx(eps * C1 / r)
    none = simulate("PM-254", _ring(), initial=[0], shock=0.0)
    assert np.array_equal(none.node["final_state"], [SOLVENT] * 4)


#: scrap values on both sides of the three thresholds: with the other defaults
#: (13) fails below 3/14, (11) holds below 3/8 and (9) holds below 3/7
SCRAPS = (0.05, 0.15, 0.21, 0.22, 0.25, 0.31, 0.37, 0.38, 0.40, 0.42, 0.43, 0.45, 0.6)


@pytest.mark.parametrize("scrap", SCRAPS)
def test_thresholds_follow_conditions_8_11_and_13(scrap: float) -> None:
    """What happens on the ring and on the complete network as the scrap value
    changes is what the source's inequalities say: A fails iff (9); on the
    ring D fails (and then everyone) iff (11), which is exact here because B
    still pays in full when D is tested; on the complete network the others
    fail iff (13) is violated."""
    a_fails = EPS * C1 > _buffer(GAMMA + EPS, scrap)
    q_ring = (Y + scrap * X + Z * C1) / (1.0 + Z)
    ring_spreads = a_fails and Z * (C1 - q_ring) > _buffer(GAMMA, scrap)
    q_full = (Y + scrap * X + 1.5 * Z * C1) / (1.0 + 1.5 * Z)
    full_spreads = a_fails and (Z / 2) * (C1 - q_full) > _buffer(GAMMA, scrap)
    ring = simulate("PM-254", _ring(), initial=[0], scrap_value=scrap)
    full = simulate("PM-254", complete(4), initial=[0], scrap_value=scrap, deposit=Z / 2)
    assert ring.scalars["n_bankrupt"] == (4 if ring_spreads else int(a_fails))
    assert full.scalars["n_bankrupt"] == (4 if full_spreads else int(a_fails))
    # the complete network never spreads a run that the ring contains
    assert not (full_spreads and not ring_spreads)


def test_the_scrap_values_tested_cover_all_three_regimes() -> None:
    seen = set()
    for scrap in SCRAPS:
        ring = simulate("PM-254", _ring(), initial=[0], scrap_value=scrap).scalars["n_bankrupt"]
        full = simulate("PM-254", complete(4), initial=[0], scrap_value=scrap,
                        deposit=Z / 2).scalars["n_bankrupt"]
        seen.add((ring, full))
    assert {(4, 4), (4, 1), (1, 1), (0, 0)} <= seen


def test_double_deposits_spill_more() -> None:
    """Sec. 8.3: with deposits of 2z between neighbours the loss to the next
    region, 2z (c1 - q) with q = (y + r x + 2 z c1) / (1 + 2z), is larger than
    with z, so 'contagion gets started more easily'.  Checked on two banks
    that hold each other's deposits, with a scrap value at which a deposit of
    z is survived and one of 2z is not."""
    scrap = 0.40
    pair = StaticGraph.from_edges(2, np.array([0]), np.array([1]))
    for z, spreads in ((Z, False), (2 * Z, True)):
        q = (Y + scrap * X + z * C1) / (1.0 + z)
        assert (z * (C1 - q) > _buffer(GAMMA, scrap)) is spreads
        res = simulate("PM-254", pair, initial=[0], scrap_value=scrap, deposit=z)
        assert res.series["lowest deposit value"][1] == pytest.approx(q, rel=1e-12)
        assert bool(res.node["final_state"][1] == BANKRUPT) == spreads
    # the loss as a function of the deposit, the source's last display of Sec. 8.3
    assert 2 * Z * (C1 - Y - scrap * X) / (1 + 2 * Z) > Z * (C1 - Y - scrap * X) / (1 + Z)


def _equilibria(held: np.ndarray, omega: np.ndarray, scrap: float) -> list[tuple[int, ...]]:
    """All sets of bankrupt banks that are consistent: with the deposit
    values the set implies (Eq. 7 solved by plain dense algebra), exactly the
    banks of the set fail the test need > buffer."""
    n = omega.size
    issued = held.sum(axis=0)
    out = []
    for size in range(n + 1):
        for bad in itertools.combinations(range(n), size):
            mask = np.zeros(n, bool)
            mask[list(bad)] = True
            q = np.full(n, C1)
            if size:
                idx = np.flatnonzero(mask)
                lhs = np.diag(1.0 + issued[idx]) - held[np.ix_(idx, idx)]
                rhs = Y + scrap * X + held[np.ix_(idx, np.flatnonzero(~mask))].sum(axis=1) * C1
                q[idx] = np.linalg.solve(lhs, rhs)
            need = (omega - GAMMA) * C1 + held @ (C1 - q)
            buffer = scrap * (X - (1.0 - omega) * C1 / R)
            if np.array_equal(need > buffer + 1e-12, mask):
                out.append(bad)
    return out


def test_matches_enumeration_of_all_equilibria() -> None:
    """On small random networks with random deposits the engine's bankrupt set
    is an equilibrium found by brute force over all 2^n sets, and it is the
    one contained in every other (the fewest bankruptcies)."""
    rng = np.random.default_rng(7)
    sizes = set()
    for trial in range(60):
        n = int(rng.integers(3, 8))
        # symmetric random deposits: every bank holds what it has issued
        upper = np.triu(rng.random((n, n)) < 0.5, 1) * rng.uniform(0.05, 0.4, (n, n))
        held = upper + upper.T
        if not held.any():
            continue
        src, dst = np.nonzero(np.triu(held, 1))
        g = StaticGraph.from_edges(n, src, dst, held[src, dst])
        scrap = float(rng.uniform(0.05, 0.6))
        start = sorted(rng.choice(n, size=int(rng.integers(1, 3)), replace=False).tolist())
        eps = float(rng.uniform(0.02, 0.3))
        omega = np.full(n, GAMMA)
        omega[start] += eps
        found = _equilibria(held, omega, scrap)
        res = simulate("PM-254", g, initial=start, scrap_value=scrap, shock=eps)
        mine = tuple(np.flatnonzero(res.node["final_state"] == BANKRUPT).tolist())
        assert mine in found, (trial, mine, found)
        assert all(set(mine) <= set(other) for other in found), (trial, mine, found)
        sizes.add(len(mine))
    assert len(sizes) >= 4  # the trials range from no bankruptcy to many


def test_what_the_model_refuses() -> None:
    # a directed chain: bank 1 holds a deposit in bank 0 but has issued none
    with pytest.raises(ValueError, match="hold as much"):
        simulate("PM-254", _directed([(0, 1), (1, 2)], 3), initial=[0])
    # condition (6): the long asset must be the dearest source of liquidity
    with pytest.raises(ValueError, match="condition 6"):
        simulate("PM-254", _ring(), initial=[0], long_return=1.2, scrap_value=1.0, short_asset=0.4)
    # incentive constraint (5): c1 <= c2
    with pytest.raises(ValueError, match="constraint 5"):
        simulate("PM-254", _ring(), initial=[0], short_asset=0.7)
    # weighted ring with unequal deposits is not balanced
    with pytest.raises(ValueError, match="hold as much"):
        simulate("PM-254", _directed([(1, 0), (2, 1), (0, 2)], 3, [0.2, 0.2, 0.3]), initial=[0])
