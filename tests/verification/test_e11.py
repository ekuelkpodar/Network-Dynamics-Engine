"""Verification of engine E11: Eisenberg-Noe and Rogers-Veraart clearing, DebtRank.

Edge u -> v of weight w: u owes v the amount w.  The deterministic models are
compared with exact values, so tolerances are floating-point tolerances
(1e-9 relative unless a test says otherwise), not statistical ones.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from unde import analytic, simulate
from unde.run.results import RunResult
from unde.substrates.static import StaticGraph

TOL = 1e-9


# ------------------------------------------------------------ helpers
def _graph(liabilities: np.ndarray) -> StaticGraph:
    src, dst = np.nonzero(liabilities)
    return StaticGraph.from_edges(liabilities.shape[0], src, dst, liabilities[src, dst], directed=True)


def _random_system(rng: np.random.Generator, n: int, density: float,
                   cash: float) -> tuple[np.ndarray, np.ndarray]:
    """Random liabilities (some nodes owe nothing) and outside assets (some are zero)."""
    lia = rng.uniform(0.5, 5.0, (n, n)) * (rng.random((n, n)) < density)
    np.fill_diagonal(lia, 0.0)
    lia[rng.random(n) < 0.1] = 0.0
    e = rng.uniform(0.0, cash, n) * (rng.random(n) < 0.8)
    return lia, e


def _phi(lia: np.ndarray, e: np.ndarray, p: np.ndarray, alpha: float = 1.0,
         beta: float = 1.0) -> np.ndarray:
    """The clearing map, written out from the definition (Rogers & Veraart
    Eq. 1; for alpha = beta = 1 Eisenberg & Noe's Phi(p) = min(Pi^T p + e, p-bar))."""
    owed = lia.sum(axis=1)
    n = len(e)
    out = np.empty(n)
    for i in range(n):
        receipts = sum(p[j] * lia[j, i] / owed[j] for j in range(n) if owed[j] > 0)
        out[i] = owed[i] if owed[i] <= e[i] + receipts else alpha * e[i] + beta * receipts
    return out


def _run_en(lia: np.ndarray, e: np.ndarray) -> RunResult:
    return simulate("PM-088", _graph(lia), external_assets=e)


def _run_rv(lia: np.ndarray, e: np.ndarray, alpha: float, beta: float) -> RunResult:
    return simulate("PM-134", _graph(lia), external_assets=e, alpha=alpha, beta=beta)


# ------------------------------------------------------- Eisenberg-Noe
def test_eisenberg_noe_appendix_example() -> None:
    """The paper's Appendix 2.  Two nodes that owe each other 1.00 and have no
    outside cash: every t (1, 1), 0 <= t <= 1, is a clearing vector; the run
    returns the greatest, (1, 1), with nobody in default.  With one cent given
    to the first node the unique clearing vector is (1.00, 1.00), as printed."""
    lia = np.array([[0.0, 1.0], [1.0, 0.0]])
    for t in (0.0, 0.3, 1.0):  # the family of clearing vectors of the irregular system
        assert np.allclose(_phi(lia, np.zeros(2), np.full(2, t)), t)
    r = _run_en(lia, np.zeros(2))
    assert list(r.node["payment"]) == [1.0, 1.0] and r.scalars["n_default"] == 0
    r = _run_en(lia, np.array([0.01, 0.0]))
    assert list(r.node["payment"]) == [1.0, 1.0] and r.scalars["n_default"] == 0
    assert r.node["value"] == pytest.approx([0.01, 0.0], abs=1e-15)
    for t in (0.0, 0.3, 0.99):  # ... and the smaller vectors no longer clear
        assert not np.allclose(_phi(lia, np.array([0.01, 0.0]), np.full(2, t)), t)


def test_eisenberg_noe_hand_worked_chain() -> None:
    """Three cases solved by hand from Definition 1.

    Chain: 0 owes 1 ten, 1 owes 2 eight, cash (4, 1, 0).  Node 0 has 4 < 10 and
    pays 4 (first wave).  Node 1 then has 1 + 4 = 5 < 8 and pays 5 (second
    wave; with full payment from 0 it would have been solvent).  Node 2 ends
    with 5.

    Cycle with one default: 0 owes 1 two, 1 owes 0 one, cash (0.5, 0).  Node 0
    has 1 + 0.5 < 2 and pays 1.5; node 1 receives 1.5 >= 1 and keeps 0.5.

    Cycle with a second-wave default: 0 owes 1 four; 1 owes 0 four and 2 four;
    cash (1, 1, 0).  Node 1 has 5 < 8.  If node 0 paid in full node 1 would pay
    5, half of it to node 0, which then has 3.5 < 4: node 0 fails in the second
    wave.  Solving x0 = 1 + x1/2, x1 = 1 + x0 gives x0 = 3, x1 = 4; node 2
    receives 2, which is all the cash that entered the system.
    """
    r = _run_en(np.array([[0, 10.0, 0], [0, 0, 8.0], [0, 0, 0]]), np.array([4.0, 1.0, 0.0]))
    assert r.node["payment"] == pytest.approx([4.0, 5.0, 0.0], rel=TOL)
    assert r.node["value"] == pytest.approx([0.0, 0.0, 5.0], rel=TOL)
    assert list(r.node["final_state"]) == [1, 1, 0]
    assert np.array_equal(r.node["default_round"], [1.0, 2.0, np.nan], equal_nan=True)
    assert r.scalars["n_rounds"] == 2 and r.scalars["n_default"] == 2
    assert list(r.series["in default"]) == [0, 1, 2, 2]  # the last round finds nothing new
    assert r.series["total payments"] == pytest.approx([18.0, 12.0, 9.0, 9.0])

    r = _run_en(np.array([[0, 2.0], [1.0, 0]]), np.array([0.5, 0.0]))
    assert r.node["payment"] == pytest.approx([1.5, 1.0], rel=TOL)
    assert r.node["value"] == pytest.approx([0.0, 0.5], rel=TOL)
    assert r.node["recovery_rate"] == pytest.approx([0.75, 1.0], rel=TOL)

    r = _run_en(np.array([[0, 4.0, 0], [4.0, 0, 4.0], [0, 0, 0]]), np.array([1.0, 1.0, 0.0]))
    assert r.node["payment"] == pytest.approx([3.0, 4.0, 0.0], rel=TOL)
    assert r.node["value"] == pytest.approx([0.0, 0.0, 2.0], abs=1e-12)
    assert np.array_equal(r.node["default_round"], [2.0, 1.0, np.nan], equal_nan=True)


def test_eisenberg_noe_matches_linear_program() -> None:
    """Lemma 4: a maximiser of any strictly increasing function of the payments
    subject to limited liability (p <= Pi^T p + e, 0 <= p <= p-bar) is a
    clearing vector.  The total payment is maximised with SciPy's HiGHS solver
    and compared with the fictitious default algorithm on random systems of
    40 nodes (dense and sparse, low and high cash, some nodes owing nothing,
    some without cash).  Both give the greatest clearing vector.  The solver
    returns a vertex of the feasible set, and the two agree to 1e-14 of the
    largest obligation when measured; the tolerance is 1e-9."""
    rng = np.random.default_rng(88)
    n_defaults = []
    for trial in range(30):
        lia, e = _random_system(rng, 40, (0.08, 0.3, 0.8)[trial % 3], (0.5, 5.0, 400.0)[trial % 3])
        owed = lia.sum(axis=1)
        pi = np.divide(lia, owed[:, None], out=np.zeros_like(lia), where=owed[:, None] > 0)
        lp = linprog(-np.ones(40), A_ub=np.eye(40) - pi.T, b_ub=e,
                     bounds=list(zip(np.zeros(40), owed, strict=True)), method="highs")
        assert lp.status == 0
        r = _run_en(lia, e)
        assert np.abs(r.node["payment"] - lp.x).max() <= 1e-9 * owed.max()
        n_defaults.append(r.scalars["n_default"])
    assert min(n_defaults) <= 5 and max(n_defaults) >= 30  # from a few defaults to most of the 40 nodes


def test_eisenberg_noe_satisfies_definition_and_lemma_3() -> None:
    """On random systems the result satisfies Definition 1 directly (payments
    within [0, p-bar]; limited liability; absolute priority: a node pays in
    full or pays out everything it has), the recorded rounds form a decreasing
    sequence of total payments that ends after at most n waves (Lemma 3), the
    nodes marked in default are exactly those that pay less than they owe, and
    the value left in the nodes equals the cash that entered (no value is
    created or destroyed)."""
    rng = np.random.default_rng(1)
    for _trial in range(40):
        n = int(rng.integers(3, 60))
        lia, e = _random_system(rng, n, float(rng.uniform(0.05, 0.9)), float(rng.choice([0.3, 3.0, 30.0])))
        r = _run_en(lia, e)
        p, owed = r.node["payment"], lia.sum(axis=1)
        assert np.all(p >= 0) and np.all(p <= owed * (1 + TOL))
        pi = np.divide(lia, owed[:, None], out=np.zeros_like(lia), where=owed[:, None] > 0)
        has = pi.T @ p + e
        scale = owed.max() + e.max() + 1.0
        assert np.all(p <= has + TOL * scale)  # limited liability
        full = np.isclose(p, owed, rtol=TOL, atol=0)
        assert np.all(full | (np.abs(p - has) <= TOL * scale))  # absolute priority
        assert np.array_equal(r.node["final_state"] == 1, ~full)
        assert r.scalars["n_rounds"] <= n and r.stop_reason == "absorbed"
        assert np.all(np.diff(r.series["total payments"]) <= TOL * scale)
        assert np.all(np.diff(r.series["in default"]) >= 0)
        assert r.scalars["total_value"] == pytest.approx(e.sum(), rel=1e-9, abs=1e-9)
        assert r.scalars["default_costs"] == 0.0


def test_eisenberg_noe_matches_picard_iteration() -> None:
    """Repeated application of the paper's map Phi starting from full payment
    decreases to the greatest clearing vector (Theorem 1 with Tarski's theorem;
    the iteration is spelled out in Rogers & Veraart, proof of Theorem 3.1).
    It is an independent, slower route to the same vector: no default sets, no
    linear solves.  Iterated until it moves by less than 1e-13; compared at
    1e-7 because that iteration converges only geometrically."""
    rng = np.random.default_rng(5)
    for _trial in range(10):
        lia, e = _random_system(rng, 12, 0.4, 2.0)
        p = lia.sum(axis=1)
        for _ in range(100_000):
            q = _phi(lia, e, p)
            done = np.abs(q - p).max() < 1e-13
            p = q
            if done:
                break
        assert done
        assert _run_en(lia, e).node["payment"] == pytest.approx(p, abs=1e-7)


# ------------------------------------------------------ Rogers-Veraart
def test_rogers_veraart_example_3_3() -> None:
    """Example 3.3: bank 1 owes K1 to bank 2, bank 2 owes K2 = 2.2 to bank 1,
    outside assets (1, 1), alpha = beta = 1/2.  With K1 = 2 the clearing vector
    found is (2, 2.2).  With K1 = 2.2 both (1, 1) and (2.2, 2.2) are clearing
    vectors; the run returns the greatest."""
    e = np.ones(2)
    r = _run_rv(np.array([[0, 2.0], [2.2, 0]]), e, 0.5, 0.5)
    assert list(r.node["payment"]) == [2.0, 2.2] and r.scalars["n_default"] == 0
    lia = np.array([[0, 2.2], [2.2, 0]])
    for p in (np.array([1.0, 1.0]), np.array([2.2, 2.2])):
        assert np.allclose(_phi(lia, e, p, 0.5, 0.5), p)
    r = _run_rv(lia, e, 0.5, 0.5)
    assert list(r.node["payment"]) == [2.2, 2.2]


CIRCULAR = [(a, eps, g, al, be)
            for a in (0.5, 2.0) for eps in (0.2, 1.0) for g in (0.05, 0.6, 0.95)
            for al in (0.1, 0.6, 1.0) for be in (0.3, 0.9, 1.0)]


def test_rogers_veraart_circular_lemma_5_2() -> None:
    """Sec. 5.1, Lemma 5.2, for the two-bank system and for six banks in a ring
    (the paper reduces 2N banks to two by symmetry).  gamma is given as a
    fraction of its upper limit eps/(1+eps) (condition 12).  Checked: bank 2
    always defaults; bank 1 defaults exactly when condition (13) holds; then
    the payments are Eq. (15); otherwise bank 1 pays a.

    Not reproduced as printed: Eq. (14) of the working paper gives the payment
    of bank 2 as a + alpha gamma (1+eps).  Definition 2.6 and the paper's own
    proof of part 1 give beta a + alpha gamma (1+eps); the run agrees with the
    latter, and with Eq. (14) only when beta = 1 (asserted below)."""
    seen = set()
    for a, eps, frac, alpha, beta in CIRCULAR:
        gamma = frac * eps / (1 + eps)
        (p1, p2), contagion = analytic.rogers_veraart_circular(a, eps, gamma, alpha, beta)
        assert contagion == (gamma < a * (1 - beta) / (alpha * (1 + eps) + 1 - eps))  # (13)
        for n in (2, 6):
            lia = np.zeros((n, n))
            for i in range(n):
                lia[i, (i + 1) % n] = a if i % 2 == 0 else a + eps
            e = gamma * np.where(np.arange(n) % 2 == 0, 1 - eps, 1 + eps)
            r = _run_rv(lia, e, alpha, beta)
            assert r.node["payment"] == pytest.approx(np.tile([p1, p2], n // 2), rel=TOL)
            assert list(r.node["final_state"]) == [int(contagion), 1] * (n // 2)
            if contagion:
                assert np.array_equal(r.node["default_round"], np.tile([2.0, 1.0], n // 2))
        if not contagion and beta == 1.0:
            assert p2 == pytest.approx(a + alpha * gamma * (1 + eps), rel=TOL)  # Eq. (14) as printed
        seen.add(contagion)
    assert seen == {True, False}
    # Remark 5.4: with beta = 1 bank 1 never suffers a contagious default
    assert not any(analytic.rogers_veraart_circular(a, eps, f * eps / (1 + eps), al, be)[1]
                   for a, eps, f, al, be in CIRCULAR if be == 1.0)


def test_rogers_veraart_star_lemma_5_6() -> None:
    """Sec. 5.2, Lemma 5.6, for N = 1, 2, 5 pairs: the banks that owe the
    centre default (condition 16); the centre defaults exactly when condition
    (19) holds, and then the payments are Eq. (20); otherwise the centre pays
    all it owes (N a; Eq. (18) prints a, the three-bank case) and each debtor
    pays alpha gamma (1 + a).  The centre is node 0, its creditors are the odd
    nodes and its debtors the even ones."""
    seen = set()
    for n_pairs, a, frac, alpha, beta in itertools.product(
            (1, 2, 5), (0.3, 0.9), (0.2, 0.7, 0.98), (0.05, 0.5, 1.0), (0.4, 1.0)):
        gamma = frac * a / (1 + a)
        (centre, creditor, debtor), contagion = analytic.rogers_veraart_star(n_pairs, a, gamma, alpha, beta)
        assert contagion == (alpha < (a * n_pairs - gamma) / (n_pairs * gamma * (1 + a)))  # (17)/(19)
        n = 2 * n_pairs + 1
        lia = np.zeros((n, n))
        e = np.empty(n)
        e[0] = gamma
        for k in range(n_pairs):
            lia[0, 2 * k + 1] = a
            lia[2 * k + 2, 0] = a
            e[2 * k + 1], e[2 * k + 2] = gamma * (1 - a), gamma * (1 + a)
        r = _run_rv(lia, e, alpha, beta)
        want = np.array([centre] + [creditor, debtor] * n_pairs)
        assert r.node["payment"] == pytest.approx(want, rel=TOL, abs=1e-15)
        assert list(r.node["final_state"]) == [int(contagion)] + [0, 1] * n_pairs
        if n_pairs == 1 and not contagion:
            assert r.node["payment"][0] == pytest.approx(a, rel=TOL)  # Eq. (18) as printed
        seen.add(contagion)
    assert seen == {True, False}


#: Eq. (21): liabilities and outside assets of the six-bank example of Sec. 5.3
ASYMMETRIC_L = np.array([
    [0, 4.94, 2.47, 5.59, 0, 0],
    [6, 0, 0, 2, 0, 0],
    [0, 13, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 8],
    [12, 0, 0, 0, 0, 0],
    [2.79, 6.21, 0, 0, 0, 0],
])
ASYMMETRIC_E = np.array([1, 1, 11.51, 1.4, 12.5, 2])


def test_rogers_veraart_asymmetric_example_minimum_assets() -> None:
    """Sec. 5.3: for the six-bank system of Eq. (21) the paper prints the
    outside assets needed to avoid insolvency when all others pay in full,
    xi = (0, 0, 10.53, 0.41, 12, 1).  With the printed assets nobody defaults;
    when the assets are scaled by gamma, the banks that fail in the first round
    are exactly those with gamma e_i < xi_i ('banks 3, 4, 5, 6 can become
    level-0 insolvent')."""
    xi = analytic.minimum_outside_assets(_graph(ASYMMETRIC_L))
    assert xi == pytest.approx([0, 0, 10.53, 0.41, 12, 1], abs=1e-12)
    assert _run_rv(ASYMMETRIC_L, ASYMMETRIC_E, 0.5, 0.5).scalars["n_default"] == 0
    for gamma in (0.97, 0.9, 0.6, 0.4, 0.2):
        r = _run_rv(ASYMMETRIC_L, gamma * ASYMMETRIC_E, 0.5, 0.5)
        assert np.array_equal(r.node["default_round"] == 1.0, gamma * ASYMMETRIC_E < xi)
        assert not np.any(r.node["default_round"][:2] == 1.0)


def test_rogers_veraart_loss_identity_lemma_4_8() -> None:
    """Lemma 4.8: start from a system in which every bank is solvent, reduce the
    outside assets from e to e~ so that some bank fails.  Then the total value
    of the banks falls by sum(e - e~) plus, for every bank in default,
    (1 - alpha) e~_i + (1 - beta) times what it receives.  Random systems of
    25 banks; e is the minimum that keeps everyone solvent plus a margin."""
    rng = np.random.default_rng(134)
    checked = 0
    for _trial in range(40):
        lia, _ = _random_system(rng, 25, 0.25, 1.0)
        owed, due = lia.sum(axis=1), lia.sum(axis=0)
        e = np.maximum(0.0, owed - due) + rng.uniform(0.1, 2.0, 25)
        alpha, beta = rng.uniform(0.1, 1.0, 2)
        before = _run_rv(lia, e, alpha, beta)
        assert before.scalars["n_default"] == 0
        assert before.node["value"] == pytest.approx(due + e - owed, rel=TOL, abs=1e-12)
        reduced = e * rng.uniform(0.0, 1.0, 25)
        after = _run_rv(lia, reduced, alpha, beta)
        if after.scalars["n_default"] == 0:
            continue
        checked += 1
        p = after.node["payment"]
        pi = np.divide(lia, owed[:, None], out=np.zeros_like(lia), where=owed[:, None] > 0)
        # "pays less than it owes", against the engine's own sum of the bank's debts (the
        # dense row sum above can differ from it in the last bit)
        bad = p < after.node["obligation"]
        loss = (e - reduced).sum() + np.sum(((1 - alpha) * reduced + (1 - beta) * (pi.T @ p))[bad])
        assert before.scalars["total_value"] - after.scalars["total_value"] == pytest.approx(loss, rel=1e-9)
        assert after.scalars["default_costs"] == pytest.approx(loss - (e - reduced).sum(), rel=1e-9, abs=1e-12)
        assert np.array_equal(bad, after.node["final_state"] == 1)
    assert checked >= 30


def test_rogers_veraart_is_greatest_clearing_vector() -> None:
    """Theorem 3.8: the algorithm ends at the greatest clearing vector, in at
    most n rounds.  Brute force on random systems of 7 banks: for each of the
    2^7 possible sets of defaulting banks solve the payments that set implies
    and keep those that are fixed points of the map of Eq. (1).  The run must
    return a fixed point that is at least as large, bank by bank, as every
    other one.  Cases with several clearing vectors must occur for the test to
    mean anything (asserted)."""
    rng = np.random.default_rng(3)
    n = 7
    several = 0
    for _trial in range(60):
        lia = rng.integers(1, 6, (n, n)).astype(float) * (rng.random((n, n)) < 0.5)
        np.fill_diagonal(lia, 0.0)
        e = rng.integers(0, 4, n).astype(float)
        alpha, beta = (float(x) for x in rng.choice([0.25, 0.5, 0.75, 1.0], 2))
        owed = lia.sum(axis=1)
        pi = np.divide(lia, owed[:, None], out=np.zeros_like(lia), where=owed[:, None] > 0)
        fixed = []
        for mask in itertools.product((False, True), repeat=n):
            bad = np.array(mask)
            m = np.eye(n)
            rhs = owed.copy()
            m[bad] -= beta * pi.T[bad] * bad  # x_i - beta sum_{j bad} pi_ji x_j
            rhs[bad] = alpha * e[bad] + beta * (pi.T[bad] * ~bad) @ owed
            try:
                p = np.linalg.solve(m, rhs)
            except np.linalg.LinAlgError:
                continue
            if np.all(p >= -1e-12) and np.allclose(_phi(lia, e, p, alpha, beta), p, rtol=0, atol=1e-10):
                fixed.append(p)
        assert fixed
        distinct = np.unique(np.round(fixed, 8), axis=0)
        several += len(distinct) > 1
        r = _run_rv(lia, e, alpha, beta)
        p = r.node["payment"]
        assert np.allclose(_phi(lia, e, p, alpha, beta), p, rtol=0, atol=1e-10)
        for q in distinct:
            assert np.all(p >= q - 1e-7)
        assert r.scalars["n_rounds"] <= n
    assert several >= 5


def test_rogers_veraart_without_costs_is_eisenberg_noe() -> None:
    """Remark 3.5: with alpha = beta = 1 the model is Eisenberg & Noe's.  The
    two catalogue entries then give identical runs, round by round."""
    rng = np.random.default_rng(7)
    for _trial in range(10):
        lia, e = _random_system(rng, 30, 0.2, 2.0)
        a, b = _run_en(lia, e), _run_rv(lia, e, 1.0, 1.0)
        assert np.array_equal(a.node["payment"], b.node["payment"])
        for name in a.series:
            assert np.array_equal(a.series[name], b.series[name])
    # and default costs can only lower the payments
    c = _run_rv(lia, e, 0.5, 0.5)
    assert np.all(c.node["payment"] <= a.node["payment"] + 1e-12)
    assert c.scalars["n_default"] >= a.scalars["n_default"]


# ------------------------------------------------------------ DebtRank
#: the network of Supplementary Fig. 5, as (distressed node, node it impacts), nodes renumbered from 0
SI_EDGES = [(0, 1), (0, 2), (0, 3), (1, 4), (3, 5), (4, 6), (5, 7), (4, 1), (5, 4)]


def test_debtrank_supplementary_worked_example() -> None:
    """Supplementary Information Sec. 3.2.1, Fig. 5: eight nodes, impact 0.5 on
    every link, psi = 1 on node 1, economic value 1/8 each.  Printed: step by
    step distress (0.5 for nodes 2-4; 0.25 for 5 and 6; 0.125 for 7 and 8, with
    node 5 and node 2 each gaining 0.125), the dynamics stopping at step 5, a
    sum of 2.5 over the other nodes, 3.5 in all, and R = 2.5/8 = 0.3125.
    Impact 0.5 is obtained with amounts of 1 and equity 2 everywhere."""
    src, dst = zip(*SI_EDGES, strict=True)
    g = StaticGraph.from_edges(8, src, dst, directed=True)
    r = simulate("PM-089", g, equity=2.0, psi=1.0, economic_value="equal", initial=[0])
    h = r.node["distress"]
    assert list(h) == [1.0, 0.625, 0.5, 0.5, 0.375, 0.25, 0.125, 0.125]
    assert h[1:].sum() == 2.5 and h.sum() == 3.5
    assert r.scalars["debtrank"] == 0.3125
    assert list(r.t) == [0, 1, 2, 3, 4]  # the paper's steps 1 to 5
    assert r.stop_reason == "absorbed" and np.all(r.node["final_state"] == 2)
    # the figure's panels: who is distressed at each step, and the running total
    assert list(r.series["distressed"]) == [1, 3, 2, 2, 0]
    assert list(r.series["induced distress"]) == [0.0, 1.5 / 8, 2.0 / 8, 2.5 / 8, 2.5 / 8]
    assert np.array_equal(r.node["first_distress_round"], [0, 1, 1, 1, 2, 2, 3, 3])
    assert r.scalars["n_affected"] == 7 and r.scalars["n_defaulted"] == 0


def test_debtrank_impact_matrix_example() -> None:
    """Supplementary Information Sec. 3.2.2, Fig. 6: nodes 2, 3, 4 have invested
    10, 5, 15 in node 1 and have capital 20, 12.5, 25; the impacts of node 1 on
    them are printed as 0.5, 0.4, 0.6.  After one round from a default of node
    1 their distress equals those impacts.  The economic value by lending is
    each node's share of the 30 lent: 1/3, 1/6, 1/2 (Methods, v_j)."""
    g = StaticGraph.from_edges(4, [0, 0, 0], [1, 2, 3], [10.0, 5.0, 15.0], directed=True)
    r = simulate("PM-089", g, equity=[1.0, 20.0, 12.5, 25.0], initial=[0])
    assert r.node["distress"] == pytest.approx([1.0, 0.5, 0.4, 0.6], rel=1e-15)
    assert r.node["economic_value"] == pytest.approx([0, 1 / 3, 1 / 6, 1 / 2], rel=1e-15)
    assert r.scalars["debtrank"] == pytest.approx(0.5 / 3 + 0.4 / 6 + 0.6 / 2, rel=1e-14)


def test_debtrank_hand_worked_cases() -> None:
    """Cases worked by hand from Eqs. (3)-(5).

    Two nodes that owe each other 1, equity 2 (impact 0.5 each way), psi = 1 on
    node 0, equal values: node 1 reaches 0.5; it passes 0.25 back, but node 0
    is capped at 1; node 0, now inactive, does not pass anything on again.
    R = (1 + 0.5)/2 - 1/2 = 0.25.

    Cap: nodes 0 and 1 each owe node 2 an amount 4, equity of node 2 is 5
    (impact 0.8); both default: node 2 gets min(1, 1.6) = 1, a default.

    Impact capped at 1: a debt of 10 against equity 4 passes the full distress
    psi = 0.3 and no more.

    psi = 0: nothing spreads and R = 0.
    """
    two = StaticGraph.from_edges(2, [0, 1], [1, 0], directed=True)
    r = simulate("PM-089", two, equity=2.0, economic_value="equal", initial=[0])
    assert list(r.node["distress"]) == [1.0, 0.5] and r.scalars["debtrank"] == 0.25
    assert list(r.t) == [0, 1, 2] and list(r.series["distressed"]) == [1, 1, 0]

    g = StaticGraph.from_edges(3, [0, 1], [2, 2], [4.0, 4.0], directed=True)
    r = simulate("PM-089", g, equity=5.0, initial=[0, 1])
    assert list(r.node["distress"]) == [1.0, 1.0, 1.0]
    assert r.scalars["n_defaulted"] == 1 and r.scalars["debtrank"] == 1.0  # node 2 holds all the lending

    g = StaticGraph.from_edges(2, [0], [1], [10.0], directed=True)
    r = simulate("PM-089", g, equity=4.0, psi=0.3, initial=[0])
    assert list(r.node["distress"]) == [0.3, 0.3]

    r = simulate("PM-089", two, equity=2.0, psi=0.0, initial=[0])
    assert r.scalars["debtrank"] == 0.0 and r.scalars["n_affected"] == 0
    assert list(r.node["final_state"]) == [2, 0]


def _debtrank_reference(amount: np.ndarray, equity: np.ndarray, start: list[int], psi: float,
                        value: np.ndarray) -> tuple[np.ndarray, list[str], float, int]:
    """Eqs. (3)-(5) written out with plain loops in the paper's own notation:
    A[i][j] is the amount i has invested in j and W[i][j] = min(1, A[j][i]/E[j])."""
    n = len(equity)
    a = amount.T  # amount[u, v]: u owes v, i.e. v has invested it in u
    w = [[min(1.0, a[j][i] / equity[j]) for j in range(n)] for i in range(n)]
    h = [psi if i in start else 0.0 for i in range(n)]
    s = ["D" if i in start else "U" for i in range(n)]
    h1 = list(h)
    steps = 0
    while "D" in s:
        new_h = [min(1.0, h[i] + sum(w[j][i] * h[j] for j in range(n) if s[j] == "D")) for i in range(n)]
        new_s = []
        for i in range(n):
            if s[i] == "D":
                new_s.append("I")
            elif new_h[i] > 0 and s[i] != "I":
                new_s.append("D")
            else:
                new_s.append(s[i])
        h, s = new_h, new_s
        steps += 1
    return np.array(h), s, sum((h[j] - h1[j]) * value[j] for j in range(n)), steps


def test_debtrank_matches_independent_reference() -> None:
    """The engine against a separate, loop-by-loop transcription of Eqs. (3)-(5)
    on random directed weighted networks with cycles, random capital, one to
    four starting nodes and several levels of psi.  Agreement to 1e-12 (the
    two add the same terms in a different order)."""
    rng = np.random.default_rng(89)
    capped = 0
    for trial in range(60):
        n = int(rng.integers(4, 30))
        amount = rng.uniform(0.1, 3.0, (n, n)) * (rng.random((n, n)) < rng.uniform(0.05, 0.4))
        np.fill_diagonal(amount, 0.0)
        if not amount.any():
            continue
        equity = rng.uniform(0.5, 8.0, n)
        start = sorted(int(x) for x in rng.choice(n, size=int(rng.integers(1, 5)), replace=False))
        psi = float(rng.choice([0.1, 0.5, 1.0]))
        mode = ("lending", "equal")[trial % 2]
        lent = amount.sum(axis=0)
        value = lent / lent.sum() if mode == "lending" else np.full(n, 1 / n)
        h, s, rank, steps = _debtrank_reference(amount, equity, start, psi, value)
        r = simulate("PM-089", _graph(amount), equity=equity, psi=psi, economic_value=mode, initial=start)
        assert r.node["distress"] == pytest.approx(h, abs=1e-12)
        assert [("U", "D", "I")[c] for c in r.node["final_state"]] == s
        assert r.scalars["debtrank"] == pytest.approx(rank, abs=1e-12)
        # the reference stops when no node is distressed; the engine's last round is the one
        # in which the last distressed nodes become inactive
        assert r.scalars["n_rounds"] == steps
        assert np.all(h <= 1.0) and 0.0 <= rank <= 1.0
        capped += int(np.any(h[[i for i in range(n) if i not in start]] >= 1.0))
    assert capped >= 5  # the cap of Eq. (3) was exercised


def test_debtrank_on_a_tree_is_a_product_of_impacts() -> None:
    """On a tree of debts pointing away from the starting node every node is
    reached exactly once, so Eq. (3) gives it psi times the product of the
    impacts along its path (all below 1 here, so no cap).  Random trees of 200
    nodes with random amounts and capital."""
    rng = np.random.default_rng(11)
    for _trial in range(5):
        n = 200
        parent = np.array([int(rng.integers(0, i)) for i in range(1, n)])
        amount = rng.uniform(0.1, 1.0, n - 1)
        equity = rng.uniform(1.0, 3.0, n)
        g = StaticGraph.from_edges(n, parent, np.arange(1, n), amount, directed=True)
        psi = 0.8
        want = np.empty(n)
        want[0] = psi
        depth = np.zeros(n)
        for i in range(1, n):
            want[i] = want[parent[i - 1]] * amount[i - 1] / equity[i]
            depth[i] = depth[parent[i - 1]] + 1
        r = simulate("PM-089", g, equity=equity, psi=psi, initial=[0])
        assert r.node["distress"] == pytest.approx(want, rel=1e-12)
        assert np.array_equal(r.node["first_distress_round"], depth)
        value = np.zeros(n)
        np.add.at(value, np.arange(1, n), amount)
        assert r.scalars["debtrank"] == pytest.approx((want[1:] * value[1:]).sum() / value.sum(), rel=1e-12)
