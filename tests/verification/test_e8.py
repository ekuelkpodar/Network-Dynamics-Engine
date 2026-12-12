"""Verification of engine E8: the auction algorithm (PM-296).

Source: Bertsekas, Annals of Operations Research 14 (1988) 105-123, Sections 2 and 3.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from unde import analytic, simulate
from unde.engines.e8_flow import auction, auction_round
from unde.substrates import StaticGraph


def _dense(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = a.shape[0]
    return np.arange(0, n * n + 1, n), np.tile(np.arange(n), n), a.ravel().astype(float)


def _sparse(n: int, extra: int, top: int, rng: np.random.Generator) -> sp.csr_array:
    """A random problem in which a complete assignment exists: one object per
    person from a random permutation, plus ``extra`` further random pairs per
    person; whole-number values from 1 to ``top``."""
    rows = np.concatenate([np.arange(n), np.repeat(np.arange(n), extra)])
    cols = np.concatenate([rng.permutation(n), rng.integers(0, n, n * extra)])
    m = sp.coo_array((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
    m.sum_duplicates()
    m.data = rng.integers(1, top + 1, m.nnz).astype(float)
    m.sort_indices()
    return m


def _value(m: sp.csr_array, person_object: np.ndarray) -> float:
    return float(sum(m[i, j] for i, j in enumerate(person_object)))


def test_auction_is_optimal_for_integer_values() -> None:
    """Proposition 1, second part: with whole-number values and epsilon < 1/N the
    final assignment is optimal.

    Reference: ``scipy.optimize.linear_sum_assignment`` (a different algorithm).
    Dense N x N problems, N from 2 to 80, values 0 to 100, epsilon = 1/(N+1).
    The total values must be equal exactly (they are whole numbers).
    """
    rng = np.random.default_rng(0)
    for n in (2, 3, 5, 8, 13, 30, 80):
        for _ in range(15):
            a = rng.integers(0, 101, (n, n))
            r = auction(*_dense(a), n, 1.0 / (n + 1))
            assert r["complete"] and sorted(r["person_object"]) == list(range(n))
            rows, cols = linear_sum_assignment(a, maximize=True)
            assert a[np.arange(n), r["person_object"]].sum() == a[rows, cols].sum()


def test_auction_on_sparse_problems() -> None:
    """The same statement when each person may only be given a few objects
    (the sets A(i) of Sec. 2), including persons with a single admissible
    object, for which the bid rule has no second-best value.

    Reference: ``scipy.sparse.csgraph.min_weight_full_bipartite_matching`` on
    the negated values.  Exact equality of whole-number totals.
    """
    rng = np.random.default_rng(1)
    singles = 0
    for n, extra in ((6, 1), (20, 1), (60, 1), (20, 3), (150, 4), (400, 2)):
        for _ in range(8):
            m = _sparse(n, extra, 50, rng)
            singles += int(np.count_nonzero(np.diff(m.indptr) == 1))
            r = auction(m.indptr.astype(np.int64), m.indices, m.data, n, 1.0 / (n + 1))
            assert r["complete"] and sorted(r["person_object"]) == list(range(n))
            neg = m.copy()
            neg.data = -neg.data
            rows, cols = min_weight_full_bipartite_matching(neg)
            assert _value(m, r["person_object"]) == float(m[rows, cols].sum())
    assert singles > 20


def test_auction_within_n_epsilon_for_any_epsilon() -> None:
    """Proposition 1, first part: the final assignment is within N x epsilon of optimal,
    for any epsilon > 0 and (the proof does not use integrality) real values.

    Dense 40 x 40 problems with real values in [0, 10) and epsilon from 0.01 to 5.
    Asserted: optimum - N epsilon <= value <= optimum (a tolerance of 1e-9 for
    the floating-point sums).  Also that a large epsilon does lose value in at
    least one case, so the bound is not satisfied trivially by always being optimal.
    """
    rng = np.random.default_rng(2)
    n = 40
    lost = 0
    for eps in (0.01, 0.1, 0.5, 2.0, 5.0):
        for _ in range(10):
            a = rng.uniform(0, 10, (n, n))
            r = auction(*_dense(a), n, eps)
            value = a[np.arange(n), r["person_object"]].sum()
            rows, cols = linear_sum_assignment(a, maximize=True)
            best = a[rows, cols].sum()
            assert best - analytic.auction_value_bound(n, eps) - 1e-9 <= value <= best + 1e-9
            lost += value < best - 1e-6
    assert lost > 0


def test_epsilon_complementary_slackness_every_round() -> None:
    """Invariants the paper proves for every iteration (Sec. 2 and Sec. 3 a, b).

    After every round, on sparse and dense problems:
    * epsilon-complementary slackness, Eq. (4): every assigned person holds an
      object within epsilon of the best value it could get at current prices;
    * prices never fall, and a price that changed rose by at least epsilon (b);
    * an object once assigned stays assigned (a);
    * no object is held by two persons.
    Tolerance 1e-9 on the inequalities for floating-point sums.
    """
    rng = np.random.default_rng(3)
    for n, extra, eps in ((12, 2, 0.3), (40, 5, 0.05), (25, 24, 1.0)):
        m = _sparse(n, extra, 30, rng)
        indptr, objects, values = m.indptr.astype(np.int64), m.indices.astype(np.int64), m.data
        price = np.zeros(n)
        person_object = np.full(n, -1, np.int64)
        object_person = np.full(n, -1, np.int64)
        work = (np.empty(n, np.int64), np.empty(n, np.float64), np.empty(n, np.int64))
        rounds = 0
        while np.any(person_object < 0):
            before, held = price.copy(), object_person >= 0
            n_free = int(np.count_nonzero(person_object < 0))
            bids = auction_round(indptr, objects, values, eps, price, person_object, object_person, *work)
            rounds += 1
            assert bids == n_free  # every unassigned person bids (bidding phase)
            changed = price != before
            assert np.all(price[changed] >= before[changed] + eps - 1e-9) and changed.any()
            assert np.all(object_person[held] >= 0)
            for i in np.flatnonzero(person_object >= 0):
                j = person_object[i]
                assert object_person[j] == i
                row = slice(indptr[i], indptr[i + 1])
                net = values[row] - price[objects[row]]
                mine = net[objects[row] == j][0]
                assert mine >= net.max() - eps - 1e-9
            assert rounds < 100_000
        assert np.unique(person_object).size == n


def test_figure_6_rounds_grow_like_c_over_epsilon() -> None:
    """The example of Fig. 6: persons 1 and 2 may have objects 1 and 2, person 3
    any of the three; every value is C except a_33 = 0; prices start at 0.

    The paper says the number of bidding phases is proportional to C / epsilon,
    that at each phase one of the persons bids the price of object 1 or 2 up,
    and that this goes on until those prices reach the level C.  Checked:
    * after the first two rounds exactly one person bids per round;
    * the final prices of objects 1 and 2 are at least C and at most C + 3 epsilon,
      and object 3 goes to person 3;
    * rounds x epsilon / C tends to a constant: it is within 1 % of the same
      value (measured: 1.00) for C / epsilon = 320, 640 and 1280, whether C or
      epsilon is varied.  The 1 % allows for the additive constant of a few
      rounds at the start and end.
    """
    indptr = np.array([0, 2, 4, 7])
    objects = np.array([0, 1, 0, 1, 0, 1, 2])
    ratio = []
    for c, eps in ((80.0, 0.25), (160.0, 0.25), (320.0, 0.25), (320.0, 1.0), (320.0, 0.5)):
        values = np.array([c, c, c, c, c, c, 0.0])
        r = auction(indptr, objects, values, 3, eps)
        assert r["complete"] and r["person_object"][2] == 2
        assert np.all(r["price"][:2] >= c) and np.all(r["price"][:2] <= c + 3 * eps + 1e-9)
        assert r["bids"] == r["rounds"] + 3  # 3 bids, then 2, then one per round
        ratio.append(r["rounds"] * eps / c)
    assert max(ratio) / min(ratio) < 1.01 and 0.99 < min(ratio) < 1.02


def _graph(m: sp.csr_array) -> StaticGraph:
    """Persons are nodes 0..N-1, objects N..2N-1, values are edge weights."""
    n = m.shape[0]
    coo = m.tocoo()
    return StaticGraph.from_edges(2 * n, coo.row, coo.col + n, coo.data)


def test_engine_run_matches_kernel_and_scipy() -> None:
    """A run through the public interface on a network: same assignment as the
    kernel, optimal against SciPy, and the reported quantities are consistent.

    Also: an unweighted network (every value 1) gives a maximum matching, and
    networks that are not a valid assignment problem are refused, among them
    one with no complete assignment (Proposition 2 requires one to exist).
    """
    rng = np.random.default_rng(4)
    n = 60
    m = _sparse(n, 4, 40, rng)
    g = _graph(m)
    eps = 1.0 / (n + 1)
    r = simulate("PM-296", g, epsilon=eps)
    k = auction(m.indptr.astype(np.int64), m.indices, m.data, n, eps)
    assert r.stop_reason == "absorbed"
    partner = r.node["partner"]
    assert np.array_equal(partner[:n] - n, k["person_object"])
    assert np.array_equal(partner[partner[:n]], np.arange(n))
    assert np.allclose(r.node["price"][n:], k["price"]) and np.isnan(r.node["price"][:n]).all()
    neg = m.copy()
    neg.data = -neg.data
    rows, cols = min_weight_full_bipartite_matching(neg)
    assert r.scalars["total_value"] == float(m[rows, cols].sum())
    assert r.scalars["n_rounds"] == k["rounds"] and r.scalars["n_bids"] == k["bids"]
    assert r.scalars["value_shortfall_bound"] == pytest.approx(n * eps) and n * eps < 1
    assert r.series["assigned persons"][0] == 0 and r.series["assigned persons"][-1] == n
    assert r.series["bids"][1:].sum() == k["bids"]
    assert np.all(np.diff(r.series["highest price"]) >= 0)
    assert list(r.node["final_state"]) == [1] * (2 * n)

    ones = StaticGraph.from_edges(6, [0, 0, 1, 2, 2], [3, 4, 3, 4, 5])
    r = simulate("PM-296", ones, epsilon=0.2)
    assert r.scalars["total_value"] == 3.0 and r.scalars["n_assigned"] == 3

    with pytest.raises(ValueError, match="no complete assignment"):
        simulate("PM-296", StaticGraph.from_edges(4, [0, 1], [2, 2]), epsilon=0.1)
    with pytest.raises(ValueError, match="join a person"):
        simulate("PM-296", StaticGraph.from_edges(4, [0, 0], [1, 2]), epsilon=0.1)
    with pytest.raises(ValueError, match="even number"):
        simulate("PM-296", StaticGraph.from_edges(3, [0], [2]), epsilon=0.1)
    with pytest.raises(ValueError, match="greater than 0"):
        simulate("PM-296", ones, epsilon=0.0)
