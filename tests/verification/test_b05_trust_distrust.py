"""Verification of PM-510, propagation of trust and distrust (Guha, Kumar,
Raghavan and Tomkins, WWW 2004)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_trust import gk_combined, gk_final_beliefs, gk_round_majority, gk_round_top
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-510")
E_STAR = (0.4, 0.4, 0.1, 0.1)


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_atomic_propagations() -> None:
    """Sec. 3.1, Fig. 1: direct propagation turns i -> j -> k into i -> k
    (B B), co-citation turns i1 -> j1, i1 -> j2, i2 -> j2 into i2 -> j1
    (B B^T B); transpose and coupling follow Table 2."""
    b = np.zeros((3, 3))
    b[0, 1] = b[1, 2] = 1.0
    assert (b @ gk_combined(b, (1, 0, 0, 0)))[0, 2] == 1.0
    b = np.zeros((4, 4))  # users 0 = i1, 1 = i2, 2 = j1, 3 = j2
    b[0, 2] = b[0, 3] = b[1, 3] = 1.0
    assert (b @ gk_combined(b, (0, 1, 0, 0)))[1, 2] > 0
    assert b[1, 2] == 0
    np.testing.assert_array_equal(gk_combined(b, (0, 0, 1, 0)), b.T)
    np.testing.assert_array_equal(gk_combined(b, (0, 0, 0, 1)), b @ b.T)


def _signed_graph(seed: int, n: int = 40, m: int = 160) -> tuple[StaticGraph, np.ndarray]:
    rng = np.random.default_rng(seed)
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < m:
        i, j = rng.integers(n, size=2)
        if i != j:
            pairs.add((int(i), int(j)))
    src, dst = (np.array(x) for x in zip(*sorted(pairs), strict=True))
    w = np.where(rng.random(m) < 0.2, -1.0, 1.0)
    s = np.zeros((n, n))
    s[src, dst] = w
    return StaticGraph.from_edges(n, src, dst, weights=w, directed=True), s


def _check_against_dense(variant: str | None, propagation: str, gamma: float | None) -> None:
    g, s = _signed_graph(5)
    k = 4
    r = simulate(M, g, _params(K=k, trials=60), seed=3, variant=variant)
    assert r.stop_reason == "absorbed" and r.scalars["trials"] == 60
    # repeat the masked trials with the full matrices of Sec. 3.2 and the roundings of Sec. 3.2.3
    ev = r.events
    tau = float((s[s != 0] > 0).mean())
    wrong = np.zeros(3)
    for i, j in zip(ev["judge"], ev["judged"], strict=True):
        sm = s.copy()
        sm[i, j] = 0.0
        f = gk_final_beliefs((sm > 0).astype(float), (sm < 0).astype(float), E_STAR, k, propagation,
                             gamma)[i]
        judged = np.flatnonzero(sm[i])
        labels = sm[i, judged].astype(np.int64)
        tau_i = float((labels > 0).mean()) if len(labels) else tau
        truth = s[i, j]
        wrong += [gk_round_top(f, j, i, tau) != truth, gk_round_top(f, j, i, tau_i) != truth,
                  gk_round_majority(f, j, judged, labels) != truth]
    got = [r.scalars["error_global"], r.scalars["error_local"], r.scalars["error_majority"]]
    np.testing.assert_allclose(got, wrong / 60, atol=1e-12)


def test_engine_matches_the_full_matrices() -> None:
    """The engine's masked matrix-vector products give the same predictions
    as forming F = P(K) or sum gamma^k P(k) in full (Sec. 3.2), for the
    three distrust models and both iterations."""
    _check_against_dense(None, "one-step", None)
    _check_against_dense("trust-only", "trust-only", None)
    _check_against_dense("propagated", "propagated", None)
    _check_against_dense("wlc", "one-step", 0.5)


def test_majority_rounding_of_figure_2() -> None:
    """Fig. 2: the labels of i's judged users sorted by F_i read
    + + + - - + + + + + ? + + - + - - - - - - -; the smallest window round
    j with a majority holds + on both sides, so j is predicted +."""
    seq = "+++--+++++" + "?" + "++-+-------"
    labels = np.array([1 if c == "+" else -1 for c in seq if c != "?"], np.int64)
    n = len(labels) + 1
    pos = seq.index("?")
    row = np.arange(n, dtype=float)  # F_i increasing along the sequence
    judged = np.array([x for x in range(n) if x != pos], np.int64)
    assert gk_round_majority(row, pos, judged, labels) == 1
    # Global rounding: the top tau share of the row is trust
    assert gk_round_top(row, n - 1, 0, 0.3) == 1 and gk_round_top(row, 1, 0, 0.3) == -1


def test_distrust_helps_on_a_balanced_network() -> None:
    """Sec. 5.1.2 on a network of two camps that trust inside and distrust
    across, with 5% of the judgments flipped (a stand-in for Epinions, which
    is not bundled): using distrust, one-step or propagated, predicts the
    masked judgments better than trust only, and all three stay well below
    the 50% balanced error of always predicting trust."""
    rng = np.random.default_rng(11)
    n, m = 120, 1200
    camp = rng.integers(2, size=n)
    src, dst = rng.integers(n, size=m), rng.integers(n, size=m)
    keep = src != dst
    pairs = np.unique(np.column_stack([src[keep], dst[keep]]), axis=0)
    w = np.where(camp[pairs[:, 0]] == camp[pairs[:, 1]], 1.0, -1.0)
    w[rng.random(len(w)) < 0.05] *= -1
    g = StaticGraph.from_edges(n, pairs[:, 0], pairs[:, 1], weights=w, directed=True)
    err = {v: simulate(M, g, _params(K=3, trials=300), seed=1, variant=v).scalars["balanced_error_global"]
           for v in (None, "trust-only", "propagated")}
    assert err[None] < err["trust-only"] and err["propagated"] < err["trust-only"]
    assert max(err.values()) < 0.25
