"""Verification of PM-320, the q-model of force propagation (load-propagation rule of engine E1).

Source: Coppersmith, Liu, Majumdar, Narayan, Witten, 'A Model for Force
Fluctuations in Bead Packs', Phys. Rev. E 53, 4673 (1996), read as
arXiv:cond-mat/9511105v1.  Eq. 2.1: w(D + 1, j) = 1 + sum_i q_ij(D) w(D, i),
the N fractions of a site summing to 1.

Three kinds of check:

* exact small cases written here from Eq. 2.1: the equal split, the total
  load, one layer by hand, and an exact recursion for the variance of the
  load at any finite depth on a finite periodic lattice, for every fraction
  law (derived in :func:`exact_variance`);
* closed forms of the source: the load law N^N v^(N - 1) exp(-N v)/(N - 1)!
  of uniform fractions (Eq. 2.24, exact by Sec. II E 1) and the gamma law of
  the power family (Sec. II E 2);
* the fraction laws against their definitions.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from unde import analytic, ensemble, simulate
from unde.engines.e1_layers import FRACTIONS, draw_fractions, lattice_targets, propagate
from unde.engines.rng import seed_state

Floats = NDArray[np.float64]
MODEL = "PM-320"

#: displacements, in lattice coordinates, from a site to the sites it rests on
OFFSETS = {"chain": [(0, 0), (1, 0)], "fcc": [(0, 0), (1, 0), (0, 1)]}


def second_moment(fan: int, fractions: str, r: float = 1.0, q0: float = 0.1, point: float = 0.017,
                  line: float = 0.1635) -> float:
    """<q^2> of one fraction, from the definition of each fraction law."""
    if fractions == "uniform":
        return 2.0 / (fan * (fan + 1))  # Dirichlet(1, ..., 1)
    if fractions == "power":
        return (r + 1.0) / (fan * (fan * r + 1.0))  # Dirichlet(r, ..., r)
    if fractions == "two-value":
        return ((1.0 - (fan - 1) * q0) ** 2 + (fan - 1) * q0 ** 2) / fan
    assert fractions == "three-piece" and fan == 3
    # point: 1 with probability 1/3; line: 0 with probability 1/3, else uniform on [0, 1]
    return point / 3.0 + line * (2.0 / 3.0) / 3.0 + (1.0 - point - line) / 6.0


def exact_variance(lattice: str, width: int, depth: int, s2: float) -> Floats:
    """Exact variance of load / depth at depths 1..``depth`` (index D - 1).

    Derived here from Eq. 2.1.  Let C_D(x) = E[w_D(j) w_D(j + x)] on the
    periodic lattice; E[w_D] = D.  Site i passes the fraction q_ik to the site
    at i + o_k.  The fractions of layer D are independent of the loads of
    layer D, those of different sites are independent with mean 1/N, and for
    one site E[q_k^2] = s2 and, the law being symmetric under exchange of the
    N sites below, E[q_k q_k'] = c2 = (1 - N s2)/(N (N - 1)) for k != k'
    (because the fractions sum to 1).  Then

      C_{D+1}(x) = 1 + 2 D + sum over k, k' of g(k, k', x) C_D(x + o_k - o_k'),

    where g = 1/N^2 unless the two contributions come from the same site
    (x + o_k - o_k' = 0), in which case g = s2 for k = k' and c2 otherwise.
    """
    offs = OFFSETS[lattice]
    fan = len(offs)
    shape = (width, 1) if lattice == "chain" else (width, width)
    c2 = (1.0 - fan * s2) / (fan * (fan - 1))
    corr = np.ones(shape)  # depth 1: every load is 1
    out = [0.0]
    for d in range(1, depth):
        new = np.full(shape, 1.0 + 2.0 * d)
        for (k, a), (kk, b) in itertools.product(enumerate(offs), repeat=2):
            # the term C_D(x + o_k - o_k'), as an array over x
            shift = (b[0] - a[0], b[1] - a[1])
            term = np.roll(corr, shift, axis=(0, 1)) / fan ** 2
            # at x = o_k' - o_k both contributions come from one site
            x = (shift[0] % shape[0], shift[1] % shape[1])
            term[x] = (s2 if k == kk else c2) * corr[0, 0]
            new += term
        corr = new
        out.append(float(corr[0, 0] / (d + 1) ** 2 - 1.0))
    return np.asarray(out)


def _loads(seed: int = 1, **params: Any) -> tuple[Floats, dict[str, Any]]:
    run = simulate(MODEL, params=params, seed=seed)
    assert run.stop_reason == "absorbed"
    return np.asarray(run.node["load"], np.float64), run.scalars


def test_equal_split_loads_every_site_with_its_depth() -> None:
    """Sec. II A of the source: when every site splits its load equally
    (η(q) = δ(q - 1/N)) the load at depth D is exactly D on every site."""
    for lattice, fan, width in (("chain", 2, 37), ("fcc", 3, 9)):
        w, s = _loads(lattice=lattice, width=width, depth=60, fractions="two-value", q0=1.0 / fan)
        assert s["depth"] == 60 and s["sites_below"] == fan
        assert np.allclose(w, 60.0, rtol=0, atol=1e-10)
        assert s["variance"] == pytest.approx(0.0, abs=1e-20)


@pytest.mark.parametrize("fractions", list(FRACTIONS))
def test_total_load_is_sites_times_depth(fractions: str) -> None:
    """Summing Eq. 2.1 over a layer: the fractions of a site sum to 1, so the
    total grows by the number of sites per layer, whatever the fractions."""
    run = simulate(MODEL, params={"lattice": "fcc", "width": 12, "depth": 200, "fractions": fractions}, seed=3)
    assert run.t[0] == 1 and run.t[-1] == 200 and len(run.t) == 200
    assert run.scalars["n_sites"] == 144
    assert run.scalars["total_load"] == pytest.approx(144 * 200, rel=1e-12)
    assert run.scalars["mean_load"] == pytest.approx(200, rel=1e-12)
    assert np.all(run.node["load"] >= 1.0)  # every site carries at least itself
    assert run.node["load_over_mean"] == pytest.approx(run.node["load"] / 200)
    assert run.series["variance of load / mean load"][-1] == pytest.approx(run.scalars["variance"])
    assert run.series["variance of load / mean load"][0] == 0.0


def test_one_layer_matches_hand_calculation() -> None:
    """One application of Eq. 2.1 from given loads.  Chain of three sites with
    loads (1, 2, 4) and two-value fractions q0 = 1/4: site i gives 3/4 of its
    load to one of the sites i, i + 1 and 1/4 to the other, so the new loads
    are one of 8 vectors, each with probability 1/8."""
    targets = lattice_targets("chain", 3)
    assert targets.tolist() == [[0, 1], [1, 2], [2, 0]]
    w = np.array([1.0, 2.0, 4.0])
    possible = {}
    for big in itertools.product((0, 1), repeat=3):  # which of its two sites gets 3/4
        out = [1.0, 1.0, 1.0]
        for i in range(3):
            out[targets[i][big[i]]] += 0.75 * w[i]
            out[targets[i][1 - big[i]]] += 0.25 * w[i]
        possible[tuple(out)] = 0
    assert len(possible) == 8
    rng = seed_state(np.uint64(11))
    below = np.empty(3)
    n = 16_000
    for _ in range(n):
        propagate(w, below, targets, FRACTIONS["two-value"], 1.0, 0.25, 0.0, 0.0, rng)
        possible[tuple(below.tolist())] += 1  # a KeyError here would mean a load outside the 8 vectors
    assert stats.chisquare(list(possible.values())).pvalue > 1e-3
    # the fcc lattice: every site rests on three different sites and carries three
    t = lattice_targets("fcc", 5)
    assert t.shape == (25, 3) and all(len(set(row)) == 3 for row in t.tolist())
    assert np.bincount(t.ravel(), minlength=25).tolist() == [3] * 25
    assert t[7].tolist() == [7, 8, 12] and t[24].tolist() == [24, 20, 4]  # (2,1) and the corner (4,4)


def test_exact_recursion_keeps_the_solution_of_the_source() -> None:
    """A check of the recursion used below against the source (Sec. II E 1):
    with uniform fractions and no weight added, independent loads with second
    moment (N + 1)/N (the gamma law of Eq. 2.24, mean 1) stay so."""
    for fan in (2, 3):
        s2 = second_moment(fan, "uniform")
        c2 = (1.0 - fan * s2) / (fan * (fan - 1))
        same_site = fan * s2 * (fan + 1) / fan + fan * (fan - 1) / fan ** 2  # new C(0)
        assert same_site == pytest.approx((fan + 1) / fan)
        assert c2 * (fan + 1) / fan == pytest.approx(1.0 / fan ** 2)  # C(x) stays 1 where sites share a parent


@pytest.mark.parametrize(("lattice", "width", "depth", "params"), [
    ("chain", 16, 40, {"fractions": "uniform"}),
    ("fcc", 6, 25, {"fractions": "uniform"}),
    ("chain", 16, 40, {"fractions": "two-value", "q0": 0.1}),
    ("fcc", 6, 25, {"fractions": "two-value", "q0": 0.1}),
    ("fcc", 6, 25, {"fractions": "power", "r": 3.0}),
    ("chain", 16, 40, {"fractions": "power", "r": 0.5}),
    ("fcc", 6, 25, {"fractions": "three-piece"}),
    ("fcc", 6, 25, {"fractions": "three-piece", "point": 0.3, "line": 0.5}),
])
def test_variance_matches_exact_recursion_at_finite_depth(lattice: str, width: int, depth: int,
                                                          params: dict[str, Any]) -> None:
    """The variance of load / depth, averaged over 400 runs, against the exact
    recursion of :func:`exact_variance`.  The mean load of a layer is exactly
    its depth, so the variance over the sites of a run is an unbiased estimate;
    its standard error comes from the spread between runs, and the bound is 4
    standard errors."""
    fan = len(OFFSETS[lattice])
    s2 = second_moment(fan, params["fractions"], r=params.get("r", 2.0), q0=params.get("q0", 0.1),
                       point=params.get("point", 0.017), line=params.get("line", 0.1635))
    exact = exact_variance(lattice, width, depth, s2)
    runs = ensemble(MODEL, n=400, seed=21, params={"lattice": lattice, "width": width, "depth": depth, **params})
    got = runs.scalars["variance"]
    err = float(got.std(ddof=1) / math.sqrt(got.size))
    assert abs(float(got.mean()) - exact[-1]) < 4 * err, (float(got.mean()), exact[-1], err)
    assert err < 0.05 * exact[-1]  # the comparison is a sharp one
    # the whole depth profile of one run's series is an average of the same quantity
    one = simulate(MODEL, params={"lattice": lattice, "width": width, "depth": depth, **params}, seed=2)
    assert len(one.series["variance of load / mean load"]) == depth


def test_uniform_fractions_give_the_gamma_law_of_the_source() -> None:
    """Eq. 2.24 of the source, exact for uniform fractions (Sec. II E 1), on
    the lattice and at the depth of its Fig. 7: P(v) = N^N v^(N - 1)
    exp(-N v)/(N - 1)! for N = 3, v = load / depth, and independent sites.
    One run at the model's defaults (16 384 sites, depth 1024); the exact
    recursion puts the variance at this depth 0.9% below its limit 1/3,
    a difference a Kolmogorov-Smirnov test of this size does not resolve."""
    w, s = _loads(seed=1)
    assert s["depth"] == 1024 and s["n_sites"] == 128 * 128 and s["sites_below"] == 3
    v = w / 1024.0
    law = stats.gamma(3, scale=1.0 / 3.0)
    assert analytic.qmodel_load_density(np.array([0.5, 1.0, 2.5]), 3) == pytest.approx(law.pdf([0.5, 1.0, 2.5]))
    assert analytic.qmodel_load_density(0.7, 2) == pytest.approx(4 * 0.7 * math.exp(-1.4))  # P(v) = 4 v exp(-2v)
    assert stats.kstest(v, law.cdf).pvalue > 0.01
    exact = exact_variance("fcc", 128, 1024, second_moment(3, "uniform"))[-1]
    assert 0.0 < 1.0 / 3.0 - exact < 0.01 / 3.0  # measured: 0.33026
    err = float(((v - 1.0) ** 2).std(ddof=1) / math.sqrt(v.size))  # sites taken as independent
    assert abs(s["variance"] - exact) < 4 * err
    assert analytic.qmodel_load_variance(3) == pytest.approx(1.0 / 3.0)
    # share of sites above twice and three times the mean: binomial bounds of 4 standard deviations
    for level, key in ((2.0, "share_above_twice_mean"), (3.0, "share_above_three_times_mean")):
        p = analytic.qmodel_share_above(level, 3)
        assert p == pytest.approx(law.sf(level))
        assert abs(s[key] - p) < 4 * math.sqrt(p * (1 - p) / v.size)
    # neighbouring sites are uncorrelated (the product form of Sec. II E 1)
    grid = v.reshape(128, 128)
    for axis in (0, 1):
        rho = float(np.corrcoef(grid.ravel(), np.roll(grid, 1, axis=axis).ravel())[0, 1])
        assert abs(rho) < 4 / math.sqrt(v.size)


def test_power_fractions_give_the_gamma_law_of_shape_n_r() -> None:
    """Sec. II E 2 of the source: for fractions with density proportional to
    the product of q^(r - 1) the transform of the load law is
    (1 + s/(N r))^(-N r), a gamma law of shape N r and mean 1.  The preprint
    also writes this family as f(q) = q^r with a density proportional to
    v^(r + N - 1) exp(-N r v); read as shape N (r + 1) or as shape r + N that
    does not hold, which the last lines show."""
    for r in (2.0, 3.0):
        w, s = _loads(seed=4, fractions="power", r=r)
        v = w / 1024.0
        assert stats.kstest(v, stats.gamma(3 * r, scale=1 / (3 * r)).cdf).pvalue > 0.01
        assert analytic.qmodel_load_variance(3, r) == pytest.approx(1 / (3 * r))
        # the variance against the exact recursion at this depth, within 4 standard errors
        # (sites taken as independent), and the recursion within 2% of the limit 1/(N r)
        exact = exact_variance("fcc", 128, 1024, second_moment(3, "power", r=r))[-1]
        err = float(((v - 1.0) ** 2).std(ddof=1) / math.sqrt(v.size))
        assert abs(s["variance"] - exact) < 4 * err
        assert abs(exact - 1 / (3 * r)) < 0.02 / (3 * r)
        for shape in (3 * (r + 1), r + 3):  # the other readings of the preprint's text
            assert stats.kstest(v, stats.gamma(shape, scale=1 / shape).cdf).pvalue < 1e-6


def test_critical_case_has_whole_loads_and_the_exact_unloaded_share() -> None:
    """Sec. II B of the source: with fractions 0 and 1 every site passes its
    whole load to one site below.  Loads are then whole numbers, and a site
    carries only its own weight exactly when none of the N sites resting on it
    chooses it: probability ((N - 1)/N)^N, at every depth below the top.  The
    bound is 4 binomial standard deviations (the indicator is negatively
    correlated between sites that share a parent, so this is not too tight)."""
    for lattice, width, fan in (("chain", 20_000, 2), ("fcc", 128, 3)):
        w, s = _loads(seed=6, lattice=lattice, width=width, depth=300, fractions="two-value", q0=0.0)
        assert np.array_equal(w, np.round(w)) and w.min() == 1.0
        assert w.sum() == w.size * 300
        p = analytic.qmodel_unloaded_share(fan)
        assert p == pytest.approx({2: 0.25, 3: 8 / 27}[fan])
        assert abs(float(np.mean(w == 1.0)) - p) < 4 * math.sqrt(p * (1 - p) / w.size)
        # a broad distribution: the largest load is far above the mean (with uniform fractions
        # the largest of as many sites is below 6 times the mean)
        assert s["largest_over_mean"] > 12


def test_fraction_laws_match_their_definitions() -> None:
    """The N fractions of a site against the definitions in Sec. II A, II C 1,
    II D 1 and III of the source, on 40 000 draws each."""
    n = 40_000

    def draws(fan: int, mode: str, r: float = 1.0, q0: float = 0.0, point: float = 0.0,
              line: float = 0.0) -> Floats:
        rng = seed_state(np.uint64(13))
        out = np.empty((n, fan))
        for row in out:
            draw_fractions(row, FRACTIONS[mode], r, q0, point, line, rng)
        assert np.allclose(out.sum(axis=1), 1.0, atol=1e-12) and out.min() >= 0.0
        return out

    # uniform: one fraction has density (N - 1)(1 - q)^(N - 2) (Appendix A), a Beta(1, N - 1) law
    for fan in (2, 3):
        q = draws(fan, "uniform")
        for k in range(fan):
            assert stats.kstest(q[:, k], stats.beta(1, fan - 1).cdf).pvalue > 1e-3
    # power: Dirichlet(r, ..., r), one fraction Beta(r, (N - 1) r)
    q = draws(3, "power", r=2.5)
    for k in range(3):
        assert stats.kstest(q[:, k], stats.beta(2.5, 5.0).cdf).pvalue > 1e-3
    # two-value (Eq. 2.7): one fraction 1 - (N - 1) q0, the others q0, each place equally often
    q = draws(3, "two-value", q0=0.1)
    assert set(np.round(q.ravel(), 12)) == {0.1, 0.8}
    assert np.all(np.sum(np.isclose(q, 0.8), axis=1) == 1)
    assert stats.chisquare(np.sum(np.isclose(q, 0.8), axis=0)).pvalue > 1e-3
    # three-piece (Sec. III): point with probability p, line with probability l, else uniform
    p, line = 0.2, 0.3
    q = draws(3, "three-piece", point=p, line=line)
    is_point = np.any(q == 1.0, axis=1)
    is_line = (np.sum(q == 0.0, axis=1) == 1)
    for got, want in ((is_point.mean(), p), (is_line.mean(), line)):
        assert abs(float(got) - want) < 4 * math.sqrt(want * (1 - want) / n)
    two = np.sort(q[is_line], axis=1)[:, 1:]  # the two fractions that share: (u, 1 - u), u uniform
    assert stats.kstest(two[:, 0], stats.uniform(0, 0.5).cdf).pvalue > 1e-3
    assert stats.chisquare(np.sum(q[is_line] == 0.0, axis=0)).pvalue > 1e-3
    rest = q[~is_point & ~is_line]
    assert stats.kstest(rest[:, 0], stats.beta(1, 2).cdf).pvalue > 1e-3
    assert second_moment(3, "three-piece", point=p, line=line) == pytest.approx(float((q ** 2).mean()), rel=0.02)
