"""Verification of PM-384 Synergistic contagion (synergy-sir rule of engine
E1).

Source: Pérez-Reche, Ludlam, Taraskin, Gilligan, 'Synergy in spreading
processes: from exploitative to explorative foraging strategies', Phys. Rev.
Lett. 106, 218701 (2011), read as arXiv:1106.0848v1.  SIR with a fixed
infectious period tau = 1 and pair rates lambda_dr = max(0, alpha + beta_dr):
r-synergy beta (n_r - 1), d-synergy beta n_d (Eq. 1); transmissibility
T = 1 - exp(-integral of lambda_dr over the infectious period) (Eq. E3).
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, ensemble, simulate
from unde.substrates import lattice
from unde.substrates.static import StaticGraph


def _star(m: int) -> StaticGraph:
    """Centre 0 linked to leaves 1..m."""
    return StaticGraph.from_edges(m + 1, [0] * m, list(range(1, m + 1)))


def _share(e: object, node_count: int) -> float:
    return float(np.mean(e.scalars["ever_infected"] == node_count))  # type: ignore[attr-defined]


def test_without_synergy_each_pair_transmits_with_one_minus_exp() -> None:
    """beta = 0 is the plain SIR model: each pair transmits with T = 1 - e^(-alpha
    tau) (Appendix E), independently, so the outbreak is the bond-percolation
    cluster of the first host.  Checked on a star (the centre infects exactly
    j of m leaves with binomial probability) and on a 21 x 21 lattice against
    bond percolation drawn directly."""
    m, n = 4, 20_000
    for variant in (None, "donor"):
        for alpha, tau in ((0.5, 1.0), (0.3, 2.0)):
            e = ensemble("PM-384", _star(m), n=n, seed=1, initial=[0], variant=variant,
                         params={"alpha": alpha, "beta": 0.0, "tau": tau})
            t = analytic.synergy_transmissibility(alpha, 0.0, 0, tau)
            got = np.bincount(e.scalars["ever_infected"] - 1, minlength=m + 1) / n
            for j in range(m + 1):
                p = math.comb(m, j) * t ** j * (1 - t) ** (m - j)
                assert abs(got[j] - p) < 5 * math.sqrt(p * (1 - p) / n) + 1e-9, (variant, alpha, j)
    side = 21
    g = lattice((side, side), periodic=False)
    c = (side // 2) * side + side // 2
    alpha = 0.6
    t = 1 - math.exp(-alpha)
    e = ensemble("PM-384", g, n=3000, seed=2, initial=[c], params={"alpha": alpha, "beta": 0.0})
    sim = e.scalars["ever_infected"].astype(float)
    rng = np.random.default_rng(0)
    src = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    keep = src < g.indices
    a, b = src[keep], g.indices[keep]
    sizes = []
    for _ in range(3000):
        bond = rng.random(a.size) < t
        nb: list[list[int]] = [[] for _ in range(g.n_nodes)]
        for u, v in zip(a[bond], b[bond], strict=True):
            nb[u].append(int(v))
            nb[v].append(int(u))
        seen, todo = {c}, [c]
        while todo:
            u = todo.pop()
            for v in nb[u]:
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        sizes.append(len(seen))
    perc = np.asarray(sizes, float)
    se = math.sqrt(sim.var() / sim.size + perc.var() / perc.size)
    assert abs(sim.mean() - perc.mean()) < 5 * se
    assert abs(np.mean(sim == 1) - math.exp(-4 * alpha)) < 5 * math.sqrt(math.exp(-4 * alpha) / 3000)


def test_recipient_synergy_rate_scales_with_attackers() -> None:
    """m infected leaves attack the centre together for the whole period tau, so
    n_r = m and the centre is infected with probability
    1 - exp(-tau m max(0, alpha + beta (m - 1))) (Eq. 1, E3)."""
    n = 20_000
    for m in (1, 2, 3):
        for alpha, beta in ((0.3, 0.4), (0.8, -0.3), (0.5, -1.0)):
            e = ensemble("PM-384", _star(m), n=n, seed=10 * m, initial=list(range(1, m + 1)),
                         params={"alpha": alpha, "beta": beta})
            lam = max(0.0, alpha + beta * (m - 1))
            p = 1 - math.exp(-m * lam)
            got = _share(e, m + 1)
            assert abs(got - p) < 5 * math.sqrt(p * (1 - p) / n) + 1e-9, (m, alpha, beta, got, p)


def test_donor_synergy_rate_scales_with_infected_neighbours_of_the_donor() -> None:
    """Donor 0 is the centre of a star and starts infected; every leaf it infects
    stays infected beyond 0's period and is joined to 0 by that transmission,
    so after j hits 0 infects each remaining leaf at rate alpha + beta j
    (Eq. 1, d-synergy).  With beta = -alpha it stops after its first hit; with
    beta > 0 the number of hits by tau follows the pure-birth master equation."""
    k, n = 3, 20_000
    g = _star(k + 1)
    alpha = 0.7
    # beta = -alpha: once 0 has infected anyone its rate drops to 0, so node 1 is
    # infected exactly when it is the first of the k + 1 leaves to be hit before tau
    e = ensemble("PM-384", g, n=n, seed=3, initial=[0], variant="donor",
                 params={"alpha": alpha, "beta": -alpha})
    p_any = 1 - math.exp(-(k + 1) * alpha)
    assert np.all(e.scalars["ever_infected"] <= 2)
    assert abs(float(np.mean(e.scalars["ever_infected"] == 2)) - p_any) < 5 * math.sqrt(p_any / n)
    # beta > 0: the rate grows with every leaf infected, so more leaves are hit
    # than with independent transmissions
    plain = ensemble("PM-384", g, n=n, seed=4, initial=[0], variant="donor",
                     params={"alpha": alpha, "beta": 0.0})
    helped = ensemble("PM-384", g, n=n, seed=4, initial=[0], variant="donor",
                      params={"alpha": alpha, "beta": 1.0})
    assert helped.scalars["ever_infected"].mean() > plain.scalars["ever_infected"].mean() + 0.2
    # exact: the leaves are hit at total rate sum over remaining leaves of
    # (alpha + beta j), j hits so far; mean number by tau from the master equation
    from scipy.linalg import expm

    beta = 1.0
    q = np.zeros((k + 2, k + 2))
    for j in range(k + 1):
        rate = (k + 1 - j) * (alpha + beta * j)
        q[j, j] -= rate
        q[j, j + 1] += rate
    dist = expm(q)[0]
    mean = float(np.dot(dist, np.arange(k + 2)))
    got = helped.scalars["ever_infected"] - 1.0
    assert abs(got.mean() - mean) < 5 * got.std() / math.sqrt(n)


def test_strong_interfering_donor_synergy_gives_self_avoiding_walks() -> None:
    """Fig. 4(b): with d-synergy and alpha <= -beta a donor stops transmitting as
    soon as it has passed infection on, until its partner is removed; each host
    then infects at most one other, at most two hosts are infected at once,
    and the infected hosts form a growing self-avoiding walk."""
    side = 31
    g = lattice((side, side), periodic=False)
    c = (side // 2) * side + side // 2
    lengths = []
    for seed in range(40):
        r = simulate("PM-384", g, initial=[c], seed=seed, variant="donor",
                     params={"alpha": 1.5, "beta": -2.0})
        assert r.series["I"].max() <= 2
        donor = r.node["donor"]
        hit = np.flatnonzero(~np.isnan(r.node["infection_time"]))
        assert np.all(np.bincount(donor[donor >= 0], minlength=g.n_nodes) <= 1)
        order = hit[np.argsort(r.node["infection_time"][hit])]
        assert order[0] == c and np.all(donor[order[1:]] == order[:-1])
        lengths.append(hit.size)
    assert max(lengths) > 5
    # with alpha above -beta the donor keeps transmitting: branching appears
    r = simulate("PM-384", g, initial=[c], seed=1, variant="donor", params={"alpha": 3.0, "beta": -2.0})
    donor = r.node["donor"]
    assert np.bincount(donor[donor >= 0]).max() >= 2


def _invades(g: StaticGraph, side: int, start: int, params: dict[str, float], variant: str | None,
             n: int) -> float:
    hit = 0
    for seed in range(n):
        r = simulate("PM-384", g, initial=[start], seed=seed, params=params, variant=variant)
        inf = np.flatnonzero(~np.isnan(r.node["infection_time"]))
        i, j = inf // side, inf % side
        hit += int(i.min() == 0 and i.max() == side - 1 and j.min() == 0 and j.max() == side - 1)
    return hit / n


def test_invasion_on_the_square_lattice_follows_the_phase_diagram() -> None:
    """Fig. 2 and Appendix A: invasion (reaching all four edges of an L x L
    lattice from the centre) becomes more likely as beta rises, for both kinds
    of synergy; and Fig. 3(a): d-synergy with beta = 5, alpha = 0.18 invades
    about half the time on L = 31 (see REGISTRY_ISSUES 26.B.7 for the other
    panels)."""
    side = 31
    g = lattice((side, side), periodic=False)
    c = (side // 2) * side + side // 2
    n = 150
    for variant in (None, "donor"):
        p = [_invades(g, side, c, {"alpha": 0.6, "beta": b}, variant, n) for b in (-0.5, 0.0, 0.5)]
        assert p[0] < p[1] < p[2], (variant, p)
    half = _invades(g, side, c, {"alpha": 0.18, "beta": 5.0}, "donor", 300)
    assert abs(half - 0.5) < 0.1


def test_simple_model_thresholds_of_appendix_f() -> None:
    """Appendix F: alpha_c(0) = ln 2 on the square lattice (T_c = 1/2); for small
    beta, d-synergy alpha_c = ln 2 - 12 beta / 7 (Eq. F9); for very negative
    beta, alpha_c = ln(6/5) - 2 beta (Eq. F10); p_n = 3/7, 3/7, 1/7; for
    r-synergy, alpha_c(inf) = ln(q0 / (1 - T_c)) (Eq. F15)."""
    assert abs(analytic.synergy_threshold_donor(0.0) - math.log(2)) < 1e-10
    assert np.allclose(analytic.synergy_donor_weights(0.5), (3 / 7, 3 / 7, 1 / 7))
    h = 1e-5
    slope = (analytic.synergy_threshold_donor(h) - analytic.synergy_threshold_donor(-h)) / (2 * h)
    assert abs(slope + 12 / 7) < 1e-5
    for beta in (-10.0, -20.0):
        assert abs(analytic.synergy_threshold_donor(beta) - (math.log(6 / 5) - 2 * beta)) < 1e-3
    assert analytic.synergy_threshold_donor(1.0) == 0.0
    t = 0.1
    assert abs(analytic.synergy_threshold_recipient(0.0, t) - math.log(2)) < 1e-10
    assert abs(analytic.synergy_threshold_recipient(200.0, t) - math.log((1 - t) ** 3 / 0.5)) < 1e-9
    a = [analytic.synergy_threshold_recipient(b, t) for b in (-1.0, 0.0, 1.0)]
    assert a[0] > a[1] > a[2]
