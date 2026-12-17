"""Verification of PM-415 Target-centred gossip (target-gossip rule of
engine E1).

Source: Lind, da Silva, Andrade, Herrmann, 'Spreading gossip in social
networks', Phys. Rev. E 76, 036117 (2007), read as arXiv:0705.3224v1.  The
gossip about a victim starts at an originator (a neighbour of the victim)
and passes only to nodes linked to both the spreader and the victim; f =
n_f / k and tau is the time to reach them.  Sec. IV adds a probability q,
with repeated attempts or a single one.
"""

from __future__ import annotations

import collections

import numpy as np

from unde import analytic, ensemble, simulate
from unde.substrates import barabasi_albert
from unde.substrates.static import StaticGraph


def _apollonian(n: int) -> StaticGraph:
    size, src, dst, _ = analytic.apollonian_network(n)
    return StaticGraph.from_edges(size, src, dst)


def test_certain_gossip_is_a_search_inside_the_neighbourhood() -> None:
    """With q = 1 the gossip is a burning (breadth-first search) from the
    originator through links between the victim's neighbours (Sec. I): every
    node's time is its distance from the originator inside the
    neighbourhood, and n_f and tau follow."""
    g = barabasi_albert(400, 4, seed=2)
    rng = np.random.default_rng(0)
    for v in rng.choice(g.n_nodes, 30, replace=False):
        nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
        o = int(nb[rng.integers(nb.size)])
        r = simulate("PM-415", g, initial=[int(v), o], seed=1)
        nf, tau = analytic.gossip_exact(g, int(v), o)
        assert r.scalars["informed"] == nf and r.scalars["spreading_time"] == tau
        assert r.scalars["degree"] == nb.size == r.scalars["neighbourhood_size"]
        assert abs(r.scalars["spread_factor"] - nf / nb.size) < 1e-12
        told = r.node["time_told"]
        assert np.all(told[~np.isin(np.arange(g.n_nodes), nb)] == -1)
        assert told[o] == 0 and told.max() == tau and r.stop_reason == "absorbed"
    # a random victim has at least one neighbour, and the originator is one of them
    r = simulate("PM-415", g, seed=5)
    v, o = r.scalars["victim"], r.scalars["originator"]
    assert o in g.indices[g.indptr[v]:g.indptr[v + 1]]


def test_apollonian_network_gives_f_one_and_tau_growing_with_log_k() -> None:
    """Sec. II: N_n = (3^(n+1) + 5) / 2 nodes, L_n = 3 (3^(n+1) + 1) / 2 links,
    3^(n-j) nodes of degree 3 2^j (j = 0..n); f = 1 for every node, and
    tau = A + B log k with A = -0.28, B = 1.1 for n = 8 (Fig. 4c).  The three
    first nodes have degree 2^(n+1) + 1 (see REGISTRY_ISSUES 26.B.6)."""
    for n in range(0, 7):
        size, links = analytic.apollonian_counts(n)
        g = _apollonian(n)
        assert (g.n_nodes, g.n_edges) == (size, links)
    n = 8
    g = _apollonian(n)
    deg = g.out_degree
    count = collections.Counter(deg.tolist())
    for j in range(n + 1):
        assert count[3 * 2 ** j] == 3 ** (n - j)
    assert count[2 ** (n + 1) + 1] == 3
    rng = np.random.default_rng(1)
    taus = collections.defaultdict(list)
    for v in range(g.n_nodes):
        nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
        o = int(nb[rng.integers(nb.size)])
        nf, tau = analytic.gossip_exact(g, v, o)
        assert nf == nb.size
        taus[int(deg[v])].append(tau)
    k = np.array(sorted(taus))
    t = np.array([np.mean(taus[x]) for x in k])
    assert np.all(np.diff(t) >= 0)
    b, a = np.polyfit(np.log(k), t, 1)
    assert abs(a + 0.28) < 0.2 and abs(b - 1.1) < 0.25, (a, b)
    # the engine agrees with the search on the largest hubs
    for v in np.argsort(deg)[-4:]:
        nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
        r = simulate("PM-415", g, initial=[int(v), int(nb[0])], seed=3)
        assert r.scalars["spread_factor"] == 1.0
        assert r.scalars["spreading_time"] == analytic.gossip_exact(g, int(v), int(nb[0]))[1]


def _chain(m: int) -> StaticGraph:
    """Victim 0 linked to nodes 1..m+1, which form a chain 1 - 2 - ... - m+1."""
    src = [0] * (m + 1) + list(range(1, m + 1))
    dst = list(range(1, m + 2)) + list(range(2, m + 2))
    return StaticGraph.from_edges(m + 2, src, dst)


def test_repeated_attempts_take_tau_over_q() -> None:
    """Sec. IV, first way: the same f as for q = 1, after tau' = tau / q; on a
    chain from its end this is exact in the mean (m geometric waits)."""
    m = 5
    g = _chain(m)
    n = 4000
    for q in (0.3, 0.6):
        e = ensemble("PM-415", g, n=n, seed=int(q * 10), initial=[0, 1], params={"q": q})
        assert np.all(e.scalars["spread_factor"] == 1.0)
        tau = e.scalars["spreading_time"].astype(float)
        sd = np.sqrt(m * (1 - q)) / q
        assert abs(tau.mean() - analytic.gossip_chain_time(q, m)) < 5 * sd / np.sqrt(n)
    e0 = ensemble("PM-415", g, n=5, seed=1, initial=[0, 1], params={"q": 0.0})
    assert np.all(e0.scalars["informed"] == 1) and np.all(e0.scalars["spreading_time"] == 0)


def test_single_attempt_reaches_the_mean_of_section_iv() -> None:
    """Sec. IV, second way: a node tries only once, at the step after it heard
    it, so on the chain the gossip goes j links with probability q^j."""
    m = 4
    g = _chain(m)
    n = 6000
    for q in (0.25, 0.5, 0.75):
        e = ensemble("PM-415", g, n=n, seed=7, initial=[0, 1], params={"q": q},
                     variant="single-attempt")
        nf = e.scalars["informed"].astype(float)
        assert abs(nf.mean() - analytic.gossip_chain_informed(q, m)) < 5 * nf.std() / np.sqrt(n) + 1e-9
        # the time is the number of links the gossip went
        assert np.all(e.scalars["spreading_time"] == nf - 1)
    # on an Apollonian network f can now stay below 1 (Fig. 16), but not with q = 1
    g = _apollonian(4)
    full = ensemble("PM-415", g, n=50, seed=2, variant="single-attempt")
    assert np.all(full.scalars["spread_factor"] == 1.0)
    part = ensemble("PM-415", g, n=200, seed=2, params={"q": 0.5}, variant="single-attempt")
    assert part.scalars["spread_factor"].mean() < 0.9


def test_second_neighbours_reach_further() -> None:
    """Sec. III: the gossip may also pass among second neighbours of the victim;
    with q = 1 it is the same search inside the larger neighbourhood, and
    reaches at least as many of the first neighbours."""
    g = barabasi_albert(500, 3, seed=4)
    rng = np.random.default_rng(3)
    for v in rng.choice(g.n_nodes, 20, replace=False):
        nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
        o = int(nb[0])
        r2 = simulate("PM-415", g, initial=[int(v), o], seed=1, variant="second-neighbours")
        nf, tau = analytic.gossip_exact(g, int(v), o, reach=2)
        assert (r2.scalars["informed"], r2.scalars["spreading_time"]) == (nf, tau)
        inside = r2.node["in_neighbourhood"].astype(bool)
        assert inside.sum() == r2.scalars["neighbourhood_size"] and not inside[v]
        r1 = simulate("PM-415", g, initial=[int(v), o], seed=1)
        first = np.isin(np.arange(g.n_nodes), nb)
        assert np.sum((r2.node["time_told"] >= 0) & first) >= r1.scalars["informed"]
