"""Verification of the production-network shock model (PM-140).

Source: Acemoglu, Carvalho, Ozdaglar, Tahbaz-Salehi, 'The Network Origins of
Aggregate Fluctuations' (working paper of October 2011; Econometrica 80, 1977
(2012)).  Checks: the competitive equilibrium of a small economy built
directly from unit costs and market clearing (the influence vector is the
effect of the shocks on real value added, and the sales shares); the closed
forms of the source's Examples 1 and 2; balanced economies and the source's
number 0.058 / sqrt(2295); the steps of a run against matrix powers; the lower
bound of the proof of Theorem 2; and the distribution of aggregate output
over many draws of the shocks (Theorem 1).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import unde
import unde.analytic as an
from unde.substrates.static import StaticGraph


def _economy(n: int, seed: int, density: float = 0.5) -> np.ndarray:
    """A random matrix of input shares W (rows sum to one), with own use."""
    rng = np.random.default_rng(seed)
    w = np.where(rng.random((n, n)) < density, rng.uniform(0.1, 1.0, (n, n)), 0.0)
    w[np.arange(n), (np.arange(n) + 1) % n] += 0.2  # every sector has a supplier other than itself
    out: np.ndarray = w / w.sum(axis=1, keepdims=True)
    return out


def _graph(w: np.ndarray, rescale: np.ndarray | None = None) -> tuple[StaticGraph, np.ndarray]:
    """The supply network of W (link supplier -> customer) and the own shares.
    ``rescale`` multiplies the purchases of every customer by a number, which
    must not matter: only shares enter the model."""
    flows = w.T.copy()  # flows[i, j] = w_ji: i supplies j
    np.fill_diagonal(flows, 0.0)
    if rescale is not None:
        flows = flows * rescale[None, :]
    return StaticGraph.from_scipy(flows, directed=True, weighted=True), np.diag(w).copy()


def _equilibrium(w: np.ndarray, alpha: float, eps: np.ndarray) -> dict[str, np.ndarray]:
    """The competitive equilibrium of the economy of the source's Sec. 2 with
    the wage as numeraire, from textbook facts only: a Cobb-Douglas sector
    prices at unit cost, spends the fraction alpha of its sales on labour and
    (1 - alpha) w_ij on good j, and the household spends 1/n of its income on
    each good."""
    n = w.shape[0]
    wage = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = np.where(w > 0, w * np.log((1 - alpha) * w), 0.0).sum(axis=1)
    # log p_i - (1 - alpha) sum_j w_ij log p_j = -alpha eps_i + alpha log(wage / alpha) - (1 - alpha) entropy_i
    log_p = np.linalg.solve(np.eye(n) - (1 - alpha) * w,
                            -alpha * eps + alpha * np.log(wage / alpha) - (1 - alpha) * entropy)
    p = np.exp(log_p)
    sales = np.linalg.solve(np.eye(n) - (1 - alpha) * w.T, np.full(n, wage / n))
    output = sales / p
    labour = alpha * sales / wage
    inputs = (1 - alpha) * w * sales[:, None] / p[None, :]  # inputs[i, j]: good j used by sector i
    consumption = wage / (n * p)
    return {"p": p, "sales": sales, "output": output, "labour": labour, "inputs": inputs,
            "consumption": consumption}


@pytest.mark.parametrize(("n", "alpha", "seed"), [(5, 0.45, 1), (8, 0.2, 2), (6, 0.8, 3)])
def test_influence_vector_is_the_effect_of_shocks_on_real_value_added(n: int, alpha: float, seed: int) -> None:
    """Eqs. 3 to 5 on a small economy with own use and unequal shares.  The
    equilibrium is first shown to be one (every production function holds,
    labour and goods markets clear); then log real value added (the utility of
    the household, Eq. 1) moves by exactly v' eps, and the sales shares are v."""
    w = _economy(n, seed)
    rng = np.random.default_rng(100 + seed)
    eps = rng.normal(0.0, 0.3, n)
    graph, own = _graph(w, rescale=rng.uniform(0.5, 20.0, n))
    r = unde.simulate("PM-140", graph, {"alpha": alpha, "own_share": own.tolist()}, seed=seed)
    v = r.node["influence"]
    assert r.stop_reason == "absorbed" and r.scalars["series_gap"] < 1e-12

    shocked, calm = _equilibrium(w, alpha, eps), _equilibrium(w, alpha, np.zeros(n))
    for eq, shock in ((shocked, eps), (calm, np.zeros(n))):
        with np.errstate(divide="ignore", invalid="ignore"):
            powers = np.where(w > 0, (1 - alpha) * w * np.log(eq["inputs"]), 0.0).sum(axis=1)
        produced = np.exp(alpha * shock + alpha * np.log(eq["labour"]) + powers)
        assert np.allclose(produced, eq["output"], rtol=1e-10)  # Eq. 2
        assert np.isclose(eq["labour"].sum(), 1.0, rtol=1e-12)
        assert np.allclose(eq["consumption"] + eq["inputs"].sum(axis=0), eq["output"], rtol=1e-10)
    log_gdp = np.mean(np.log(shocked["consumption"])) - np.mean(np.log(calm["consumption"]))
    assert np.isclose(log_gdp, float(v @ eps), rtol=1e-10, atol=1e-13)  # Eq. 3
    assert np.allclose(shocked["sales"] / shocked["sales"].sum(), v, rtol=1e-10)  # Eq. 5
    assert np.isclose(v.sum(), 1.0, rtol=1e-12)
    assert np.allclose(v, an.production_influence_vector(w, alpha), rtol=1e-11)
    # the run reports y for its own draw of the shocks
    assert np.isclose(r.scalars["aggregate_output"], float(v @ r.node["shock"]), rtol=1e-12, atol=1e-15)
    assert np.allclose(r.node["contribution"], v * r.node["shock"], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("alpha", [0.45, 0.1, 0.9])
def test_star_economy_of_example_1(alpha: float) -> None:
    """Example 1 (continued), Secs. 3.1 and 3.3: with sector 1 the only
    supplier, v = (alpha / n) 1 + (1 - alpha) e_1, so ||v||_2 stays above
    1 - alpha however large n is, and the coefficient of variation of the
    degrees is sqrt(n) (the source: Theta(sqrt(n)))."""
    for n in (2, 10, 100, 1000):
        g = StaticGraph.from_edges(n, [0] * (n - 1), list(range(1, n)), directed=True)
        r = unde.simulate("PM-140", g, {"alpha": alpha})
        v = r.node["influence"]
        assert np.allclose(v, an.production_star_influence(n, alpha), rtol=1e-12)
        expected = np.sqrt((1 - alpha + alpha / n) ** 2 + (n - 1) * (alpha / n) ** 2)
        assert np.isclose(r.scalars["influence_norm"], expected, rtol=1e-12)
        assert r.scalars["influence_norm"] > 1 - alpha
        assert np.isclose(r.scalars["degree_variation"], np.sqrt(n), rtol=1e-12)
        assert np.allclose(r.node["degree"], [n] + [0] * (n - 1))
        assert r.scalars["most_influential_sector"] == 0


def _example_2(d: int, d_tilde: int, shared: bool) -> tuple[StaticGraph, int]:
    """The economies of Fig. 4: sector 1 (node 0) of degree d and d - 1
    sectors of degree d_tilde (nodes 1 .. d - 1), the rest of degree 0.
    ``shared``: the high-degree sectors all buy from sector 1 (Fig. 4a);
    otherwise every high-degree sector uses its own product and sector 1
    supplies d - 1 of the remaining sectors (Fig. 4b).  n = (d - 1) d_tilde + d."""
    n = (d - 1) * d_tilde + d
    src: list[int] = []
    dst: list[int] = []
    leaf = d
    if shared:
        src += [0] * (d - 1)
        dst += list(range(1, d))
        per_hub = d_tilde
    else:
        src += [0] * (d - 1)
        dst += list(range(leaf, leaf + d - 1))
        leaf += d - 1
        per_hub = d_tilde - 1
    for hub in range(1, d):
        src += [hub] * per_hub
        dst += list(range(leaf, leaf + per_hub))
        leaf += per_hub
    assert leaf == n
    return StaticGraph.from_edges(n, src, dst, directed=True), n


@pytest.mark.parametrize(("d", "d_tilde"), [(4, 3), (10, 10), (32, 31)])
def test_two_economies_of_example_2_with_equal_degrees(d: int, d_tilde: int) -> None:
    """Example 2, Sec. 3.4: the two economies have the same degree sequence,
    the influence vectors printed in the source, and second-order
    interconnectivity coefficients (d - 1)(d - 2) d_tilde^2 (the source:
    Theta(n^2)) and 0."""
    alpha = 0.45
    ga, n = _example_2(d, d_tilde, shared=True)
    gb, n_b = _example_2(d, d_tilde, shared=False)
    assert n == n_b
    ra, rb = unde.simulate("PM-140", ga, {"alpha": alpha}), unde.simulate("PM-140", gb, {"alpha": alpha})
    degrees = [d] + [d_tilde] * (d - 1) + [0] * (n - d)
    assert np.allclose(ra.node["degree"], degrees) and np.allclose(rb.node["degree"], degrees)
    assert np.isclose(ra.scalars["degree_variation"], rb.scalars["degree_variation"], rtol=1e-12)

    va = np.full(n, alpha / n)
    va[1:d] = alpha / n + alpha * (1 - alpha) * d_tilde / n
    va[0] = 1 / n + va[1] * (1 - alpha) * (d - 1) / alpha
    vb = np.full(n, alpha / n)
    vb[1:d] = 1 / n + (1 - alpha) * (d_tilde - 1) / n
    vb[0] = 1 / n + (1 - alpha) * (d - 1) / n
    assert np.allclose(ra.node["influence"], va, rtol=1e-11)
    assert np.allclose(rb.node["influence"], vb, rtol=1e-11)

    assert np.isclose(ra.scalars["second_order_interconnectivity"], (d - 1) * (d - 2) * d_tilde**2, rtol=1e-12)
    assert rb.scalars["second_order_interconnectivity"] == 0.0
    # the economy whose high-degree sectors share a supplier is the more volatile one
    assert ra.scalars["influence_norm"] > rb.scalars["influence_norm"]
    assert ra.scalars["influence_norm"] > (1 - alpha) ** 2  # sector 1 alone: v_1 > (1 - alpha)^2
    if n <= 100:
        for g, r in ((ga, ra), (gb, rb)):
            w = np.asarray(g.to_scipy().todense()).T
            w[np.arange(n), np.arange(n)] = (w.sum(axis=1) == 0).astype(float)
            assert np.isclose(r.scalars["second_order_interconnectivity"],
                              an.production_second_order_interconnectivity(w), rtol=1e-12)
            assert np.allclose(r.node["second_order_degree"], an.production_degrees(w)[1], rtol=1e-12)


def test_balanced_economies_diversify_at_rate_root_n() -> None:
    """Sec. 3.5 and Fig. 5: when every sector has degree 1 the influence
    vector is 1/n and aggregate volatility is sigma / sqrt(n), whatever alpha
    and however sparse or cyclical the network (ring, complete network, a
    regular random network).  Sec. 4: 'with a sectoral volatility of 0.06
    ... approximately around 0.058 / sqrt(2295) = 0.001'."""
    for g in (unde.graphs.ring(50), unde.graphs.complete(50), unde.graphs.random_regular(50, 4, seed=2)):
        for alpha in (0.2, 0.45, 0.9):
            r = unde.simulate("PM-140", g, {"alpha": alpha, "sigma": 0.1})
            assert np.allclose(r.node["influence"], 1 / 50, rtol=1e-11)
            assert np.allclose(r.node["degree"], 1.0) and np.allclose(r.node["second_order_degree"], 1.0)
            assert np.isclose(r.scalars["aggregate_volatility"], 0.1 / np.sqrt(50), rtol=1e-11)
            assert np.isclose(r.scalars["amplification"], 1.0, rtol=1e-11)
            assert r.scalars["degree_variation"] < 1e-12
    r = unde.simulate("PM-140", unde.graphs.ring(2295))  # sigma = 0.058 by default
    assert round(r.scalars["aggregate_volatility"], 3) == 0.001
    assert np.isclose(r.scalars["aggregate_volatility"], 0.058 / np.sqrt(2295), rtol=1e-10)


def test_steps_add_one_order_of_interconnection_each() -> None:
    """Eq. 15: v' = (alpha / n) 1' sum_k [(1 - alpha) W]^k.  After k steps the
    summed vector is the series up to order k (by matrix powers); the first
    step holds the degrees, (alpha / n)(1 + (1 - alpha) d_i); every term sums
    to alpha (1 - alpha)^k."""
    n, alpha = 7, 0.3
    w = _economy(n, 5)
    graph, own = _graph(w)
    d, _ = an.production_degrees(w)
    power = (1 - alpha) * w
    partial = np.full(n, alpha / n)  # order 0, the state before the first step (a run takes at least one)
    for k in range(1, 7):
        partial = partial + (alpha / n) * (np.ones(n) @ power)
        power = power @ ((1 - alpha) * w)
        r = unde.simulate("PM-140", graph, {"alpha": alpha, "own_share": own.tolist()}, max_steps=k, seed=3)
        assert r.stop_reason == ("step-limit")
        assert np.allclose(r.node["influence_summed"], partial, rtol=1e-12)
        assert np.isclose(partial.sum(), 1 - (1 - alpha) ** (k + 1), rtol=1e-12)
        if k == 1:
            assert np.allclose(partial, (alpha / n) * (1 + (1 - alpha) * d), rtol=1e-12)
        # the exact values do not depend on how far the series was taken
        assert np.allclose(r.node["influence"], an.production_influence_vector(w, alpha), rtol=1e-11)
    full = unde.simulate("PM-140", graph, {"alpha": alpha, "own_share": own.tolist()}, seed=3)
    assert full.stop_reason == "absorbed"
    # term k sums to alpha (1 - alpha)^k: the series ends at the first k with that below 1e-13 of the sum
    assert full.scalars["orders_summed"] == int(np.ceil(np.log(1e-13 / alpha) / np.log(1 - alpha)))
    series = full.series["aggregate volatility"]
    assert np.all(np.diff(series) >= -1e-15)  # terms are non-negative: the norm only grows
    assert np.isclose(series[-1], full.scalars["aggregate_volatility"], rtol=1e-11)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_lower_bound_of_theorem_2_holds(seed: int) -> None:
    """Proof of Theorem 2, Eq. 16: ||v||^2 >= alpha^2 (3 - 2 alpha) / n
    + alpha^2 (1 - alpha)^2 sum d_i^2 / n^2, and the identity
    sum d_i^2 / n^2 = (n - 1) CV^2 / n^2 + 1/n behind Eq. 8, on scale-free
    supply networks (a few sectors supply many)."""
    g = unde.graphs.barabasi_albert(300, 2, seed=seed)
    n = g.n_nodes
    for alpha in (0.2, 0.45, 0.8):
        r = unde.simulate("PM-140", g, {"alpha": alpha})
        d = r.node["degree"]
        assert np.isclose(d.mean(), 1.0, rtol=1e-12)
        bound = np.sqrt(alpha**2 * (3 - 2 * alpha) / n + alpha**2 * (1 - alpha) ** 2 * float(d @ d) / n**2)
        assert r.scalars["influence_norm"] >= bound
        assert r.scalars["influence_norm"] >= 1 / np.sqrt(n) - 1e-15  # v sums to one
        cv = r.scalars["degree_variation"]
        assert np.isclose(float(d @ d) / n**2, (n - 1) * cv**2 / n**2 + 1 / n, rtol=1e-11)
        w = np.asarray(g.to_scipy().todense(), np.float64)
        w = w / w.sum(axis=1, keepdims=True)  # undirected: every neighbour is a supplier
        assert np.isclose(bound, an.production_volatility_lower_bound(w, alpha), rtol=1e-12)
        assert np.isclose(r.scalars["aggregate_volatility"],
                          an.production_aggregate_volatility(w, alpha, 0.058), rtol=1e-11)
    assert r.scalars["amplification"] > 1.0


def _excess_kurtosis(x: np.ndarray) -> float:
    z = (x - x.mean()) / x.std()
    return float(np.mean(z**4) - 3.0)


def test_distribution_of_aggregate_output_over_shock_draws() -> None:
    """Sec. 3.1 and Theorem 1 with 4000 draws of the shocks.  (i) The variance
    of y is sigma^2 ||v||^2 (chi-square interval at 1 - 10^-6 for normal
    shocks).  (a) With normal shocks y / (sigma ||v||) is standard normal
    whatever the network (Kolmogorov-Smirnov, p > 0.001).  (c) In the star
    economy one sector keeps a share of the influence, and uniform shocks give
    a y that is not normal: its excess kurtosis is that of the weighted sum,
    -1.2 sum v_i^4 / ||v||^4.  (b) In a balanced economy the same uniform
    shocks give a normal y (excess kurtosis -1.2 / n)."""
    m, sigma, alpha = 4000, 0.058, 0.45
    star = StaticGraph.from_edges(60, [0] * 59, list(range(1, 60)), directed=True)
    ring = unde.graphs.ring(400)
    se = np.sqrt(24.0 / m)  # standard error of the sample excess kurtosis of a near-normal sample

    for graph, seed in ((star, 11), (ring, 12)):
        ens = unde.ensemble("PM-140", graph, {"alpha": alpha, "sigma": sigma}, n=m, seed=seed)
        y = ens.scalars["aggregate_output"]
        sd = float(ens.scalars["aggregate_volatility"][0])
        lo, hi = stats.chi2.ppf([5e-7, 1 - 5e-7], m)
        assert lo < float(np.sum(y**2)) / sd**2 < hi
        assert abs(y.mean()) < 5 * sd / np.sqrt(m)
        assert stats.kstest(y / sd, "norm").pvalue > 1e-3

    ens = unde.ensemble("PM-140", star, {"alpha": alpha, "sigma": sigma, "shock_law": "uniform"}, n=m, seed=13)
    y = ens.scalars["aggregate_output"]
    v = an.production_star_influence(60, alpha)
    predicted = -1.2 * float(np.sum(v**4)) / float(v @ v) ** 2
    assert predicted < -1.15
    # the kurtosis estimate of a flat-topped sample is less variable than that of a normal one
    assert abs(_excess_kurtosis(y) - predicted) < 5 * se
    assert stats.kstest(y / float(ens.scalars["aggregate_volatility"][0]), "norm").pvalue < 1e-6
    assert np.isclose(y.std(), sigma * np.sqrt(v @ v), rtol=0.05)

    ens = unde.ensemble("PM-140", ring, {"alpha": alpha, "sigma": sigma, "shock_law": "uniform"}, n=m, seed=14)
    y = ens.scalars["aggregate_output"]
    assert abs(_excess_kurtosis(y) - (-1.2 / 400)) < 5 * se
    assert stats.kstest(y / (sigma / 20.0), "norm").pvalue > 1e-3


def test_shock_laws_have_the_stated_standard_deviation() -> None:
    """Every shock law gives independent sector shocks with mean 0 and
    standard deviation sigma (Assumption 2): 200,000 shocks per law."""
    g = unde.graphs.ring(200_000)
    for law, kurt in (("normal", 0.0), ("uniform", -1.2), ("laplace", 3.0)):
        r = unde.simulate("PM-140", g, {"sigma": 2.0, "shock_law": law}, seed=7, max_steps=1)
        e = r.node["shock"]
        assert abs(e.mean()) < 5 * 2.0 / np.sqrt(e.size)
        assert np.isclose(e.std(), 2.0, rtol=0.02)
        assert abs(_excess_kurtosis(e) - kurt) < 0.25
        assert abs(np.corrcoef(e[:-1], e[1:])[0, 1]) < 5 / np.sqrt(e.size)


def test_defaults_are_those_of_the_source() -> None:
    """Sec. 4: an intermediate input share of 0.55, which is 1 - alpha, and a
    sectoral volatility of 0.058."""
    spec = unde.models.get("PM-140")
    assert spec.param("alpha").default == 0.45 and spec.param("alpha").default_origin == "source"
    assert spec.param("sigma").default == 0.058 and spec.param("sigma").default_origin == "source"
    assert spec.param("shock_law").default == "normal" and spec.param("shock_law").default_origin == "chosen"
    assert spec.param("own_share").default == 0.0 and spec.param("own_share").default_origin == "chosen"


def test_what_the_model_refuses() -> None:
    g = unde.graphs.ring(10)
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"sigma": -1.0}, {"own_share": 1.5},
                {"own_share": [0.1, 0.2]}, {"shock_law": "cauchy"}):
        with pytest.raises(ValueError):
            unde.simulate("PM-140", g, bad)
    negative = StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], [1.0, -1.0, 1.0], directed=True)
    with pytest.raises(ValueError, match="negative"):
        unde.simulate("PM-140", negative)
    # own use alone: an economy without links is n separate sectors, v = 1/n
    alone = unde.simulate("PM-140", StaticGraph.from_edges(4, [], [], directed=True))
    assert np.allclose(alone.node["influence"], 0.25)
