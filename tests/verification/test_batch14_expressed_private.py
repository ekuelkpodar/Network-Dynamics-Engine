"""Verification of the expressed-private opinion model (PM-268).

Source: Ye, Qin, Govaert, Anderson, Cao, 'An Influence Network Model to Study
Discrepancies in Expressed and Private Opinions' (arXiv:1806.11236v3;
Automatica 107, 371 (2019)).  Checks: rounds worked by hand; the matrix form
of the source's Eq. 4 built independently; the limits of its Theorem 1; the
orderings of Theorem 2 and the bound of Corollary 2 in the setting of its
simulations (Sec. 3.5); Corollaries 1 and 3; the closed forms of its Asch
section (Eqs. 13 and 14); and the reduction to the Friedkin-Johnsen model
already in the catalogue (Remark 2).  The numbers printed in Sec. 3.5 come
from a random draw that is not given and are compared only as arithmetic.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.substrates.static import StaticGraph

MODEL = "PM-268"
PUBLIC = ["local", "local-weighted", "global"]


def test_two_rounds_by_hand() -> None:
    """Two linked nodes, both with self-weight 1/2, global public opinion;
    node 0 has lambda = phi = 1/2, node 1 has lambda = phi = 1.  y(0) = (1, 0).
    Round 1: y_0 = 0.5 (0.5 x 1 + 0.5 x 0) + 0.5 x 1 = 0.75, y_1 = 0.5 x 0 + 0.5 x 1 = 0.5;
             public opinion of round 0 is 0.5: yhat_0 = 0.5 x 0.75 + 0.5 x 0.5 = 0.625, yhat_1 = 0.5.
    Round 2: y_0 = 0.5 (0.5 x 0.75 + 0.5 x 0.5) + 0.5 = 0.8125, y_1 = 0.5 x 0.5 + 0.5 x 0.625 = 0.5625;
             public opinion of round 1 is 0.5625: yhat_0 = 0.5 x 0.8125 + 0.5 x 0.5625 = 0.6875,
             yhat_1 = 0.5625."""
    g = unde.graphs.path(2)
    params = {"susceptibility": [0.5, 1.0], "resilience": [0.5, 1.0], "self_weight": 0.5,
              "public_opinion": "global"}
    one = unde.simulate(MODEL, g, params, initial=[1.0, 0.0], max_steps=1)
    assert np.allclose(one.node["private_opinion"], [0.75, 0.5], atol=1e-15)
    assert np.allclose(one.node["expressed_opinion"], [0.625, 0.5], atol=1e-15)
    two = unde.simulate(MODEL, g, params, initial=[1.0, 0.0], max_steps=2)
    assert np.allclose(two.node["private_opinion"], [0.8125, 0.5625], atol=1e-15)
    assert np.allclose(two.node["expressed_opinion"], [0.6875, 0.5625], atol=1e-15)
    assert np.allclose(two.node["gap"], [0.125, 0.0], atol=1e-15)
    # with two linked nodes and positive self-weights the local public opinion is the same mean
    local = unde.simulate(MODEL, g, {**params, "public_opinion": "local"}, initial=[1.0, 0.0], max_steps=2)
    assert np.allclose(local.node["expressed_opinion"], [0.6875, 0.5625], atol=1e-15)


def _case(seed: int = 5, n: int = 9) -> tuple[StaticGraph, np.ndarray, dict[str, np.ndarray]]:
    """A strongly connected directed network with weights, and per-node parameters."""
    rng = np.random.default_rng(seed)
    a = np.where(rng.random((n, n)) < 0.4, rng.uniform(0.2, 1.0, (n, n)), 0.0)
    np.fill_diagonal(a, 0.0)
    for i in range(n):  # a directed ring underneath makes it strongly connected
        a[i, (i + 1) % n] = rng.uniform(0.2, 1.0)
    params = {"susceptibility": rng.uniform(0.1, 0.9, n), "resilience": rng.uniform(0.1, 0.9, n),
              "self_weight": rng.uniform(0.05, 0.6, n)}
    return StaticGraph.from_scipy(a, directed=True, weighted=True), a, params


def _matrices(a: np.ndarray, own: np.ndarray, public: str) -> tuple[np.ndarray, np.ndarray]:
    """W and M from the definitions of the source's Sec. 2, element by element."""
    n = a.shape[0]
    w = np.zeros((n, n))
    m = np.zeros((n, n))
    for i in range(n):
        w[i, i] = own[i]
        for j in range(n):
            if j != i:
                w[i, j] = (1 - own[i]) * a[i, j] / a[i].sum()
        neighbours = [j for j in range(n) if w[i, j] > 0]  # N_i, the node itself included (w_ii > 0)
        for j in range(n):
            if public == "global":
                m[i, j] = 1 / n
            elif public == "local":
                m[i, j] = 1 / len(neighbours) if j in neighbours else 0.0
            else:
                m[i, j] = w[i, j]
    return w, m


@pytest.mark.parametrize("public", PUBLIC)
def test_matches_the_matrix_form_of_equation_4(public: str) -> None:
    """[y(t+1); yhat(t)] = P [y(t); yhat(t-1)] + [(I - Lambda) y(0); 0], P of Eq. 5,
    started from yhat(0) = y(0) and y(1) = (Lambda W + I - Lambda) y(0)."""
    g, a, params = _case()
    n = a.shape[0]
    w, m = _matrices(a, params["self_weight"], public)
    assert np.allclose(w.sum(axis=1), 1) and np.allclose(m.sum(axis=1), 1)
    lam, phi, eye = np.diag(params["susceptibility"]), np.diag(params["resilience"]), np.eye(n)
    wd = np.diag(np.diag(w))
    wo = w - wd
    p = np.block([[lam @ (wd + wo @ phi), lam @ wo @ (eye - phi) @ m], [phi, (eye - phi) @ m]])
    y0 = np.random.default_rng(2).uniform(0, 1, n)
    state = np.concatenate([(lam @ w + eye - lam) @ y0, y0])  # [y(1); yhat(0)]
    drive = np.concatenate([(eye - lam) @ y0, np.zeros(n)])
    settings = {**params, "public_opinion": public}
    for t in range(1, 13):
        r = unde.simulate(MODEL, g, settings, initial=y0, max_steps=t)
        assert np.allclose(r.node["private_opinion"], state[:n], atol=1e-13)  # y(t)
        state = p @ state + drive  # [y(t+1); yhat(t)]
        assert np.allclose(r.node["expressed_opinion"], state[n:], atol=1e-13)  # yhat(t)


@pytest.mark.parametrize("public", PUBLIC)
def test_limits_of_theorem_1(public: str) -> None:
    g, a, params = _case(seed=9)
    w, m = _matrices(a, params["self_weight"], public)
    y0 = np.random.default_rng(4).uniform(-1, 1, a.shape[0])
    r = unde.simulate(MODEL, g, {**params, "public_opinion": public}, initial=y0)
    assert r.stop_reason == "absorbed" and r.scalars["settled"] == 1
    private, expressed = an.expressed_private_limit(w, params["susceptibility"], params["resilience"], m, y0)
    assert np.allclose(r.node["private_opinion"], private, atol=1e-11)
    assert np.allclose(r.node["expressed_opinion"], expressed, atol=1e-11)
    # the limits are a fixed point of Eqs. 1 and 2
    lam, phi = params["susceptibility"], params["resilience"]
    own = np.diag(w)
    assert np.allclose(private, lam * (own * private + (w - np.diag(own)) @ expressed) + (1 - lam) * y0)
    assert np.allclose(expressed, phi * private + (1 - phi) * (m @ expressed))


def test_matrices_of_theorem_1_and_corollary_3() -> None:
    """R and S are positive and row-stochastic (Theorem 1); the derivative of S
    with respect to one phi_k is positive in column k and negative elsewhere
    (Corollary 3), here by central differences."""
    _, a, params = _case(seed=1, n=6)
    lam, phi = params["susceptibility"], params["resilience"]
    for public in PUBLIC:
        w, m = _matrices(a, params["self_weight"], public)
        r, s = an.expressed_private_matrices(w, lam, phi, m)
        assert r.min() > 0 and s.min() > 0
        assert np.allclose(r.sum(axis=1), 1) and np.allclose(s.sum(axis=1), 1)
        for k in range(6):
            step = np.zeros(6)
            step[k] = 1e-6
            _, up = an.expressed_private_matrices(w, lam, phi + step, m)
            _, down = an.expressed_private_matrices(w, lam, phi - step, m)
            slope = (up - down) / 2e-6
            others = np.delete(slope, k, axis=1)
            assert slope[:, k].min() > 0 and others.max() < 0


def _section_3_5(seed: int) -> tuple[StaticGraph, dict[str, object], np.ndarray]:
    """The setting of the source's Sec. 3.5: a 3-regular network of 18 nodes
    with self-loops, weights uniform on (0, 1) in both directions of every
    link and then normalised by row; y(0) and phi from Beta(2, 2), lambda from
    Beta(2, 8); global public opinion."""
    rng = np.random.default_rng(seed)
    pattern = unde.graphs.random_regular(18, 3, seed=seed).to_scipy().toarray()
    raw = pattern * rng.uniform(0, 1, (18, 18))
    loops = rng.uniform(0, 1, 18)
    own = loops / (loops + raw.sum(axis=1))
    g = StaticGraph.from_scipy(raw, directed=True, weighted=True)
    params = {"susceptibility": rng.beta(2, 8, 18), "resilience": rng.beta(2, 2, 18), "self_weight": own,
              "public_opinion": "global"}
    return g, params, rng.beta(2, 2, 18)


def test_orderings_of_theorem_2_in_the_setting_of_section_3_5() -> None:
    """Eq. 9: y(0)_max > y*_max > yhat*_max and y(0)_min < y*_min < yhat*_min;
    Corollary 2 (Eq. 10): spread of yhat* / kappa <= spread of y*."""
    for seed in range(20):
        g, params, y0 = _section_3_5(seed)
        r = unde.simulate(MODEL, g, params, initial=y0)
        s = r.scalars
        assert r.stop_reason == "absorbed"
        assert y0.max() > s["highest_private"] > s["highest_expressed"]
        assert y0.min() < s["lowest_private"] < s["lowest_expressed"]
        assert s["expressed_spread"] < s["private_spread"]
        kappa = an.expressed_private_kappa(params["resilience"])
        assert math.isclose(s["kappa"], kappa, rel_tol=1e-12) and 0 < kappa < 1
        assert s["expressed_spread"] / kappa <= s["private_spread"]
        # generically nobody ends with equal private and expressed opinion (Remark 3)
        assert np.abs(r.node["gap"]).min() > 0


def test_bound_of_corollary_2_and_its_arithmetic() -> None:
    """The numbers the source prints for its run of Sec. 3.5: phi_max = 0.9437
    and phi_min = 0.1994 give kappa = 0.9881, and an expressed spread of 0.1613
    gives the bound 0.163, below the private spread 0.3455 it reports."""
    kappa = an.expressed_private_kappa([0.9437, 0.1994])
    assert round(kappa, 4) == 0.9881
    assert round(0.1613 / kappa, 3) == 0.163 and 0.1613 / kappa <= 0.3455


def test_equal_resilience_makes_the_bound_of_corollary_2_an_equality() -> None:
    """With one phi for all and the global public opinion, yhat* = phi y* +
    (1 - phi) mean(yhat*), so the expressed spread is exactly phi times the
    private spread, and kappa = phi: the bound of Eq. 10 is attained."""
    g, params, y0 = _section_3_5(3)
    r = unde.simulate(MODEL, g, {**params, "resilience": 0.35}, initial=y0)
    assert math.isclose(r.scalars["kappa"], 0.35, rel_tol=1e-12)
    assert math.isclose(r.scalars["expressed_spread"], 0.35 * r.scalars["private_spread"], rel_tol=1e-10)


def test_consensus_without_stubbornness() -> None:
    """Corollary 1 and the second simulation of Sec. 3.5: with lambda_i = 1
    for all i every private and expressed opinion ends at one common value."""
    g, params, y0 = _section_3_5(7)
    r = unde.simulate(MODEL, g, {**params, "susceptibility": 1.0}, initial=y0)
    assert r.stop_reason == "absorbed"
    both = np.concatenate([r.node["private_opinion"], r.node["expressed_opinion"]])
    assert both.max() - both.min() < 1e-10
    assert y0.min() < both.mean() < y0.max()


@pytest.mark.parametrize(("lam", "phi"), [(0.1, 0.9), (0.9, 0.1), (0.1, 0.1)],
                         ids=["independent", "distortion of judgment", "distortion of action"])
def test_asch_closed_forms(lam: float, phi: float) -> None:
    """Sec. 4: one test individual (node 0, y(0) = 1) among seven confederates
    (y(0) = 0, lambda = 0, phi = 1) who all talk to each other.  Eqs. 13 and
    14: y_1* = (1 - lambda_1) / (1 - lambda_1 w_11) and
    yhat_1* = n phi_1 / (n - 1 + phi_1) y_1*.  The source does not state the
    self-weight w_11 used for Fig. 7; the data tips printed in its three panels
    are all met by w_11 = 0.3 with n = 8, which is compared below to half a
    unit of the last printed digit."""
    n, own = 8, 0.3
    g = unde.graphs.complete(n)
    params = {"susceptibility": [lam] + [0.0] * (n - 1), "resilience": [phi] + [1.0] * (n - 1),
              "self_weight": own, "public_opinion": "global"}
    r = unde.simulate(MODEL, g, params, initial=[0])
    private, expressed = an.expressed_private_asch(lam, phi, own, n)
    assert math.isclose(private, (1 - lam) / (1 - lam * own)) and math.isclose(expressed, n * phi / (n - 1 + phi) * private)
    assert r.stop_reason == "absorbed"
    assert math.isclose(r.node["private_opinion"][0], private, abs_tol=1e-11)
    assert math.isclose(r.node["expressed_opinion"][0], expressed, abs_tol=1e-11)
    assert np.all(r.node["private_opinion"][1:] == 0) and np.all(r.node["expressed_opinion"][1:] == 0)
    # everybody listens to everybody and to itself, so the local public opinion is the global one
    local = unde.simulate(MODEL, g, {**params, "public_opinion": "local"}, initial=[0])
    assert math.isclose(local.node["expressed_opinion"][0], expressed, abs_tol=1e-11)
    # the three types of the source's Table 1 and the data tips of Fig. 7a-c
    if (lam, phi) == (0.1, 0.9):
        printed = ((0.9278, 5e-5), (0.8456, 5e-5))
    elif (lam, phi) == (0.9, 0.1):
        printed = ((0.137, 5e-4), (0.0154, 5e-5))
    else:
        printed = ((0.9278, 5e-5), (0.1045, 5e-5))
    assert abs(r.node["private_opinion"][0] - printed[0][0]) <= printed[0][1]
    assert abs(r.node["expressed_opinion"][0] - printed[1][0]) <= printed[1][1]
    assert expressed < private
    # the final private belief does not depend on the resilience (text after Eq. 14)
    other = unde.simulate(MODEL, g, {**params, "resilience": [0.5] + [1.0] * (n - 1)}, initial=[0])
    assert math.isclose(other.node["private_opinion"][0], private, abs_tol=1e-11)


def test_full_resilience_is_friedkin_johnsen() -> None:
    """Remark 2: phi_i = 1 for all i recovers the Friedkin-Johnsen model.  With
    self-weight 0 that is the catalogue's PM-047 with alpha = lambda and
    beta = 1 - lambda, run by the linear operator engine."""
    g = unde.graphs.watts_strogatz(30, 4, 0.3, seed=2)
    y0 = np.random.default_rng(6).uniform(0, 1, 30)
    lam = 0.7
    for steps in (1, 5, 40):
        ours = unde.simulate(MODEL, g, {"susceptibility": lam, "resilience": 1.0, "self_weight": 0.0},
                             initial=y0, max_steps=steps)
        theirs = unde.simulate("PM-047", g, {"alpha": lam, "beta": 1 - lam}, initial=y0, max_steps=steps)
        assert np.allclose(ours.node["private_opinion"], theirs.node["final_value"], atol=1e-13)
        assert np.array_equal(ours.node["private_opinion"], ours.node["expressed_opinion"])
    # and lambda = phi = 1 is repeated averaging (DeGroot): the mean weighted by degree is kept
    degroot = unde.simulate(MODEL, g, {"susceptibility": 1.0, "resilience": 1.0, "self_weight": 0.3}, initial=y0)
    degree = np.diff(g.indptr)
    assert np.allclose(degroot.node["private_opinion"], (degree * y0).sum() / degree.sum(), atol=1e-10)


def test_starting_conditions_and_refusals() -> None:
    g = unde.graphs.random_regular(20, 3, seed=1)
    r = unde.simulate(MODEL, g, initial=unde.InitSpec(mode="random-values"), seed=3)
    y0 = r.node["initial_opinion"]
    assert r.stop_reason == "absorbed" and 0 <= y0.min() and y0.max() <= 1
    assert y0.min() <= r.node["private_opinion"].min() and r.node["private_opinion"].max() <= y0.max()
    # a node that listens to nobody keeps its opinion and says what it thinks
    star = StaticGraph.from_edges(3, [0, 1], [2, 2], directed=True)
    s = unde.simulate(MODEL, star, {"susceptibility": 0.9, "resilience": 0.2}, initial=[0.0, 1.0, 0.4])
    assert s.node["private_opinion"][2] == 0.4
    assert math.isclose(s.node["expressed_opinion"][2], 0.4, abs_tol=1e-15)
    with pytest.raises(ValueError, match="one per node"):
        unde.simulate(MODEL, g, {"resilience": [0.5, 0.5]})
    with pytest.raises(ValueError, match="<= 1"):
        unde.simulate(MODEL, g, {"susceptibility": 1.2})
