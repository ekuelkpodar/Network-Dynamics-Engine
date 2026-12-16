"""USDE reference systems: exact properties that follow from their equations."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from usde.expressions import evaluate
from usde.reference import SYSTEMS, final_size, get, logistic_closed_form, simulate
from usde.reference import unde_systems as us
from usde.simulation.ode import NetworkTerms, integrate, network_rhs


def test_usde_reference_all_systems_simulate_and_are_not_unde_models() -> None:
    ids = {s.id for s in unde.models.catalogue.SPECS}
    for k, sysm in SYSTEMS.items():
        assert k not in ids and not k.startswith("PM-")
        g = unde.graphs.ring(12) if sysm.kind == "network-ode" else None
        tr = simulate(k, graph=g, n_points=201)
        assert tr.success, (k, tr.message)
        assert tr.provenance["label"] == "USDE reference system"


def test_usde_reference_logistic_matches_closed_form() -> None:
    s = get("logistic")
    tr = simulate("logistic")
    exact = logistic_closed_form(tr.t, s.params["r"], s.params["K"], s.y0["x"])
    assert np.max(np.abs(tr.series["x"] - exact)) < 1e-8


def test_usde_reference_lotka_volterra_conserves_v() -> None:
    p = get("lotka-volterra").params
    tr = simulate("lotka-volterra", n_points=3001)
    x, y = tr.series["x"], tr.series["y"]
    v = p["delta"] * x - p["gamma"] * np.log(x) + p["beta"] * y - p["alpha"] * np.log(y)
    assert np.max(np.abs(v - v[0])) / abs(v[0]) < 1e-8


def test_usde_reference_lorenz_fixed_points_and_divergence() -> None:
    s = get("lorenz-63")
    trees = s.trees()
    sig, rho, b = s.params["sigma"], s.params["rho"], s.params["b"]
    c = np.sqrt(b * (rho - 1))
    for pt in [(0.0, 0.0, 0.0), (c, c, rho - 1), (-c, -c, rho - 1)]:
        env = {**s.params, "x": pt[0], "y": pt[1], "z": pt[2], "t": 0.0}
        assert max(abs(float(evaluate(trees[k], env))) for k in "xyz") < 1e-12
    rng = np.random.default_rng(0)
    h = 1e-5
    for _ in range(5):
        pt = rng.normal(0, 10, 3)
        div = 0.0
        for k, name in enumerate("xyz"):
            up, dn = pt.copy(), pt.copy()
            up[k] += h
            dn[k] -= h
            e_up = {**s.params, "x": up[0], "y": up[1], "z": up[2], "t": 0.0}
            e_dn = {**s.params, "x": dn[0], "y": dn[1], "z": dn[2], "t": 0.0}
            div += (float(evaluate(trees[name], e_up)) - float(evaluate(trees[name], e_dn))) / (2 * h)
        assert div == pytest.approx(-(sig + 1 + b), abs=1e-6)


def test_usde_reference_van_der_pol_small_mu_amplitude_is_two() -> None:
    tr = simulate("van-der-pol", n_points=20001)
    late = tr.series["x"][tr.t > 150]
    assert np.max(np.abs(late)) == pytest.approx(2.0, rel=0.01)


def test_usde_reference_harmonic_oscillators() -> None:
    tr = simulate("harmonic", n_points=2001)
    w = get("harmonic").params["omega"]
    assert np.max(np.abs(tr.series["x"] - np.cos(w * tr.t))) < 1e-8
    e = tr.series["v"] ** 2 / 2 + w**2 * tr.series["x"] ** 2 / 2
    assert np.max(np.abs(e - e[0])) < 1e-8
    d = simulate("damped-harmonic", n_points=2001)
    wd = get("damped-harmonic").params["omega"]
    ed = d.series["v"] ** 2 / 2 + wd**2 * d.series["x"] ** 2 / 2
    assert np.all(np.diff(ed) <= 1e-12)


@pytest.mark.parametrize("system", ["km-sir", "km-seir"])
def test_usde_reference_sir_seir_conservation_and_final_size(system: str) -> None:
    s = get(system)
    tr = simulate(system, n_points=4001, params={})
    total = sum(tr.series[k] for k in s.states)
    assert np.max(np.abs(total - 1.0)) < 1e-9
    r0 = s.params["beta"] / s.params["gamma"]
    infectious0 = sum(s.y0[k] for k in s.states if k in ("E", "I"))
    expected = final_size(r0, s.y0["S"], infectious0)
    assert tr.series["S"][-1] == pytest.approx(expected, abs=1e-6)
    if system == "km-sir":
        assert final_size(r0, 1.0, 0.0) == pytest.approx(np.exp(-r0 * (1 - final_size(r0, 1.0, 0.0))), abs=1e-12)


def test_usde_reference_sir_no_outbreak_below_threshold() -> None:
    tr = simulate("km-sir", params={"beta": 0.15, "gamma": 0.2})
    assert np.all(np.diff(tr.series["I"]) <= 1e-15)


def test_usde_reference_graph_diffusion_conserves_sum_and_averages() -> None:
    g = unde.graphs.erdos_renyi(40, 5.0, seed=2)
    x0 = np.random.default_rng(1).normal(0, 1, 40)
    tr = simulate("graph-diffusion", graph=g, y0={"x": x0}, n_points=201, params={"D": 1.0})
    x = tr.series["x"]
    assert np.max(np.abs(x.sum(axis=1) - x0.sum())) < 1e-8
    long = simulate("graph-diffusion", np.array([0.0, 200.0]), graph=g, y0={"x": x0})
    assert np.max(np.abs(long.series["x"][-1] - x0.mean())) < 1e-6


def test_usde_reference_network_ode_matches_unde_kuramoto() -> None:
    from usde.expressions import parse

    g = unde.graphs.erdos_renyi(25, 4.0, seed=1)
    rng = np.random.default_rng(0)
    om, th = rng.normal(0, 1, 25), rng.uniform(-np.pi, np.pi, 25)
    ref = us.kuramoto(g, 0.5, om, th, 2.0, n_points=21)
    terms = {"theta": NetworkTerms(parse("omega", variables={"omega"}),
                                   parse("K*sin(theta_j - theta_i)", variables={"K", "theta_i", "theta_j"}))}
    mine = integrate(network_rhs(terms, ("theta",), {"omega": om, "K": 0.5}, g), th, ref.t, ("theta",), n_nodes=25)
    assert np.max(np.abs(mine.series["theta"] - ref.series["theta"])) < 1e-6


def test_usde_reference_unde_backed_systems() -> None:
    gm = us.gompertz(max_time=30.0, n_grid=61)
    assert np.all(np.diff(gm.series["L"]) < 0)
    l96 = us.lorenz96(sites=6, t_end=2.0, n_points=101)
    assert l96.success and len(l96.states) == 6
    sir = us.epidemic("sir", 300, {"beta": 0.002, "gamma": 0.1}, initial=5, seed=4, max_time=60.0)
    total = sir.series["S"] + sir.series["I"] + sir.series["R"]
    assert np.allclose(total, 1.0)
    again = us.epidemic("sir", 300, {"beta": 0.002, "gamma": 0.1}, initial=5, seed=4, max_time=60.0)
    assert np.array_equal(sir.series["I"], again.series["I"])
