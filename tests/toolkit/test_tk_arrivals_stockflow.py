"""B3 arrivals, C1 stock and flow, C2 events, C3 graph transport, C6 decisions."""

import math

import numpy as np
import pytest

from unde.substrates import erdos_renyi, lattice, path
from unde.toolkit import arrivals, decisions, events, transport
from unde.toolkit import stockflow as sf
from unde.toolkit.result import ensemble_rngs, rng


def test_poisson_rate_additivity_within_sampling_error():
    rates, horizon, runs = (2.0, 3.5, 0.5), 50.0, 400
    counts = []
    for g in ensemble_rngs(7, runs, 160):
        merged, _src = arrivals.superpose([arrivals.poisson_times(r, horizon, g) for r in rates])
        assert np.all(np.diff(merged) >= 0)
        counts.append(len(merged))
    lam = sum(rates) * horizon
    se = math.sqrt(lam / runs)                     # analytic standard error of the mean count
    assert abs(np.mean(counts) - lam) < 4 * se
    assert np.var(counts, ddof=1) == pytest.approx(lam, rel=0.2)   # Poisson: variance = mean


def test_spatial_counts_are_not_temporal_arrivals():
    g = rng(0, 142)
    pts = arrivals.spatial_poisson(5.0, 2.0, 3.0, g)
    assert pts.shape[1] == 2 and pts[:, 0].max() <= 2.0 and pts[:, 1].max() <= 3.0


def test_queue_ledger_balances_with_loss_and_censoring():
    g = rng(1, 160)
    t = arrivals.poisson_times(12.0, 20.0, g)
    led = arrivals.finite_queue(t, service_rate=3.0, servers=2, capacity=4, horizon=20.0, rng=g)
    d = led.as_dict()
    assert d["balance"] == 0
    assert led.lost > 0 and led.waiting_at_end + led.in_service_at_end > 0
    assert led.arrivals == led.served + led.lost + led.waiting_at_end + led.in_service_at_end


def test_erlang_loss_matches_simulation():
    # M/M/c/c: loss fraction converges to Erlang B
    c, lam, mu, horizon = 3, 4.0, 2.0, 4000.0
    g = rng(2, 160)
    led = arrivals.finite_queue(arrivals.poisson_times(lam, horizon, g), mu, c, c, horizon, g)
    b = arrivals.erlang_b(c, lam / mu)
    n = led.arrivals
    assert abs(led.lost / n - b) < 4 * math.sqrt(b * (1 - b) / n) * 3   # batch-correlated, wider band


def test_closed_transfer_chain_conserves_and_refines():
    m = sf.transfer_chain([0.3, 0.1], [100.0, 0.0, 0.0])
    out = m.simulate(20.0, 0.1)
    assert np.max(np.abs(out["conservation_error"])) < 1e-9
    # analytic first member: S0 = 100 exp(-0.3 t)
    assert out["x"][-1, 0] == pytest.approx(100 * math.exp(-6.0), rel=1e-6)
    r_rk4 = sf.refine(m, 20.0, 0.5)
    r_eu = sf.refine(m, 20.0, 0.5, "euler")
    assert r_rk4["max_change"] < 1e-3 < r_eu["max_change"]


def test_incompatible_units_are_rejected():
    with pytest.raises(sf.UnitError):
        sf.StockFlowModel([sf.Stock("a", "load", 1), sf.Stock("b", "kg", 0)],
                          [sf.Flow("f", "a", "b", lambda t, s: 1.0, "load/hour")])
    with pytest.raises(sf.UnitError):
        sf.StockFlowModel([sf.Stock("a", "load", 1)], [sf.Flow("f", "a", None, lambda t, s: 1.0, "load")])
    assert sf.parse_unit("kg*m/s^2") == {"kg": 1, "m": 1, "s": -2}
    with pytest.raises(sf.UnitError):
        sf.parse_unit("m/s/s")


def test_negative_stock_is_an_error_not_clipped():
    m = sf.StockFlowModel([sf.Stock("a", "load", 1.0), sf.Stock("b", "load", 0.0)],
                          [sf.Flow("drain", "a", "b", lambda t, s: 2.0, "load/hour")])
    with pytest.raises(sf.NegativeStock):
        m.simulate(2.0, 0.1)


def test_oscillator_period_and_energy():
    m = sf.mass_spring(4.0, 1.0)          # omega = 2, period pi
    out = m.simulate(math.pi, math.pi / 2000)
    assert out["x"][-1] == pytest.approx([1.0, 0.0], abs=1e-9)


def test_thermostat_switching_times_are_analytic_and_hysteresis_prevents_chattering():
    th = events.Thermostat()
    run = th.run(20.0, 40.0)
    times = [e[0] for e in run.events]
    first = th.time_to(20.0, th.low, False)
    assert times[0] == pytest.approx(first, abs=1e-7)
    assert times[1] - times[0] == pytest.approx(th.time_to(th.low, th.high, True), abs=1e-7)
    gaps = np.diff(times[1::2])
    assert gaps == pytest.approx(np.full(len(gaps), th.period()), abs=1e-6)
    assert run.termination == "time-limit" and min(np.diff(times)) > 0.1


def test_bouncing_ball_reset_times_and_zeno_bound():
    run = events.bouncing_ball(1.0, 0.5, t_end=10.0, max_events=12)
    exact = events.bounce_times(1.0, 0.5, 9.81, 5)
    assert [e[0] for e in run.events[:5]] == pytest.approx(exact, abs=1e-7)
    assert run.termination == "event-limit"


def test_stable_pi_controller_has_bounded_step_response():
    assert events.pi_is_stable(2.0, 1.5, 1.0, 0.8)
    _t, y = events.pi_step_response(2.0, 1.5, 1.0, 0.8, t_end=40.0)
    assert np.max(np.abs(y)) < 2.0 and y[-1] == pytest.approx(1.0, abs=1e-3)
    assert not events.pi_is_stable(2.0, 1.5, -1.0, 0.8)


def test_graph_diffusion_conserves_mass_and_constant_state():
    g = erdos_renyi(30, 4.0, seed=1)
    u0 = rng(0, 31).uniform(0, 1, 30)
    out = transport.simulate(g, u0, 0.5, 5.0, 0.01)
    assert np.max(np.abs(out["mass"] - u0.sum())) < 1e-10
    assert out["u"] == pytest.approx(transport.exact_diffusion(g, u0, 0.5, 5.0), abs=1e-7)
    const = transport.simulate(g, np.full(30, 2.0), 0.5, 1.0, 0.01)
    assert np.max(np.abs(const["u"] - 2.0)) < 1e-12


def test_reaction_source_is_budgeted_separately():
    g = lattice([5, 5])
    u0 = np.linspace(0, 1, 25)
    out = transport.simulate(g, u0, 0.2, 2.0, 0.01, reaction=lambda u: 0.1 * u)
    assert abs(out["transport_residual"][-1]) < 1e-10
    assert out["reaction_source"][-1] == pytest.approx(u0.sum() * (math.exp(0.2) - 1), rel=1e-6)
    assert np.max(np.abs(out["budget_error"])) < 1e-10
    with pytest.raises(ValueError):
        transport.simulate(g, u0, 100.0, 1.0, 0.1)


def test_tiny_route_matches_exhaustive_and_rejects_infeasible():
    from unde.substrates.static import StaticGraph
    # depot 0 and stops 1..4 on a weighted graph
    src = [0, 0, 1, 2, 3, 1, 0]
    dst = [1, 2, 2, 3, 4, 4, 4]
    w = [2.0, 4.0, 1.0, 2.0, 1.0, 5.0, 3.0]
    g = StaticGraph.from_edges(5, src, dst, w)
    p = decisions.RouteProblem(g, 0, (1, 2, 3, 4))
    _best, chk, _ = decisions.exhaustive(p)
    assert chk is not None and chk.feasible
    nn = decisions.check(p, decisions.nearest_neighbour(p))
    assert nn.cost >= chk.cost - 1e-12                   # heuristic never beats the oracle
    tight = decisions.RouteProblem(g, 0, (1, 2, 3, 4), windows={4: (0.0, 1.0)})
    best2, chk2, reasons = decisions.exhaustive(tight)
    assert best2 is None and chk2 is None and reasons["time window"] > 0
    cap = decisions.RouteProblem(g, 0, (1, 2), demand={1: 3, 2: 3}, capacity=5)
    bad = decisions.check(cap, (1, 2))
    assert not bad.feasible and math.isinf(bad.cost) and "capacity" in bad.violations[0]
    unreachable = decisions.RouteProblem(path(3), 0, (1,))
    assert decisions.exhaustive(unreachable)[1].feasible
