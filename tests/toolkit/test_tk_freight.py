"""The two-hub freight integration experiment."""

import json

import pytest

from unde.toolkit import freight as fr
from unde.toolkit.result import ToolResult
from unde.toolkit.topology import LabelledGraph, two_hubs


@pytest.mark.parametrize("dt", [0.125, 0.0625, 0.03125])
def test_no_transfers_hub2_empties_at_hour_3_and_total_is_1020(dt):
    v = fr.simulate(fr.FreightConfig(transfer=fr.POLICIES["no-transfers"], dt=dt))
    assert v["hub_empty_at_hour"]["hub2"] == pytest.approx(3.0)
    assert v["outstanding"] == pytest.approx(1020.0, abs=1e-7)


@pytest.mark.parametrize("policy", list(fr.POLICIES))
def test_capacity_90_bound_holds_for_every_policy(policy):
    v = fr.simulate(fr.FreightConfig(capacity=(100.0, 90.0), transfer=fr.POLICIES[policy]))
    assert v["outstanding"] >= 600.0 - 1e-7          # transit included
    assert v["max_ledger_error"] < 1e-8


def test_reproduces_the_supplied_lab_table():
    rows = {(r["capacity2"], r["policy"]): r for c in (100.0, 90.0) for r in fr.compare_policies(c)}
    assert rows[(100.0, "transfers-2h")]["outstanding"] == pytest.approx(120.0)
    assert rows[(100.0, "transfers-2h")]["load_hours"] == pytest.approx(5760.0)
    assert rows[(100.0, "transfers-6h")]["outstanding"] == pytest.approx(199.956, abs=1e-3)
    assert rows[(100.0, "no-transfers")]["load_hours"] == pytest.approx(25953.75)
    assert rows[(90.0, "transfers-6h")]["peak_local"] == pytest.approx(400.044, abs=1e-3)


def test_fixed_delay_differs_from_exponential_residence():
    e = fr.simulate(fr.FreightConfig(transfer=fr.POLICIES["transfers-6h"]))
    f = fr.simulate(fr.FreightConfig(transfer=fr.POLICIES["transfers-6h-fixed"]))
    assert f["peak_transit"] == pytest.approx(120.0)   # 20 loads/hour x 6 hours
    assert e["transit_load_hours"] != pytest.approx(f["transit_load_hours"], rel=1e-3)


def test_lower_local_queue_via_transit_is_visible():
    none = fr.simulate(fr.FreightConfig(capacity=(100.0, 90.0), transfer=fr.POLICIES["no-transfers"]))
    slow = fr.simulate(fr.FreightConfig(capacity=(100.0, 90.0), transfer=fr.POLICIES["transfers-6h"]))
    assert max(slow["peak_queue"].values()) < max(none["peak_queue"].values())
    assert slow["transit_load_hours"] > 0
    assert slow["outstanding"] == pytest.approx(600.0, abs=1e-6)   # no improvement in total work


def test_staffing_sweep_states_forecast_and_conserves():
    for inc in (False, True):
        rows = fr.staffing_sweep(Ts=(2.0, 8.0), Ls=(2.0,), include_transfers=inc)
        assert all(r["forecast_includes_transfers"] is inc for r in rows)
        assert all(r["max_ledger_error"] < 1e-8 for r in rows)
        assert all(r["staffing_effort"] > 0 for r in rows)
    r = fr.run(fr.FreightConfig(staffing=fr.Staffing(enabled=True)))
    assert "transfers excluded" in r.warnings[0]


def test_invalid_configs_are_rejected():
    for kw in (dict(dt=0.7), dict(arrivals=(120.0,)), dict(capacity=(-1.0, 100.0)),
               dict(transfer=fr.TransferPolicy(delay=0.01)), dict(lanes=(("hub1", "nowhere"),)),
               dict(horizon=1e6, dt=0.001)):
        with pytest.raises(ValueError):
            fr.FreightConfig(**kw)


def test_end_to_end_select_graph_run_compare_export_replay(tmp_path):
    g = LabelledGraph.from_json(two_hubs().to_json())      # select a graph fixture
    results = {name: fr.run(fr.FreightConfig.on_graph(g, transfer=pol)) for name, pol in fr.POLICIES.items()}
    best = min(results, key=lambda k: results[k].values["outstanding"])
    assert best == "transfers-2h"
    path = results[best].save(tmp_path / "run.json")
    loaded = ToolResult.load(path)
    assert loaded.provenance["unde"]
    again = fr.rerun(loaded)
    assert again.input_digest == loaded.input_digest
    assert again.to_dict()["values"] == loaded.values     # bit-identical replay
    json.loads(path.read_text())                            # plain JSON


def test_three_hub_ring_conserves():
    g = LabelledGraph.from_edges(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")], directed=True)
    cfg = fr.FreightConfig.on_graph(g, initial_queue=(80.0, 10.0, 0.0), arrivals=(150.0, 50.0, 60.0),
                                    capacity=(100.0, 100.0, 100.0))
    v = fr.simulate(cfg)
    assert v["max_ledger_error"] < 1e-8
    assert v["outstanding"] == pytest.approx(90.0 + v["arrived"] - v["completed"])
