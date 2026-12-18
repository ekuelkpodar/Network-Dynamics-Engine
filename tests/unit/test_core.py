"""Unit tests: registry loader, specs, substrate, RNG, reproducibility, results."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

import unde
from unde.engines import ENGINES
from unde.engines.rng import derive_seeds, next_u64, seed_state
from unde.models.catalogue import BLOCKED, SPECS
from unde.registry.loader import default_path
from unde.spec import ParamSpec


# ---------------------------------------------------------------- registry
def test_registry_loads_all_tabs() -> None:
    reg = unde.load_registry()
    assert len(reg.models) == 579
    assert len({m.id for m in reg.models}) == 579
    assert [e["Code"] for e in reg.engines] == [f"E{i}" for i in range(1, 14)]
    assert len(reg.methods) == 77 and len(reg.problems) == 16 and len(reg.concepts) == 155
    assert reg.get("PM-003").name == "SIR"


def test_registry_file_is_not_modified_by_loading() -> None:
    path = Path(default_path())
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    reg = unde.load_registry()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before == reg.sha256


def test_every_spec_matches_its_registry_row() -> None:
    reg = unde.load_registry()
    for spec in SPECS:
        row = reg.get(spec.id)
        assert row.engine == spec.engine, spec.id
        assert spec.engine in ENGINES
        assert spec.verification, f"{spec.id} lists no verification test"
        assert spec.source.read, f"{spec.id}: source not read"
    assert not ({s.id for s in SPECS} & set(BLOCKED))


def test_every_listed_verification_test_exists() -> None:
    root = Path(__file__).resolve().parents[2]
    for spec in SPECS:
        for ref in spec.verification:
            file, name = ref.split("::")
            assert f"def {name.split('[')[0]}(" in (root / file).read_text(), ref


# ---------------------------------------------------------------- specs
def test_param_default_needs_an_origin() -> None:
    with pytest.raises(ValueError):
        ParamSpec(name="x", symbol="x", meaning="m", default=1.0, default_origin="none")
    with pytest.raises(ValueError):
        ParamSpec(name="x", symbol="x", meaning="m", default=1.0, default_origin="chosen")  # no reason


def test_missing_and_out_of_range_parameters_are_rejected() -> None:
    g = unde.graphs.ring(10)
    with pytest.raises(ValueError, match="beta"):
        unde.simulate("SIR", g)  # beta has no default: none is invented
    with pytest.raises(ValueError):
        unde.simulate("SIR", g, beta=-1.0)
    with pytest.raises(ValueError):
        unde.simulate("SIR", g, beta=1.0, nonsense=3)
    with pytest.raises(ValueError):
        unde.simulate("Independent Cascade", g, p=1.5)


def test_blocked_models_refuse_to_run() -> None:
    g = unde.graphs.ring(10)
    for name in ("PM-045", "PM-046", "Voter", "DeGroot"):
        with pytest.raises(KeyError):
            unde.simulate(name, g)


def test_model_lookup_and_search() -> None:
    assert unde.models.get("sir").id == "PM-003"
    assert unde.models.get("PM-020").name == "Watts Cascade"
    hits = unde.models.search(engine="E2", implemented_only=True)
    assert {h.id for h in hits} == {"PM-015", "PM-019", "PM-020", "PM-090", "PM-102", "PM-136", "PM-226",
                                   "PM-253", "PM-103", "PM-016", "PM-017", "PM-018", "PM-021",
                                   "PM-056", "PM-138",
                                   # registry batch B04 (E2)
                                   "PM-419", "PM-430", "PM-480", "PM-499", "PM-518", "PM-523",
                                   "PM-562", "PM-563"}
    assert len(unde.models.search()) == 579


# ---------------------------------------------------------------- substrate
def test_graph_construction_and_symmetry() -> None:
    g = unde.StaticGraph.from_edges(4, [0, 1, 1, 2, 2], [1, 2, 2, 3, 2])  # duplicate + self-loop
    assert g.n_edges == 3 and not g.directed
    assert g.out_degree.tolist() == [1, 2, 2, 1]
    a = g.to_scipy().toarray()
    assert np.array_equal(a, a.T)
    d = unde.StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True)
    assert d.out_degree.tolist() == [1, 1, 0] and d.in_degree.tolist() == [0, 1, 1]


def test_generators_are_seeded() -> None:
    a = unde.graphs.erdos_renyi(500, 6, seed=1)
    b = unde.graphs.erdos_renyi(500, 6, seed=1)
    c = unde.graphs.erdos_renyi(500, 6, seed=2)
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    assert a.n_edges == 1500
    assert unde.graphs.random_regular(100, 4, seed=0).out_degree.tolist() == [4] * 100
    assert unde.graphs.complete(6).n_edges == 15
    assert unde.graphs.from_spec(a.spec.to_dict()).fingerprint() == a.fingerprint()


def test_networkx_round_trip() -> None:
    import networkx as nx

    g = unde.graphs.watts_strogatz(60, 4, 0.3, seed=3)
    back = unde.graphs.from_networkx(unde.graphs.to_networkx(g))
    assert back.fingerprint() == g.fingerprint()
    assert nx.number_of_edges(unde.graphs.to_networkx(g)) == g.n_edges


# ---------------------------------------------------------------- RNG
def test_splitmix_and_xoshiro_reference_vectors() -> None:
    """splitmix64 seeded with 0 gives the published first outputs; xoshiro256++
    is checked against a plain-Python implementation of the reference code."""
    mask = (1 << 64) - 1

    def splitmix(x: int) -> tuple[int, int]:
        x = (x + 0x9E3779B97F4A7C15) & mask
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return x, z ^ (z >> 31)

    x, first = splitmix(0)
    assert first == 0xE220A8397B1DCDAF
    s = []
    x = 12345
    for _ in range(4):
        x, out = splitmix(x)
        s.append(out)

    def rotl(v: int, k: int) -> int:
        return ((v << k) | (v >> (64 - k))) & mask

    def xoshiro(s: list[int]) -> int:
        result = (rotl((s[0] + s[3]) & mask, 23) + s[0]) & mask
        t = (s[1] << 17) & mask
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)
        return result

    state = seed_state(np.uint64(12345))
    assert [int(v) for v in state] == s
    for _ in range(20):
        assert int(next_u64(state)) == xoshiro(s)


def test_derived_seeds_are_prefix_stable_and_distinct() -> None:
    a, b = derive_seeds(7, 10), derive_seeds(7, 1000)
    assert np.array_equal(a, b[:10])
    assert np.unique(b).size == 1000
    assert not np.array_equal(derive_seeds(8, 10), a)


# ---------------------------------------------------------------- reproducibility
CASES = [
    ("SIR", {"beta": 0.5}, {}),
    ("SIS", {"beta": 0.4}, {"max_time": 5.0}),
    ("SEIRS", {"beta": 0.6, "sigma": 1.0, "omega": 0.3}, {"max_time": 5.0}),
    ("Independent Cascade", {"p": 0.3}, {}),
    ("Linear Threshold", {}, {}),
    ("Watts Cascade", {"phi": 0.2}, {}),
    ("Random walk", {}, {"max_steps": 200}),
]


@pytest.mark.parametrize(("model", "params", "stop"), CASES)
def test_same_seed_same_result_and_ensemble_member_equals_single_run(
    model: str, params: dict[str, float], stop: dict[str, float]
) -> None:
    g = unde.graphs.watts_strogatz(300, 6, 0.2, seed=1)
    e1 = unde.ensemble(model, g, params, n=16, initial=2 if model != "Random walk" else 1,
                       seed=99, **stop)  # type: ignore[arg-type]
    e2 = unde.ensemble(model, g, params, n=16, initial=2 if model != "Random walk" else 1,
                       seed=99, **stop)  # type: ignore[arg-type]
    for k in e1.scalars:
        assert np.array_equal(e1.scalars[k], e2.scalars[k]), k
    key = "final_node" if model == "Random walk" else "cascade_size"
    for r in (0, 5, 15):
        one = unde.simulate(model, g, params, initial=2 if model != "Random walk" else 1, seed=99,
                            realisation=r, **stop)  # type: ignore[arg-type]
        assert one.scalars[key] == e1.scalars[key][r]
    other = unde.ensemble(model, g, params, n=16, initial=2 if model != "Random walk" else 1,
                          seed=100, **stop)  # type: ignore[arg-type]
    assert any(not np.array_equal(e1.scalars[k], other.scalars[k]) for k in e1.scalars)


def test_results_do_not_depend_on_thread_count() -> None:
    import numba

    g = unde.graphs.erdos_renyi(2000, 8, seed=1)
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        a = unde.ensemble("SIR", g, beta=0.3, n=32, seed=5)
    finally:
        numba.set_num_threads(before)
    b = unde.ensemble("SIR", g, beta=0.3, n=32, seed=5)
    for k in a.scalars:
        assert np.array_equal(a.scalars[k], b.scalars[k])


# ---------------------------------------------------------------- stopping
def test_non_terminating_models_stop_on_limits() -> None:
    g = unde.graphs.complete(50)
    run = unde.simulate("SIS", g, beta=1.0, initial=5, seed=1, max_time=3.0)
    assert run.stop_reason == "time-limit" and run.t[-1] == 3.0
    run = unde.simulate("SIS", g, beta=1.0, initial=5, seed=1, max_steps=100)
    assert run.stop_reason == "step-limit" and run.scalars["n_events"] == 100
    run = unde.simulate("Random walk", g, seed=1, max_steps=50)
    assert run.stop_reason == "step-limit" and run.scalars["duration"] == 50
    with pytest.raises(ValueError, match="max_time"):
        unde.simulate("Graph Laplacian diffusion", g)


# ---------------------------------------------------------------- results
def test_single_run_record_is_self_consistent() -> None:
    g = unde.graphs.erdos_renyi(500, 8, seed=2)
    run = unde.simulate("SIR", g, beta=0.5, initial=3, seed=4)
    n = g.n_nodes
    assert np.all(run.series["S"] + run.series["I"] + run.series["R"] == n)
    assert run.series["I"][0] == 3 and run.series["I"][-1] == 0
    ev = run.events
    assert np.all(np.diff(ev["t"]) >= 0) and ev["t"].size == run.scalars["n_events"]
    first = run.node["first_activation_time"]
    assert np.count_nonzero(~np.isnan(first)) == run.scalars["cascade_size"] == run.scalars["final_R"]
    assert run.observe("attack_rate") == run.scalars["cascade_size"] / n
    assert set(run.observe("prevalence")) == {"S", "I", "R"}
    # replaying the event stream from the initial states gives the final states
    state = run.node["initial_state"].copy()
    for node, a, b in zip(ev["node"], ev["from"], ev["to"], strict=True):
        assert state[node] == a
        state[node] = b
    assert np.array_equal(state, run.node["final_state"])


def test_save_load_and_rerun(tmp_path: Path) -> None:
    g = unde.graphs.erdos_renyi(400, 6, seed=3)
    run = unde.simulate("SIR", g, beta=0.5, initial=2, seed=11)
    back = unde.RunResult.load(run.save(tmp_path / "run"))
    assert back.config == run.config and back.scalars == run.scalars
    assert np.array_equal(back.series["I"], run.series["I"])
    again = unde.rerun(back.config)
    assert isinstance(again, unde.RunResult)
    assert np.array_equal(again.events["t"], run.events["t"])
    for key in ("unde", "numpy", "numba", "python", "registry_sha256"):
        assert back.provenance[key]

    ens = unde.ensemble("SIR", g, beta=0.5, n=20, seed=11, max_time=10.0, keep_series=True)
    eb = unde.EnsembleResult.load(ens.save(tmp_path / "ens"))
    assert np.array_equal(eb.scalars["cascade_size"], ens.scalars["cascade_size"])
    assert eb.series["I"].shape == ens.series["I"].shape == (20, ens.t.size)
    again_e = unde.rerun(eb.config)
    assert isinstance(again_e, unde.EnsembleResult)
    assert np.array_equal(again_e.scalars["cascade_size"], ens.scalars["cascade_size"])
    x, p = ens.ccdf("cascade_size")
    assert p[0] == 1.0 and np.all(np.diff(p) < 0) and np.all(np.diff(x) > 0)


def test_exported_python_snippet_runs(tmp_path: Path) -> None:
    import subprocess
    import sys

    g = unde.graphs.erdos_renyi(300, 6, seed=3)
    run = unde.simulate("Independent Cascade", g, p=0.3, initial=2, seed=11)
    script = tmp_path / "repro.py"
    script.write_text(unde.to_python(run.config))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert f"cascade_size={run.scalars['cascade_size']}" in out.stdout
    with pytest.raises(ValueError, match="fingerprint"):
        unde.rerun(run.config, unde.graphs.erdos_renyi(300, 6, seed=4))
