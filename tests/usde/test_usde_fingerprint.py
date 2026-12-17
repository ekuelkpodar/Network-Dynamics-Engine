"""WP-S1: the structure fingerprint (usde.structure), its distance, API and CLI."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from unde.api import create_app
from unde.substrates.generators import barabasi_albert, complete, erdos_renyi, ring, star
from unde.substrates.static import StaticGraph
from usde.benchmarks.fingerprint import EXACT_CASES, exact_checks
from usde.discovery.base import Cancelled, RunContext
from usde.schemas import StructureFingerprint
from usde.structure import (
    compute_fingerprint,
    ensemble_spread,
    fingerprint_distance,
    motifs,
    pattern_vector,
)
from usde.structure._graph import to_igraph
from usde.structure.fingerprint import to_markdown


# ------------------------------------------------------------------ closed forms
@pytest.mark.parametrize(("kind", "n"), [*EXACT_CASES, ("ring", 12), ("ring", 51), ("complete", 8), ("star", 10)])
def test_usde_fingerprint_closed_forms(kind: str, n: int) -> None:
    row, fp = exact_checks(kind, n)
    assert len(row.checks) >= 11
    assert row.failed == [], [(c.name, c.expected, c.got) for c in row.failed]
    assert fp.paths_exact and fp.n_components == 1


def test_usde_fingerprint_ring_has_undefined_assortativity_and_a_warning() -> None:
    fp = compute_fingerprint(ring(20), n_null=0, n_boot=0)
    assert fp.degree_assortativity is None
    assert "constant-degree" in [w.code for w in fp.warnings]
    assert fp.kcore_histogram == {"2": 20}
    assert any("n_null >= 2" in c for c in fp.cannot_assess)


def test_usde_fingerprint_complete_graph_is_one_community() -> None:
    fp = compute_fingerprint(complete(12), n_null=0, n_boot=0)
    assert fp.n_communities == 1 and fp.modularity == pytest.approx(0.0, abs=1e-12)
    assert fp.clustering_spectrum == {"11": pytest.approx(1.0)}


def test_usde_fingerprint_sparse_spectral_solvers_match_dense() -> None:
    """Above the dense limit (1,500 nodes): ARPACK for the adjacency, LOBPCG for the Laplacian."""
    from scipy.sparse.csgraph import connected_components

    from usde.structure.fingerprint import DENSE_MAX_N, _adjacency_spectrum, _algebraic_connectivity
    from usde.structure.netlsd import undirected_adjacency

    for g in (barabasi_albert(2000, 3, seed=0), erdos_renyi(2000, 12, seed=1), ring(1600)):
        a = undirected_adjacency(g)
        assert connected_components(a)[0] == 1
        assert a.shape[0] > DENSE_MAX_N
        dense = a.toarray()
        ev = np.linalg.eigvalsh(dense)
        lap = np.linalg.eigvalsh(np.diag(dense.sum(axis=1)) - dense)
        l1, l2 = _adjacency_spectrum(a)
        assert l1 == pytest.approx(ev[-1], rel=1e-9) and l2 == pytest.approx(ev[-2], rel=1e-9)
        lam2, how = _algebraic_connectivity(a, 1)
        assert how.startswith("LOBPCG") and lam2 == pytest.approx(lap[1], rel=1e-7)


# ------------------------------------------------------------------ subgraph counts
def test_usde_fingerprint_three_node_counts() -> None:
    n = 9
    for g, tri, open_ in ((complete(n), math.comb(n, 3), 0), (star(n), 0, math.comb(n - 1, 2)), (ring(n), 0, n)):
        c = motifs.undirected3_counts(to_igraph(g))
        assert c.tolist() == [open_, tri]


def test_usde_fingerprint_four_node_counts() -> None:
    by_name = dict(zip([name for _, name in motifs.UNDIRECTED_4], motifs.undirected4_counts(to_igraph(complete(5))),
                       strict=True))
    assert by_name["4-clique"] == 5 and sum(by_name.values()) == 5
    by_name = dict(zip([name for _, name in motifs.UNDIRECTED_4], motifs.undirected4_counts(to_igraph(star(8))),
                       strict=True))
    assert by_name["3-star"] == math.comb(7, 3) and sum(by_name.values()) == math.comb(7, 3)
    # the ring C_6 has 6 induced 4-node paths and nothing else
    by_name = dict(zip([name for _, name in motifs.UNDIRECTED_4], motifs.undirected4_counts(to_igraph(ring(6))),
                       strict=True))
    assert by_name["path"] == 6 and sum(by_name.values()) == 6


def test_usde_fingerprint_directed_triads_hand_counted() -> None:
    # 0->1->2->0 is a cycle (030C); with 3->0: {0,1,3} is 3->0->1 (021C), {0,2,3} is 3->0<-2 (021U);
    # {1,2,3} holds one arc only (012, not connected)
    g = StaticGraph.from_edges(4, [0, 1, 2, 3], [1, 2, 0, 0], directed=True)
    counts = dict(zip(motifs.CONNECTED_TRIADS, motifs.triad_counts(to_igraph(g)), strict=True))
    assert counts == {**dict.fromkeys(motifs.CONNECTED_TRIADS, 0.0), "030C": 1.0, "021C": 1.0, "021U": 1.0}


def test_usde_fingerprint_z_is_none_where_the_null_does_not_vary_and_sp_has_unit_norm() -> None:
    sp = motifs.profile_from("undirected-3", motifs.UNDIRECTED_3, np.array([5.0, 3.0]),
                             np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]]), 3, 10.0, 0)
    assert sp.z[0] is None and sp.sp[0] is None
    assert sp.z[1] == pytest.approx(1.0) and sp.sp[1] == pytest.approx(1.0)
    fp = compute_fingerprint(barabasi_albert(300, 3, seed=1), n_null=10, n_boot=0)
    kinds = [s.kind for s in fp.significance]
    assert kinds == ["undirected-3", "undirected-4"]
    for s in fp.significance:
        v = np.array([x for x in s.sp if x is not None])
        assert np.linalg.norm(v) == pytest.approx(1.0)
        assert s.n_null == 10 and s.seed == 0 and s.null_model == "degree-preserving rewiring"


def test_usde_fingerprint_directed_graph() -> None:
    from unde.substrates.generators import directed_random

    fp = compute_fingerprint(directed_random(200, 4, seed=3), n_null=5, n_boot=0)
    assert fp.directed and fp.in_degree is not None and fp.out_degree is not None
    assert [s.kind for s in fp.significance] == ["directed-triads"]
    assert len(fp.significance[0].classes) == 13
    assert any("directed 4-node motifs" in x for x in fp.not_run)


def test_usde_fingerprint_graphlet_budget_is_reported_not_sampled() -> None:
    fp = compute_fingerprint(barabasi_albert(300, 3, seed=1), n_null=2, n_boot=0, graphlet_budget=10.0)
    assert [s.kind for s in fp.significance] == ["undirected-3"]
    assert any(x.startswith("4-node graphlets: estimated work") for x in fp.not_run)


def test_usde_fingerprint_weighted_graph_warns() -> None:
    g = StaticGraph.from_edges(5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 0], weights=[1.0, 2.0, 3.0, 4.0, 5.0])
    fp = compute_fingerprint(g, n_null=0, n_boot=0)
    assert fp.weighted and "weights-ignored" in [w.code for w in fp.warnings]
    assert fp.spectral_radius == pytest.approx(2.0)


def test_usde_fingerprint_disconnected_graph() -> None:
    g = StaticGraph.from_edges(8, [0, 1, 2, 4, 5, 6], [1, 2, 0, 5, 6, 4])  # two triangles, two isolated nodes
    fp = compute_fingerprint(g, n_null=0, n_boot=0)
    assert fp.algebraic_connectivity == 0.0
    assert fp.n_components == 4 and fp.largest_component == 3
    assert "disconnected" in [w.code for w in fp.warnings]
    assert fp.heat_trace is not None and fp.heat_trace.n_zero_deflated == 4


# ------------------------------------------------------------------ reproducibility
def _strip(fp: StructureFingerprint) -> dict:
    d = fp.model_dump(mode="json")
    d.pop("seconds")
    return d


def test_usde_fingerprint_same_seed_same_record() -> None:
    g = barabasi_albert(400, 3, seed=2)
    a = compute_fingerprint(g, seed=5, n_null=6, n_boot=20)
    b = compute_fingerprint(g, seed=5, n_null=6, n_boot=20)
    assert _strip(a) == _strip(b)
    c = compute_fingerprint(g, seed=6, n_null=6, n_boot=20)
    assert c.significance[0].null_mean != a.significance[0].null_mean
    # seed-free patterns do not move
    for key in ("spectral_radius", "algebraic_connectivity", "average_clustering", "transitivity", "max_core",
                "degree_assortativity", "heat_trace"):
        assert getattr(c, key) == getattr(a, key), key


_SUBPROCESS = """
import json, sys
from unde.substrates.generators import barabasi_albert
from usde.structure import compute_fingerprint
fp = compute_fingerprint(barabasi_albert(2500, 3, seed=4), seed=1, n_null=4, n_boot=10)
d = fp.model_dump(mode="json"); d.pop("seconds")
sys.stdout.write(json.dumps(d))
"""


def _close(a: object, b: object, path: str = "") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert b == pytest.approx(a, rel=1e-9, abs=1e-12), path
    else:
        assert a == b, path


def test_usde_fingerprint_same_across_blas_thread_counts() -> None:
    """2,500 nodes: above the exact-eigenvalue limit, so eigsh and the interpolation run."""
    out = []
    for threads in ("1", "4"):
        env = {**os.environ, "OPENBLAS_NUM_THREADS": threads, "OMP_NUM_THREADS": threads,
               "MKL_NUM_THREADS": threads}
        r = subprocess.run([sys.executable, "-c", _SUBPROCESS], env=env, capture_output=True, text=True, timeout=600,
                           check=True)
        out.append(json.loads(r.stdout))
    assert out[0]["heat_trace"]["method"].startswith("interpolated")
    _close(out[0], out[1])


# ------------------------------------------------------------------ distance
def _fps() -> list[StructureFingerprint]:
    return [compute_fingerprint(erdos_renyi(150, 6, seed=s), n_null=4, n_boot=0) for s in range(4)]


def test_usde_fingerprint_distance_properties() -> None:
    fps = _fps()
    spread = ensemble_spread(fps)
    a, b = fps[0], compute_fingerprint(barabasi_albert(150, 3, seed=0), n_null=4, n_boot=0)
    assert fingerprint_distance(a, a, spread) == 0.0
    assert fingerprint_distance(a, b, spread) == pytest.approx(fingerprint_distance(b, a, spread))
    doubled = {k: 2 * v for k, v in spread.items()}
    assert fingerprint_distance(a, b, doubled) == pytest.approx(fingerprint_distance(a, b, spread) / 2)
    # a BA graph is further from the ER ensemble than another ER member
    assert fingerprint_distance(a, b, spread) > fingerprint_distance(a, fps[1], spread)
    d, used, skipped = fingerprint_distance(a, b, spread, details=True)
    assert 0 < d < 100 and "spectral_radius_per_mean_degree" in used and set(used).isdisjoint(skipped)
    key = "spectral_radius_per_mean_degree"
    w = dict.fromkeys(spread, 0.0) | {key: 1.0}
    only = fingerprint_distance(a, b, spread, w)
    va, vb = pattern_vector(a), pattern_vector(b)
    assert only == pytest.approx(abs(va[key] - vb[key]) / spread[key])
    # a pattern constant over the ensemble gets the relative floor, not a vanishing spread
    assert spread["mean_degree"] == pytest.approx(0.01 * 6.0)
    with pytest.raises(ValueError, match="share no defined pattern"):
        fingerprint_distance({"x": 1.0}, {"y": 1.0}, {"x": 1.0, "y": 1.0})
    with pytest.raises(ValueError, match="at least two"):
        ensemble_spread(fps[:1])


# ------------------------------------------------------------------ refusals
def test_usde_fingerprint_refusals() -> None:
    with pytest.raises(ValueError, match="at least 3 nodes"):
        compute_fingerprint(StaticGraph.from_edges(2, [0], [1]))
    with pytest.raises(ValueError, match="at least one edge"):
        compute_fingerprint(StaticGraph.from_edges(5, [], []))
    with pytest.raises(ValueError, match="backend"):
        compute_fingerprint(ring(10), backend="other")
    with pytest.raises(ValueError, match="n_null"):
        compute_fingerprint(ring(10), n_null=-1)
    with pytest.raises(Cancelled):
        compute_fingerprint(ring(10), ctx=RunContext(cancelled=lambda: True))
    seen: list[float] = []
    compute_fingerprint(ring(10), n_null=3, ctx=RunContext(progress=lambda f, m: seen.append(f)))
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)


# ------------------------------------------------------------------ API and CLI
_EDGES = "".join(f"{u} {v}\n" for u, v in zip(*np.nonzero(np.triu(
    np.asarray(to_igraph(barabasi_albert(120, 2, seed=0)).get_adjacency().data))), strict=True)).encode()


def test_usde_fingerprint_api(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path))
    assert client.post("/api/usde/datasets?filename=g.edgelist&dataset_id=ba-graph", content=_EDGES).status_code == 200
    r = client.get("/api/usde/datasets/ba-graph/fingerprint?n_null=4")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cached"] is False and body["n_nodes"] == 120 and body["settings"]["n_null"] == 4
    again = client.get("/api/usde/datasets/ba-graph/fingerprint?n_null=4").json()
    assert again["cached"] is True and again["graph_hash"] == body["graph_hash"]
    assert client.get("/api/usde/datasets/ba-graph/fingerprint?n_null=5").json()["cached"] is False
    files = sorted((tmp_path / "usde" / "fingerprints").glob("*.json")) or sorted(tmp_path.rglob("fingerprints/*.json"))
    assert len(files) == 2
    files[0].write_text("{not json")  # a damaged cache file is recomputed, not served
    assert {client.get(f"/api/usde/datasets/ba-graph/fingerprint?n_null={k}").status_code for k in (4, 5)} == {200}
    client.post("/api/usde/datasets?filename=t.csv&dataset_id=table-data", content=b"x,y\n1,2\n3,4\n5,6\n")
    r = client.get("/api/usde/datasets/table-data/fingerprint")
    assert r.status_code == 422 and "not a network" in r.text
    assert client.get("/api/usde/datasets/no-such/fingerprint").status_code == 404
    assert client.get("/api/usde/datasets/ba-graph/fingerprint?n_null=999").status_code == 422


def test_usde_fingerprint_cli(tmp_path: Path) -> None:
    from usde.cli import app

    p = tmp_path / "g.edgelist"
    p.write_bytes(_EDGES)
    runner = CliRunner()
    r = runner.invoke(app, ["dataset", "import", str(p), "--id", "ba-graph", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["dataset", "profile", "ba-graph", "--n-null", "3", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "Structure fingerprint" in r.output and "open triad" in r.output
    r = runner.invoke(app, ["dataset", "profile", "ba-graph", "--no-fingerprint", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0 and "Structure fingerprint" not in r.output
    r = runner.invoke(app, ["dataset", "fingerprint", "ba-graph", "--n-null", "3", "--json", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    fp = StructureFingerprint.model_validate_json(r.output)
    assert fp.n_nodes == 120 and fp.settings["n_null"] == 3


def test_usde_fingerprint_markdown_has_every_section() -> None:
    fp = compute_fingerprint(barabasi_albert(300, 3, seed=0), n_null=3, n_boot=10)
    md = to_markdown(fp)
    for part in ("total degree", "spectral radius", "rich club", "undirected-3", "undirected-4", "NetLSD"):
        assert part in md, part


# ------------------------------------------------------------------ speed
@pytest.mark.slow
@pytest.mark.parametrize("make", [lambda: barabasi_albert(20_000, 5, seed=0), lambda: erdos_renyi(20_000, 10, seed=0)],
                         ids=["barabasi-albert", "erdos-renyi"])
def test_usde_fingerprint_1e5_edges_within_the_stated_time(make: object) -> None:
    """D-21 states the limit for about 1e5 edges with default settings (measured: BA 75 s, ER 138 s)."""
    g = make()  # type: ignore[operator]
    t = time.perf_counter()
    fp = compute_fingerprint(g)
    elapsed = time.perf_counter() - t
    assert fp.n_edges > 99_000
    assert elapsed < STATED_SECONDS_1E5, fp.seconds


#: the time limit for about 1e5 edges stated in docs/USDE_DECISIONS.md (D-21), one BLAS thread
STATED_SECONDS_1E5 = 300.0
