"""Profiling: column statistics, findings, correlations, time structure, networks."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from usde.ingestion import read
from usde.profiling import DataProfile, fisher_g_pvalue, profile
from usde.schemas import ReaderConfig


def _load(df: pd.DataFrame, **cfg: object):
    return read(df.to_csv(index=False).encode(), "d.csv", ReaderConfig(**cfg))  # type: ignore[arg-type]


def _codes(p: DataProfile) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for f in p.findings:
        out.setdefault(f.code, []).append(f.columns)
    return out


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 200
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "const": 7.0, "x_copy": 3.0 * x - 2.0, "z": z,
                       "y": 2.0 * x + z + rng.normal(scale=0.1, size=n),
                       "code": [f"id{i}" for i in range(n)]})
    df.loc[:9, "z"] = np.nan  # ten missing values
    df.loc[50, "z"] = 40.0  # an outlier
    return df


def test_table_findings() -> None:
    p = profile(_load(_table()))
    codes = _codes(p)
    assert ["const"] in codes["constant"]
    assert ["x", "x_copy"] in codes["leakage"]
    assert ["z"] in codes["missing-values"]
    assert ["z"] in codes["outliers"]
    assert ["code"] in codes["identifier-like"]
    col = {c.name: c for c in p.columns}
    assert col["z"].missing == 10 and col["z"].count == 190
    assert col["z"].n_outliers is not None and col["z"].n_outliers >= 1
    assert col["const"].sd == 0.0 and col["const"].n_outliers is None
    assert col["x"].mean == pytest.approx(float(_table()["x"].mean()))


def test_correlations_bh_and_vif() -> None:
    p = profile(_load(_table()))
    pairs = {(c.a, c.b): c for c in p.correlations}
    xy = pairs[("x", "y")]
    assert xy.pearson_r is not None and xy.pearson_r > 0.8
    assert xy.pearson_q is not None and xy.pearson_p is not None and xy.pearson_q >= xy.pearson_p
    assert p.vif["x"] is None or p.vif["x"] > 1e6  # x and x_copy are collinear
    assert "multicollinearity" in _codes(p)
    md = p.to_markdown()
    assert "## Findings" in md and "leakage" in md


def test_missingness_and_caps() -> None:
    df = pd.DataFrame({f"c{i}": np.arange(30.0) * (i + 1) + np.sin(np.arange(30.0) * i)
                       for i in range(52)})
    df["c0"] = np.where(np.arange(30) < 20, np.nan, 1.0 + np.arange(30))
    p = profile(_load(df))
    assert any(f.code == "high-missingness" and f.severity == "serious" for f in p.findings)
    assert any("beyond the first 50" in s for s in p.not_run)


def test_periodicity_detected_on_regular_sine() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(400.0) * 0.5
    df = pd.DataFrame({"t": t, "y": np.sin(2 * np.pi * t / 10.0) + 0.3 * rng.normal(size=t.size),
                       "noise": rng.normal(size=t.size)})
    p = profile(_load(df))
    assert p.kind == "time-series" and p.time is not None
    assert p.time.regular and p.time.n_gaps == 0
    per = {q.column: q for q in p.time.periodicity}
    assert per["y"].significant and per["y"].period == pytest.approx(10.0, rel=0.05)
    assert not per["noise"].significant
    assert p.time.autocorrelation["y"][0] is not None
    assert any(r.engine_id == "D12" for r in p.recommendations)
    assert not any("periodicity" in s for s in p.cannot_assess)


def test_periodicity_refused_on_irregular_sampling() -> None:
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.exponential(1.0, size=300))
    df = pd.DataFrame({"time": t, "y": np.sin(t)})
    p = profile(_load(df))
    assert p.time is not None and not p.time.regular
    assert p.time.periodicity == []
    assert any("periodicity" in s and "irregular" in s for s in p.cannot_assess)


def test_gaps_and_drift() -> None:
    t = np.concatenate([np.arange(50.0), 100.0 + np.arange(50.0)])
    y = np.concatenate([np.zeros(50), np.ones(50) * 5.0]) + np.linspace(0, 0.1, 100)
    p = profile(_load(pd.DataFrame({"time": t, "y": y})))
    assert p.time is not None and p.time.n_gaps == 1 and p.time.gap_rows == [50]
    assert p.time.drift["y"] is not None and p.time.drift["y"] > 1.0
    assert "drift" in _codes(p) and "gaps" in _codes(p)


def test_fisher_g_pvalue_calibrated() -> None:
    rng = np.random.default_rng(3)
    n, m = 101, 50
    gs = []
    for _ in range(2000):
        x = rng.normal(size=n)
        spec = np.abs(np.fft.rfft(x - x.mean())[1:m + 1]) ** 2
        gs.append(spec.max() / spec.sum())
    ps = np.array([fisher_g_pvalue(g, m) for g in gs])
    # under the null the p-values are uniform: 5 % below 0.05 (binomial sd about 0.5 %)
    assert abs(float((ps < 0.05).mean()) - 0.05) < 0.02


def test_network_two_triangles() -> None:
    edges = b"0 1\n1 2\n0 2\n3 4\n4 5\n3 5\n2 3\n"
    loaded = read(edges, "g.edgelist", ReaderConfig())
    p = profile(loaded)
    net = p.network
    assert net is not None and p.kind == "network"
    g = nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    assert net.n_nodes == 6 and net.n_edges == 7
    assert net.density == pytest.approx(nx.density(g))
    assert net.n_components == 1 and net.largest_component == 6
    assert net.average_clustering == pytest.approx(nx.average_clustering(g))
    assert net.degree_assortativity == pytest.approx(nx.degree_assortativity_coefficient(g))
    assert net.n_communities == 2 and net.community_sizes == [3, 3]
    assert net.modularity == pytest.approx(
        nx.community.modularity(g, [{0, 1, 2}, {3, 4, 5}]))
    assert {r.engine_id for r in p.recommendations} >= {"D16"}
    again = profile(loaded)
    assert again.network == net  # deterministic with the default seed


def test_recommendation_availability_follows_catalogue() -> None:
    from usde.discovery.catalogue import catalogue

    status = {s.id: s.status for s in catalogue()}
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
    p = profile(_load(df))
    for r in p.recommendations:
        if r.engine_id is not None:
            assert r.available == (status.get(r.engine_id) == "implemented")
    assert any(r.engine_id == "D11" for r in p.recommendations)


def test_array_profile() -> None:
    import io

    buf = io.BytesIO()
    np.save(buf, np.arange(24.0).reshape(2, 3, 4))
    p = profile(read(buf.getvalue(), "a.npy", ReaderConfig()))
    assert p.kind == "array" and p.columns[0].count == 24
    assert p.cannot_assess


def test_correlations_match_scipy() -> None:
    from scipy import stats

    df = _table()
    p = profile(_load(df))
    pairs = {(c.a, c.b): c for c in p.correlations}
    for a, b in [("x", "y"), ("x", "z"), ("z", "y")]:
        m = df[a].notna() & df[b].notna()
        pr = stats.pearsonr(df.loc[m, a], df.loc[m, b])
        sr = stats.spearmanr(df.loc[m, a], df.loc[m, b])
        got = pairs[(a, b)]
        assert got.n == int(m.sum())
        assert got.pearson_r == pytest.approx(pr.statistic, abs=1e-10)
        assert got.pearson_p == pytest.approx(pr.pvalue, rel=1e-6, abs=1e-300)
        assert got.spearman_r == pytest.approx(sr.statistic, abs=1e-10)
        assert got.spearman_p == pytest.approx(sr.pvalue, rel=1e-6, abs=1e-300)
