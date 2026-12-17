"""D24 ABC: rejection and SMC on a conjugate toy problem, the regression adjustment, priors, the table cache."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from usde.discovery.base import Cancelled, RunContext
from usde.inference.likelihood_free.abc import (
    definition_key,
    mad_scale,
    reference_table,
    rejection,
    summarise,
    weighted_quantile,
)
from usde.inference.likelihood_free.priors import Marginal, Prior, prior_from_bounds
from usde.inference.likelihood_free.smc import abc_smc

N_OBS = 20
#: the exact posterior of a normal mean (known sd 1, flat prior on a wide range) given the sample mean
X_OBS = 1.3
SD_EXACT = 1.0 / np.sqrt(N_OBS)
PRIOR = Prior((Marginal("theta", -5.0, 5.0),))


def sim(theta: np.ndarray, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).normal(theta[0], 1.0, N_OBS)
    return np.array([x.mean()])


def _fails_sometimes(theta: np.ndarray, seed: int) -> np.ndarray:
    if seed % 7 == 0:
        raise ValueError("boom")
    if seed % 11 == 0:
        return np.array([np.nan])
    return sim(theta, seed)


@pytest.fixture(scope="module")
def table():  # type: ignore[no-untyped-def]
    return reference_table(sim, PRIOR, 20000, seed=0)


def test_usde_sbi_rejection_matches_the_exact_posterior(table) -> None:  # type: ignore[no-untyped-def]
    post = rejection(table, np.array([X_OBS]), accept_fraction=0.005)
    assert post.n == 100 and post.method == "abc-rejection" and post.tolerance is not None
    s = summarise(post, PRIOR, 0)["parameters"]["theta"]
    assert s["mean"] == pytest.approx(X_OBS, abs=0.08)
    assert s["sd"] == pytest.approx(SD_EXACT, rel=0.25)
    assert s["q2.5"] < X_OBS < s["q97.5"]
    adj = rejection(table, np.array([X_OBS]), accept_fraction=0.05, adjust=True)
    sa = summarise(adj, PRIOR, 0)["parameters"]["theta"]
    raw = summarise(rejection(table, np.array([X_OBS]), accept_fraction=0.05), PRIOR, 0)["parameters"]["theta"]
    # with a wide acceptance the adjustment removes most of the extra width (Beaumont et al. 2002)
    assert abs(sa["sd"] - SD_EXACT) < abs(raw["sd"] - SD_EXACT)
    assert adj.method.endswith("regression adjustment") and np.all((adj.unit >= 0) & (adj.unit <= 1))


def test_usde_sbi_rejection_is_deterministic_and_refuses_bad_input(table) -> None:  # type: ignore[no-untyped-def]
    again = reference_table(sim, PRIOR, 20000, seed=0)
    assert np.array_equal(again.unit, table.unit) and np.array_equal(again.summaries, table.summaries)
    other = reference_table(sim, PRIOR, 200, seed=1)
    assert not np.array_equal(other.unit, table.unit[:200])
    with pytest.raises(ValueError, match="accept_fraction"):
        rejection(table, np.array([1.0]), accept_fraction=0.0)
    with pytest.raises(ValueError, match="entries"):
        rejection(table, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="not finite"):
        rejection(table, np.array([np.nan]))
    with pytest.raises(ValueError, match="at least 10"):
        reference_table(sim, PRIOR, 5)


def test_usde_sbi_failed_simulations_are_dropped_and_counted() -> None:
    t = reference_table(_fails_sometimes, PRIOR, 300, seed=0)
    assert t.n_failed > 0 and t.n + t.n_failed == 300 and np.all(np.isfinite(t.summaries))


def test_usde_sbi_reference_table_cache(tmp_path: Path) -> None:
    definition = {"model": "toy normal mean", "n_obs": N_OBS}
    t1 = reference_table(sim, PRIOR, 500, seed=0, definition=definition, cache_dir=tmp_path)
    assert not t1.cached and len(t1.key) == 64
    path = tmp_path / f"{t1.key}.npz"
    assert path.exists()
    t2 = reference_table(sim, PRIOR, 500, seed=0, definition=definition, cache_dir=tmp_path)
    assert t2.cached and np.array_equal(t1.summaries, t2.summaries)
    # a different definition is a different file
    t3 = reference_table(sim, PRIOR, 500, seed=0, definition={**definition, "n_obs": 21}, cache_dir=tmp_path)
    assert not t3.cached and t3.key != t1.key
    # an altered array no longer matches its digest: rebuilt, not trusted
    with np.load(path, allow_pickle=False) as z:
        meta, unit, summ = str(z["meta"]), z["unit"].copy(), z["summaries"].copy()
    summ[0, 0] += 1.0
    np.savez(path, unit=unit, summaries=summ, meta=np.array(meta))
    t4 = reference_table(sim, PRIOR, 500, seed=0, definition=definition, cache_dir=tmp_path)
    assert not t4.cached and np.array_equal(t4.summaries, t1.summaries)
    # a damaged file is rebuilt
    path.write_bytes(b"not an npz file")
    assert not reference_table(sim, PRIOR, 500, seed=0, definition=definition, cache_dir=tmp_path).cached
    # an object (pickled) array is refused by allow_pickle=False and rebuilt
    np.savez(path, unit=np.array([object()], dtype=object), summaries=summ, meta=np.array(meta))
    assert not reference_table(sim, PRIOR, 500, seed=0, definition=definition, cache_dir=tmp_path).cached
    # the metadata repeats the definition with the prior, n and seed
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["meta"]))
    assert m["definition"]["model"] == "toy normal mean" and m["definition"]["n"] == 500
    assert definition_key(m["definition"]) == t1.key


def test_usde_sbi_smc_matches_the_exact_posterior() -> None:
    post = abc_smc(sim, PRIOR, np.array([X_OBS]), n_particles=500, seed=0)
    s = summarise(post, PRIOR, 0)["parameters"]["theta"]
    assert s["mean"] == pytest.approx(X_OBS, abs=0.08)
    assert s["sd"] == pytest.approx(SD_EXACT, rel=0.3)
    gens = post.info["generations"]
    assert len(gens) >= 3 and all(b["tolerance"] < a["tolerance"] for a, b in pairwise(gens[1:]))
    again = abc_smc(sim, PRIOR, np.array([X_OBS]), n_particles=500, seed=0)
    assert np.array_equal(again.unit, post.unit) and np.array_equal(again.weights, post.weights)
    small = abc_smc(sim, PRIOR, np.array([X_OBS]), n_particles=100, seed=0, max_simulations=400)
    assert "budget" in small.info["stopped"]


def test_usde_sbi_cancellation() -> None:
    ctx = RunContext(cancelled=lambda: True)
    with pytest.raises(Cancelled):
        reference_table(sim, PRIOR, 1000, seed=0, ctx=ctx)
    with pytest.raises(Cancelled):
        abc_smc(sim, PRIOR, np.array([X_OBS]), n_particles=100, seed=0, ctx=ctx)


def test_usde_sbi_priors() -> None:
    p = prior_from_bounds(["a", "b"], {"a": (0.0, 1.0), "b": (0.1, 10.0)}, {"a": "data-derived"},
                          {"b": {"dist": "log-uniform"}})
    assert p.to_dict()["a"]["origin"].endswith("(data-derived)") and p.to_dict()["b"]["origin"] == "user option"
    u = np.array([[0.5, 0.5]])
    assert p.from_unit(u)[0, 1] == pytest.approx(1.0)  # the log-uniform midpoint of [0.1, 10]
    assert np.allclose(p.to_unit(p.from_unit(u)), u)
    with pytest.raises(ValueError, match="unknown parameter"):
        prior_from_bounds(["a"], {"a": (0.0, 1.0)}, overrides={"c": {}})
    with pytest.raises(ValueError, match="low > 0"):
        Marginal("x", 0.0, 1.0, "log-uniform")
    with pytest.raises(ValueError, match="low < high"):
        Marginal("x", 1.0, 1.0)


def test_usde_sbi_helpers() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    assert weighted_quantile(x, np.ones(4), [0.5])[0] == pytest.approx(1.5)
    assert weighted_quantile(x, np.array([0.0, 0.0, 0.0, 1.0]), [0.1, 0.9]).tolist() == [3.0, 3.0]
    s = np.column_stack([np.arange(10.0), np.zeros(10), np.r_[np.zeros(9), 5.0]])
    sc = mad_scale(s)
    assert sc[0] > 0 and sc[1] == 1.0 and sc[2] == pytest.approx(np.std(s[:, 2]))
