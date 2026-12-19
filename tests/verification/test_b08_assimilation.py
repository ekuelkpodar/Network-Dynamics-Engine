"""Verification of PM-358, biased assimilation and polarization (Dandekar,
Goel and Lee, PNAS 110, 2013)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_assimilation import (
    assimilation_gdi,
    assimilation_ndi,
    assimilation_step,
    assimilation_threshold,
    assimilation_two_island,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-358")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(variant: str | None = None, steps: int = 150, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=0, max_steps=steps, variant=variant)


def test_update_rule_and_degroot_limit() -> None:
    # Eq. 2.3 by hand on two people joined by one edge, and Eq. 2.2 when the bias is 0.
    w = np.array([[0.0, 2.0], [2.0, 0.0]])
    x = np.array([0.7, 0.2])
    got = assimilation_step(x, w, 1.5, 3.0)
    for i, j in ((0, 1), (1, 0)):
        up = x[i] ** 1.5 * 2.0 * x[j]
        dn = (1 - x[i]) ** 1.5 * 2.0 * (1 - x[j])
        assert abs(got[i] - (3.0 * x[i] + up) / (3.0 + up + dn)) < 1e-15
    plain = assimilation_step(x, w, 0.0, 3.0)
    for i, j in ((0, 1), (1, 0)):
        assert abs(plain[i] - (3.0 * x[i] + 2.0 * x[j]) / (3.0 + 2.0)) < 1e-15  # Eq. 2.2
    assert np.all((got >= 0) & (got <= 1))
    # Definition 4.1: every person has n p_s neighbours at home and n p_d in the other island
    g = assimilation_two_island(20, 20, 0.4, 0.2)
    assert np.array_equal(g, g.T) and np.all(np.diag(g) == 0)
    assert np.all(g[:20, :20].sum(axis=1) == 8) and np.all(g[:20, 20:].sum(axis=1) == 4)
    assert np.all(g[20:, 20:].sum(axis=1) == 8) and np.all(g[20:, :20].sum(axis=1) == 4)


def test_single_person_threshold() -> None:
    # Theorem 1 with the environment of Eq. 2.4: for b > 1 the threshold of Eq. 2.5 is unstable,
    # for b < 1 it attracts.
    s = 0.6
    for b in (1.5, 2.0, 3.0):
        hat = assimilation_threshold(s, b)
        assert 0 < hat < 1
        fixed = _run("environment", steps=2, env=s, bias=b, x0=hat)
        assert abs(fixed.scalars["island1_mean"] - hat) < 1e-9  # Theorem 1.1(c)
        assert _run("environment", steps=300, env=s, bias=b, x0=hat + 0.01).scalars["island1_mean"] > 0.999
        assert _run("environment", steps=300, env=s, bias=b, x0=hat - 0.01).scalars["island1_mean"] < 1e-3
    for b in (0.2, 0.5, 0.8):
        hat = assimilation_threshold(s, b)
        for start in (0.05, 0.4, hat, 0.95):
            end = _run("environment", steps=400, env=s, bias=b, x0=start).scalars["island1_mean"]
            assert abs(end - hat) < 1e-6  # Theorem 1.2(c)
        above = np.asarray(_run("environment", steps=3, env=s, bias=b, x0=0.95
                                ).series["island 1 mean opinion"])
        assert above[1] < above[0]  # Theorem 1.2(a)
    with pytest.raises(ValueError, match="not defined at b = 1"):
        assimilation_threshold(0.6, 1.0)


def test_degroot_never_polarizes() -> None:
    # Theorem 2: with b = 0 the network disagreement index never rises, on any graph and opinions.
    rng = np.random.default_rng(5)
    for n in (6, 12):
        for _ in range(8):
            w = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.6), 1)
            w = w + w.T
            if not w.sum():
                continue
            x = rng.random(n)
            for _ in range(6):
                nxt = assimilation_step(x, w, 0.0, 0.5)
                assert assimilation_ndi(nxt, w) <= assimilation_ndi(x, w) + 1e-12
                x = nxt
    # and on the model's own two-island network, where a positive bias does raise it
    unbiased = _run(steps=60, bias=0.0)
    assert not unbiased.scalars["polarizing"]
    assert unbiased.scalars["ndi"] < 1e-6  # a connected graph averages to consensus
    assert _run(steps=60, bias=1.5).scalars["polarizing"]


def test_flocking_never_raises_the_global_index() -> None:
    # Theorem 3 with Definition 3.2: the global disagreement index never rises.
    for eps in (0.1, 0.5, 1.0):
        r = _run("flocking", steps=20, flock=eps)
        g = np.asarray(r.series["global disagreement index"])
        assert np.all(np.diff(g) <= 1e-12)
        assert g[-1] < g[0]
    # the step is the one the definition gives, and the mean opinion does not move
    r = _run("flocking", steps=1, flock=0.3)
    x0, x1 = _params()["x0"], r.events["opinion"]
    mean = 0.5
    assert abs(float(x1[:20].mean()) - ((1 - 0.3) * x0 + 0.3 * mean)) < 1e-12
    assert abs(float(x1.mean()) - mean) < 1e-12
    assert abs(assimilation_gdi(x1) - float(np.sum(np.triu((x1[:, None] - x1[None, :]) ** 2, 1)))) < 1e-15


def test_two_island_regimes() -> None:
    # Theorem 4 with homophily h = 2, so the consensus bound 2/(h+1) is 2/3.
    assert abs(_run(steps=1).scalars["consensus_bias_bound"] - 2 / 3) < 1e-12
    for b in (1.0, 1.4, 2.5):  # 1. polarization
        r = _run(steps=200, bias=b)
        assert r.scalars["island1_mean"] > 1 - 1e-6 and r.scalars["island2_mean"] < 1e-6
        assert r.scalars["polarizing"]
    for b in (0.75, 0.9):  # 2. persistent disagreement at some x in (1/2, 1)
        r = _run(steps=120, bias=b)
        one, two = r.scalars["island1_mean"], r.scalars["island2_mean"]
        assert 0.5 < one < 1 - 1e-4 and abs(one + two - 1.0) < 1e-4
        assert r.scalars["polarizing"]  # x0 = 0.6 is below the fixed point, so disagreement grows
    for b in (0.0, 0.3, 0.5):  # 3. consensus at 1/2
        r = _run(steps=60, bias=b)
        assert abs(r.scalars["island1_mean"] - 0.5) < 0.01
        assert abs(r.scalars["island2_mean"] - 0.5) < 0.01
        assert not r.scalars["polarizing"]
    # everyone in an island holds the same opinion, as the theorem assumes
    end = _run(steps=200, bias=1.0).events["opinion"]
    assert float(end[:20].std()) < 1e-9 and float(end[20:].std()) < 1e-9


def test_homophily_moves_the_consensus_bound() -> None:
    # Theorem 4: the bound on the bias below which the network agrees is 2/(h+1), so more homophily
    # (a larger h) means a smaller bias is enough to split the two islands.
    cases = {4.0: (0.4, 0.1), 1.5: (0.3, 0.2)}
    out: dict[float, dict[float, float]] = {}
    for h, (ps, pd) in cases.items():
        r0 = _run(steps=1, ps=ps, pd=pd)
        assert abs(r0.scalars["homophily"] - h) < 1e-12
        assert abs(r0.scalars["consensus_bias_bound"] - 2 / (h + 1)) < 1e-12
        out[h] = {b: _run(steps=40, ps=ps, pd=pd, bias=b).scalars["island1_mean"] for b in (0.3, 0.45, 0.6)}
    for b in (0.45, 0.6):  # above 2/5 but below 2/2.5: splits only in the more homophilous network
        assert out[4.0][b] > 0.7
        assert abs(out[1.5][b] - 0.5) < 0.01
    for h in cases:  # well below either bound, both agree
        assert abs(out[h][0.3] - 0.5) < 0.01
    assert all(a < b for a, b in itertools.pairwise([out[4.0][x] for x in (0.3, 0.45, 0.6)]))
