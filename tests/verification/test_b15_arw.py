"""PM-508, activated random walks.

Checked against L. T. Rolla and V. Sidoravicius, Invent. Math. 188 (2012)
127-150 (arXiv:0908.1152v7, same numbering): below the lower bound
lambda/(1 + lambda) of Theorem 2 the system fixates; above density 1 it
cannot (each site holds at most one sleeping particle); with totally
asymmetric jumps the threshold is exactly lambda/(1 + lambda) (the remark
after Theorem 2); the Diaconis-Fulton stabilization of Section 3 is abelian;
a particle falls asleep only when alone on its site.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e9_arw import stabilize
from unde.models.catalogue import SPECS
from unde.substrates import path, ring

MODEL = next(spec for spec in SPECS if spec.id == "PM-508")


def test_low_density_fixates() -> None:
    """Theorem 2: mu < lambda/(1 + lambda) fixates.  With lambda = 1 (bound 1/2) and
    lambda = 4 (bound 0.8), densities well below the bound fall asleep on a ring of 500."""
    for lam, mu in ((1.0, 0.2), (4.0, 0.5)):
        for seed in range(3):
            s = simulate(MODEL, ring(500), {"sleep": lam, "density": mu}, seed=seed,
                         max_time=20000).scalars
            assert s["fixated"] and s["particles"] == s["particles_start"], s
            assert s["critical_density_lower_bound"] == lam / (1 + lam)


def test_density_above_one_never_fixates() -> None:
    """Theorem 2's upper end mu_c <= 1: with more particles than sites some site always holds
    two particles, so activity never stops (checked to time 500 on a ring of 200)."""
    for lam in (1.0, 50.0):
        r = simulate(MODEL, ring(200), {"sleep": lam, "density": 1.4}, seed=2, max_time=500)
        assert not r.scalars["fixated"] and r.scalars["active"] > 0
        assert r.scalars["particles"] == r.scalars["particles_start"] > 200


def test_totally_asymmetric_threshold_is_lambda_over_one_plus_lambda() -> None:
    """For totally asymmetric jumps mu_c = lambda/(1 + lambda) exactly (the remark after
    Theorem 2, ref. [21]): with lambda = 1 a ring of 1000 sites fixates at mu = 0.35 and
    stays active at mu = 0.65 up to time 3000."""
    lo = [simulate(MODEL, ring(1000), {"density": 0.35, "bias": 1.0}, seed=s,
                   max_time=3000).scalars for s in range(3)]
    hi = [simulate(MODEL, ring(1000), {"density": 0.65, "bias": 1.0}, seed=s,
                   max_time=3000).scalars for s in range(3)]
    assert all(s["fixated"] for s in lo)
    assert not any(s["fixated"] for s in hi)
    assert all(s["active"] > 0.05 * 1000 for s in hi)


def test_abelian_property_of_the_diaconis_fulton_representation() -> None:
    """Section 3: with the instruction stacks fixed, legal toppling in any order ends in the
    same stable configuration with the same odometer (and the same lost particles)."""
    rng = np.random.default_rng(4)
    lam = 1.5
    for trial in range(20):
        L = 30
        config = rng.poisson(1.2, size=L).astype(np.int64)
        u = rng.random((L, 4000))
        instr = np.where(u < lam / (1 + lam), 0, np.where(rng.random((L, 4000)) < 0.5, 1, 2))
        instr = instr.astype(np.int8)
        a, ua = stabilize(config, instr, "left")
        b, ub = stabilize(config, instr, "right")
        c, uc = stabilize(config, instr, "random", rng=np.random.default_rng(trial))
        assert np.array_equal(a, b) and np.array_equal(a, c)
        assert np.array_equal(ua, ub) and np.array_equal(ua, uc)
        assert np.all((a == 0) | (a == -1))       # stable: no active particles


def test_open_segment_loses_mass_until_stable() -> None:
    """Driven-dissipative finite volume (Section 1): on an open segment particles leave
    through the ends until the rest sleeps; the final density is at most 1 and mass is
    conserved apart from the losses."""
    for mu in (0.8, 2.0):
        s = simulate(MODEL, path(100), {"density": mu}, seed=1, variant="open_segment",
                     max_time=200000).scalars
        assert s["fixated"]
        assert s["particles"] + s["lost"] == s["particles_start"]
        assert s["density"] <= 1.0
    s = simulate(MODEL, path(100), {"density": 2.0}, seed=1, variant="open_segment",
                 max_time=200000).scalars
    assert s["lost"] > 0


def test_sleeping_only_when_alone() -> None:
    """The A -> S transition takes effect only for a particle alone on its site
    (rho . 1 = rho, rho . n = n): no site ever holds a sleeping particle with company, and a
    fixated configuration has at most one particle per site."""
    r = simulate(MODEL, ring(300), {"density": 0.4, "sleep": 2.0}, seed=5, max_time=50000)
    act, sl = r.node["active"], r.node["sleeping"]
    assert r.scalars["fixated"]
    assert np.all(act == 0) and np.all((sl == 0) | (sl == 1))
    assert r.scalars["sleeping"] == r.scalars["particles"]
