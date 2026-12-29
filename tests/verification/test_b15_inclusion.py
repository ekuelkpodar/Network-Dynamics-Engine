"""PM-566, the inclusion process.

Checked against S. Grosskinsky, F. Redig and K. Vafayi, 'Condensation in the
inclusion process and related models' (arXiv 1009.2799v2, the preprint of J.
Stat. Phys. 142 (2011) 952-974; built from it with Ekue's approval): the
stationary canonical measures of Section 2.2 (product measure (4)
conditioned on K particles), the two-site results of Section 4.2
(Propositions 4.1-4.2, Remark 4.1) and the condensation of the asymmetric
process on a closed chain (Theorem 3.1), against independent walkers.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta

from unde import simulate
from unde.analytic import canonical_marginal
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-566")


def _run(seed: int = 0, variant: str | None = None, **params: float) -> dict:
    r = simulate(MODEL, None, params, seed=seed, variant=variant)
    assert r.stop_reason == "absorbed"
    return r.scalars


def test_two_sites_match_the_canonical_measure() -> None:
    """Section 4.2, equation (47): on two sites the stationary law of eta_1 given K is
    proportional to Gamma(m/2 + n) Gamma(m/2 + K - n) / (n! (K - n)!).  The time-averaged
    occupation of the simulation matches it for m below, at and above 2."""
    for m in (0.5, 2.0, 5.0):
        s = _run(m=m, density=10.0, horizon=8000.0)
        exact = canonical_marginal(m, 2, 20)
        sim = np.asarray(s["marginals"])
        assert np.abs(sim - exact).max() < (0.03 if m < 1 else 0.01)  # piles mix slowly
    # (47) by hand for one entry: K = 2, m = 2 gives the uniform law on {0, 1, 2}
    assert np.allclose(canonical_marginal(2.0, 2, 2)[0], [1 / 3, 1 / 3, 1 / 3])


def test_ring_matches_the_canonical_measure() -> None:
    """Theorem 2.1 a) and (14): for the symmetric process on a ring the product measure (4)
    with lambda_i = 1 is stationary, so the canonical marginal of every site is the product
    measure conditioned on K particles."""
    s = _run(sites=10.0, density=2.0, m=1.0, horizon=4000.0)
    exact = canonical_marginal(1.0, 10, 20)[0]
    assert np.abs(np.asarray(s["pooled_marginal"]) - exact).max() < 0.01


def test_two_sites_beta_limit_proposition_4_2() -> None:
    """Proposition 4.2: for large K, eta_1 / K tends to a Beta(m/2, m/2) variable: piled at the
    ends for m < 2, uniform for m = 2, centred for m > 2.  The exact canonical law at K = 400
    is already close to the Beta law, and the simulation at K = 100 shows the three regimes."""
    k = 400
    x = (np.arange(k) + 0.5) / k
    for m in (0.4, 2.0, 5.0):
        cdf_exact = np.cumsum(canonical_marginal(m, 2, k)[0])[:-1]
        assert np.abs(cdf_exact - beta.cdf(x, m / 2, m / 2)).max() < 0.01
    ends, middle = [], []
    for m in (0.5, 2.0, 5.0):
        sim = np.asarray(_run(m=m, density=50.0, horizon=3000.0)["marginals"][0])
        ends.append(sim[:10].sum() + sim[-10:].sum())
        middle.append(sim[40:61].sum())
    assert ends[0] > 0.4 > ends[2] and middle[2] > middle[1] > middle[0]


def test_small_m_condenses_on_one_site() -> None:
    """Proposition 4.1 and Remark 4.1: as m -> 0 all particles sit on one site, each site with
    the same chance, and empty sites dominate (Theorem 4.1: nu(0) -> 1)."""
    s = _run(variant="complete_graph", sites=5.0, density=4.0, m=0.02, horizon=3000.0)
    prob = np.asarray(s["marginals"])
    assert prob[:, -1].sum() > 0.85  # one site holds all 20 particles
    assert s["empty_share"] > 0.75
    big = _run(variant="complete_graph", sites=5.0, density=4.0, m=5.0, horizon=1000.0)
    assert np.asarray(big["marginals"])[:, -1].sum() < 0.01 and big["empty_share"] < 0.2


def test_asymmetric_chain_condenses_on_the_right_theorem_3_1() -> None:
    """Theorem 3.1: on {1, ..., N} with drift p > q, all but a finite number of particles
    condense on site N, and the other sites follow the critical measure, with mean
    (m/2) x / (1 - x) at x = (q/p)^(N-i).  With p/q = 2, N = 5 and K = 50 the left sites hold
    0.03, 0.07, 0.17 and 0.5 particles on average, and the right site the rest."""
    s = _run(variant="asymmetric_chain", sites=5.0, density=10.0, m=1.0, horizon=4000.0)
    prof = np.asarray(s["mean_profile"])
    x = 0.5 ** (5 - np.arange(1, 5))
    crit = 0.5 * x / (1 - x)
    assert np.allclose(prof[:4], crit, atol=0.05, rtol=0.15)
    assert s["last_site_share"] > 0.97
    lam = 2.0 ** np.arange(1, 6)
    exact = canonical_marginal(1.0, 5, 50, lam) @ np.arange(51)
    assert np.abs(prof - exact).max() < 0.3
    doubled = _run(variant="asymmetric_chain", sites=5.0, density=20.0, m=1.0, horizon=2000.0)
    assert np.allclose(np.asarray(doubled["mean_profile"])[:4], crit, atol=0.06, rtol=0.2)


def test_independent_walkers_do_not_condense() -> None:
    """Section 3: with independent walkers (here m large, so the attraction is negligible)
    the stationary profile is Poissonian with means proportional to (p/q)^i, so every site
    carries a share of order one and the right site no longer takes almost everything."""
    s = _run(variant="asymmetric_chain", sites=5.0, density=10.0, m=400.0, horizon=100.0,
             warmup=10.0, report=1.0)
    prof = np.asarray(s["mean_profile"])
    want = 50 * 2.0 ** np.arange(1, 6) / (2.0 ** np.arange(1, 6)).sum()
    assert np.allclose(prof, want, rtol=0.15, atol=0.5)
    assert s["last_site_share"] < 0.6
