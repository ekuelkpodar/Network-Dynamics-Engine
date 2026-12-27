"""PM-348, the message mutation cascade.

Checked against L. A. Adamic, T. M. Lento, E. Adar and P. C. Ng,
'Information evolution in social networks' (arXiv 1402.6792v1, the preprint
of WSDM 2016): the Yule law of variant sizes (Eq. 1, read as noted in the
spec), its tail (Eq. 2), the Gini relations and the simulations of Fig. 4.
"""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_meme import nonviable_gini, yule_gini, yule_size_pmf, yule_tail_exponent
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-348")


def test_variant_sizes_follow_the_yule_law() -> None:
    """Shares of variants with 1, 2 and 3 copies against rho B(y, rho + 1), rho = 1/(1 - mu);
    the limit mu -> 0 is 1/(y(y + 1))."""
    for mu, seed in ((0.05, 1), (0.25, 2), (0.5, 3)):
        run = simulate(MODEL, None, {"mutation": mu, "copies": 300_000}, seed=seed)
        sizes = run.events["variant_sizes"]
        for y in (1, 2, 3):
            assert abs(np.mean(sizes == y) - yule_size_pmf(y, mu)) < 0.012
        assert abs(run.scalars["measured_mutation_rate"] - mu) < 0.01
    assert abs(yule_size_pmf(4, 1e-12) - 1 / 20) < 1e-9


def test_tail_exponent_of_eq_2() -> None:
    """P(Y >= y) ~ y^-(1 + r): slope between 10 and 1,000 copies for mu = 0.05 and 0.25."""
    for mu, seed in ((0.05, 4), (0.25, 5)):
        run = simulate(MODEL, None, {"mutation": mu, "copies": 1_000_000}, seed=seed)
        sizes = run.events["variant_sizes"]
        xs = np.array([10.0, 30.0, 100.0, 300.0, 1000.0])
        sf = np.array([np.mean(sizes >= x) for x in xs])
        slope = np.polyfit(np.log(xs), np.log(sf), 1)[0]
        assert abs(-slope - yule_tail_exponent(mu)) < 0.12


def test_gini_lies_between_the_two_curves() -> None:
    """Fig. 4: G is about (1 - mu)/(1 + mu) for small mu and lies between that curve and
    1 - mu (no mutant ever copied) at every mu, falling as mu rises."""
    ginis = []
    for mu, seed in ((0.02, 6), (0.05, 7), (0.25, 8), (0.5, 9), (0.75, 10)):
        g = simulate(MODEL, None, {"mutation": mu, "copies": 200_000}, seed=seed).scalars["gini"]
        assert yule_gini(mu) - 0.005 < g < nonviable_gini(mu)
        if mu <= 0.05:
            assert abs(g - yule_gini(mu)) < 0.03
        ginis.append(g)
    assert all(a > b for a, b in itertools.pairwise(ginis))


def test_variable_fitness_raises_inequality() -> None:
    """Fig. 4's second simulation: normally distributed fitness (spread 0.3 here) gives a
    higher G than uniform fitness at the same mutation rate."""
    for mu in (0.1, 0.25):
        flat = np.mean([simulate(MODEL, None, {"mutation": mu, "copies": 200_000},
                                 seed=s).scalars["gini"] for s in (11, 12)])
        varied = np.mean([simulate(MODEL, None, {"mutation": mu, "fitness_spread": 0.3,
                                                 "copies": 200_000}, seed=s).scalars["gini"]
                          for s in (13, 14)])
        assert varied > flat + 0.005
