"""Verification of engine E6: the Galton-Watson branching process."""

from __future__ import annotations

from fractions import Fraction
from math import comb

import numpy as np
import pytest
from scipy.stats import chisquare

from unde import analytic, ensemble

THIRDS = [1 / 3, 1 / 3, 1 / 3]
#: Watson's binomial example, f(x) = (3 + x)^5 / 4^5
BINOMIAL = [comb(5, k) * 3 ** (5 - k) / 4**5 for k in range(6)]


def test_extinction_iteration_reproduces_watson_binomial_table() -> None:
    """Watson (1875), p. 143: for f(x) = (3 + x)^5 / 4^5 the fractions of surnames
    extinct after 1..10 generations are printed as .237 .346 .410 .450 .477 .496
    .510 .520 .527 .533.  Exact iteration agrees to within 0.0013; the printed
    values were worked with a table of logarithms and run slightly low."""
    printed = [0.237, 0.346, 0.410, 0.450, 0.477, 0.496, 0.510, 0.520, 0.527, 0.533]
    got = analytic.galton_watson_extinction(BINOMIAL, 10)
    assert np.max(np.abs(got - printed)) < 0.0015
    assert got[0] == pytest.approx(0.2373046875)  # 3^5 / 4^5 exactly


def test_extinction_iteration_against_watson_first_example() -> None:
    """Watson (1875), p. 141: t0 = t1 = t2 = 1/3.

    Exact arithmetic gives 1/3, 13/27, 1249/2187, ... .  The paper's f_2 and f_3
    (constant terms 13/27 and 1249/2187) and its first three decimals (.33333,
    .48148, .57110) agree.  Its fourth and fifth values do not: it prints the
    constant of f_4 as .63183 and then lists .64113, and gives .67528 for the
    fifth, where exact iteration gives .63242 and .67746.  Those two printed
    values are arithmetic slips in the source (docs/REGISTRY_ISSUES.md)."""
    m = Fraction(0)
    exact = []
    for _ in range(5):
        m = (1 + m + m * m) / 3
        exact.append(m)
    assert exact[:3] == [Fraction(1, 3), Fraction(13, 27), Fraction(1249, 2187)]
    got = analytic.galton_watson_extinction(THIRDS, 5)
    assert np.allclose(got, [float(x) for x in exact], atol=1e-14)
    assert np.allclose(got[:3], [0.33333, 0.48148, 0.57110], atol=5e-6)
    assert got[3] == pytest.approx(0.63242, abs=5e-6) and got[4] == pytest.approx(0.67746, abs=5e-6)
    # mean offspring is exactly 1, so extinction is eventually certain here ...
    assert analytic.galton_watson_ultimate_extinction([0.25, 0.5, 0.25]) == pytest.approx(1.0, abs=1e-6)
    # ... but not in the binomial example (mean 5/4), contrary to Watson's conclusion
    q = analytic.galton_watson_ultimate_extinction(BINOMIAL)
    assert q == pytest.approx(0.5527, abs=1e-4)
    assert np.polynomial.polynomial.polyval(q, BINOMIAL) == pytest.approx(q, abs=1e-12)


@pytest.mark.parametrize("offspring", [THIRDS, BINOMIAL], ids=["thirds", "binomial"])
def test_simulated_extinction_matches_iteration(offspring: list[float]) -> None:
    """The fraction of simulated lines extinct by generation r matches m_r."""
    n = 40_000
    e = ensemble("PM-082", params={"offspring": offspring}, n=n, seed=4, max_steps=10)
    gen = e.scalars["extinction_generation"]
    theory = analytic.galton_watson_extinction(offspring, 10)
    for r in range(1, 11):
        frac = np.mean(gen <= r)  # NaN (not extinct) compares false
        sigma = np.sqrt(theory[r - 1] * (1 - theory[r - 1]) / n)
        assert abs(frac - theory[r - 1]) < 4 * sigma, r
    assert np.all((e.stop_reasons == "absorbed") == (e.scalars["extinct"] == 1))


def test_simulated_generation_sizes_match_exact_distribution() -> None:
    """The distribution of the size of generation 2 equals the coefficients of
    f_2(x) = f(f(x)).  For t = (1/3, 1/3, 1/3) the paper prints
    f_2(x) = (1/3)(13/9 + 5x/9 + 6x^2/9 + 2x^3/9 + x^4/9)."""
    f = np.polynomial.Polynomial(THIRDS)
    f2 = f(f).coef
    assert np.allclose(f2, np.array([13, 5, 6, 2, 1]) / 27)
    n = 30_000
    e = ensemble("PM-082", n=n, seed=9, max_steps=2)
    z2 = e.scalars["final_population"].astype(int)
    counts = np.bincount(z2, minlength=5)
    assert counts.size == 5
    assert chisquare(counts, f2 * n).pvalue > 1e-3
    # mean generation size stays 1 when the mean number of offspring is 1 (p. 141-142)
    assert z2.mean() == pytest.approx(1.0, abs=4 * np.sqrt(z2.var() / n))
    # several ancestors are independent lines
    e3 = ensemble("PM-082", n=20_000, seed=2, initial=3, max_steps=1)
    assert np.mean(e3.scalars["extinct"]) == pytest.approx((1 / 3) ** 3, abs=0.005)
