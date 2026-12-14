"""Verification of PM-259 Yule–Simon process (proportional-growth rule of engine E6).

Source: Simon, 'On a class of skew distribution functions', Biometrika 42,
425-440 (1955).  The checks are of three kinds: an exact enumeration of every
history of a small collection, worked here independently of the engine; the
closed forms and the printed Table 1 of the source; and long runs against the
exact expected counts and against Table 1.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from scipy.special import beta as beta_function
from scipy.special import gamma as gamma_function
from scipy.stats import chisquare
from scipy.stats import t as student_t

import unde
from unde import analytic, simulate
from unde.engines import engine_for
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

#: Table 1 of the source (p. 430): α, ρ, f*(1)/n_k, f*(2)/n_k, f*(3)/n_k as printed
TABLE_1 = [
    (0.0, 1.0, 0.500, 0.167, 0.083),
    (0.1, 1.11, 0.527, 0.169, 0.082),
    (0.2, 1.25, 0.556, 0.171, 0.080),
    (0.3, 1.43, 0.588, 0.171, 0.077),
    (0.5, 2.00, 0.667, 0.167, 0.067),
    (0.7, 3.33, 0.769, 0.144, 0.046),
    (0.9, 10.00, 0.909, 0.076, 0.012),
]
#: half a unit of the last printed digit
ROUNDING = 0.0005


def histories(alpha: Fraction, units: int) -> dict[tuple[int, ...], Fraction]:
    """Probability of every final state after ``units`` units, by direct enumeration.

    A state is the tuple of class sizes in the order the classes appeared.  The
    first unit is alone in its class; each later unit starts a new class with
    probability α and otherwise joins class c with probability (1 - α) times
    the share of the existing units that c holds (the source's assumptions II
    and I').
    """
    states: dict[tuple[int, ...], Fraction] = {(1,): Fraction(1)}
    for k in range(1, units):
        later: dict[tuple[int, ...], Fraction] = {}
        for sizes, p in states.items():
            new = (*sizes, 1)
            later[new] = later.get(new, Fraction(0)) + p * alpha
            for c, size in enumerate(sizes):
                grown = (*sizes[:c], size + 1, *sizes[c + 1:])
                later[grown] = later.get(grown, Fraction(0)) + p * (1 - alpha) * Fraction(size, k)
        states = later
    return states


def test_every_history_of_six_units_has_its_exact_probability() -> None:
    """The engine reaches every possible state of six units as often as the
    enumeration says (chi-square test over all states, 40,000 runs)."""
    alpha, units, runs = Fraction(3, 10), 6, 40_000
    exact = histories(alpha, units)
    assert sum(exact.values()) == 1 and len(exact) == 2 ** (units - 1)  # the compositions of 6
    spec = unde.models.get("PM-259")
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, NoGraph(), {"alpha": float(alpha)})
    seen: dict[tuple[int, ...], int] = dict.fromkeys(exact, 0)
    for seed in derive_seeds(11, runs):
        state = engine.initialise(compiled, InitSpec(), int(seed))
        assert engine.advance(state, StopSpec(max_steps=units - 1)) == "step-limit"
        seen[tuple(int(s) for s in engine.node(state)["class_size"])] += 1  # KeyError: impossible state
    order = sorted(exact)
    expected = np.array([float(exact[s]) * runs for s in order])
    observed = np.array([seen[s] for s in order], np.float64)
    assert expected.min() > 5.0  # as the chi-square approximation requires
    assert chisquare(observed, expected).pvalue > 1e-3


def test_expected_counts_agree_with_the_enumeration() -> None:
    """The source's equations for the expected counts (Eqs. 2.1, 2.2 with
    K(k) = (1 - α)/k, Eq. 2.7) give exactly the means of the enumerated
    distribution, for every size and several α."""
    for alpha in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
        for units in (1, 2, 5, 7):
            mean = [Fraction(0)] * units
            classes = Fraction(0)
            for sizes, p in histories(alpha, units).items():
                classes += p * len(sizes)
                for size in sizes:
                    mean[size - 1] += p
            got = analytic.yule_simon_expected_counts(float(alpha), units)
            assert got == pytest.approx([float(m) for m in mean], abs=1e-13)
            # truncating the sizes leaves the kept ones unchanged
            if units >= 2:
                short = analytic.yule_simon_expected_counts(float(alpha), units, 2)
                assert short == pytest.approx(got[:2], abs=1e-15)
            assert classes == 1 + alpha * (units - 1)  # one new class per unit with probability α
            assert sum((i + 1) * m for i, m in enumerate(mean)) == units  # Eq. 2.6


def test_steady_state_shares_reproduce_table_1() -> None:
    """Table 1 of the source: ρ and the shares of classes of size 1, 2, 3 for
    seven values of α, from Eqs. 2.11, 2.12 and 2.21.

    Nineteen of the twenty-one printed shares are the formulae's values
    rounded to the printed three decimals.  Two differ from them by more than
    half a unit, and less than one unit, of the last digit: f*(1)/n_k at
    α = 0.1 is printed 0.527 where 1/(2 - 0.1) = 0.52632, and f*(2)/n_k at
    α = 0.3 is printed 0.171 where the formulae give 0.17157.  Recorded in
    docs/REGISTRY_ISSUES.md, 23.C.3."""
    off = []
    for alpha, rho, *printed in TABLE_1:
        assert analytic.yule_simon_rho(alpha) == pytest.approx(rho, abs=0.005 + 1e-12)
        got = analytic.yule_simon_shares(alpha, 3)
        for i in range(3):
            if abs(got[i] - printed[i]) > ROUNDING + 1e-12:
                off.append((alpha, i + 1))
            assert abs(got[i] - printed[i]) < 2 * ROUNDING
    assert off == [(0.1, 1), (0.3, 2)]
    assert analytic.yule_simon_shares(0.1, 1)[0] == pytest.approx(1 / 1.9, abs=1e-15)
    assert analytic.yule_simon_shares(0.3, 2)[1] == pytest.approx((1 / 1.7) * 0.7 / 2.4, abs=1e-15)


def test_steady_state_is_the_beta_function_of_the_source() -> None:
    """The steady state is f*(i) = n_k ρ B(i, ρ + 1) (Eqs. 1.2, 2.13 with
    A = f*(1)); the shares sum to 1 and the units to k (Eq. 2.19); for ρ = 1
    it is 1/(i(i + 1)) (Eq. 1.6); far in the tail it falls as
    Γ(ρ + 1) i^-(ρ + 1) (Eq. 1.5).  The exact expected counts of a long, finite
    collection are close to it."""
    sizes = np.arange(1, 4001)
    for alpha in (0.0, 0.1, 0.3, 0.5, 0.9):
        rho = analytic.yule_simon_rho(alpha)
        shares = analytic.yule_simon_shares(alpha, sizes.size)
        assert shares == pytest.approx(rho * beta_function(sizes, rho + 1), rel=1e-10)
        tail = rho * gamma_function(rho + 1) * float(sizes[-1]) ** -(rho + 1)
        assert shares[-1] == pytest.approx(tail, rel=2e-2)
    assert analytic.yule_simon_shares(0.0, 50) == pytest.approx(1.0 / (sizes[:50] * (sizes[:50] + 1)))
    # sums: every class has some size, and the classes hold all units (n_k = α k)
    for alpha in (0.5, 0.7, 0.9):  # ρ >= 2, so that the sums converge fast
        shares = analytic.yule_simon_shares(alpha, 200_000)
        assert shares.sum() == pytest.approx(1.0, abs=1e-6)
        assert (np.arange(1, shares.size + 1) * shares).sum() == pytest.approx(1 / alpha, rel=2e-3)
    # the exact expectation after 50,001 units against the steady state, sizes 1 to 10
    for alpha, tol in ((0.1, 1e-3), (0.5, 1e-3), (0.9, 2e-2)):
        units = 50_001
        exact = analytic.yule_simon_expected_counts(alpha, units, 10)
        classes = 1 + alpha * (units - 1)
        assert exact / classes == pytest.approx(analytic.yule_simon_shares(alpha, 10), rel=tol)
    with pytest.raises(ValueError, match="below 1"):
        analytic.yule_simon_rho(1.0)


@pytest.mark.parametrize(("alpha", "steps"), [(0.1, 100_000), (0.5, 40_000), (0.9, 40_000)],
                         ids=["0.1", "0.5", "0.9"])
def test_long_runs_reach_the_shares_of_table_1(alpha: float, steps: int) -> None:
    """Sixteen long runs.  The mean number of classes of each size 1 to 10, of
    the larger classes together and of all classes agrees with the exact
    expectation (Eqs. 2.1, 2.2), and the mean shares of sizes 1, 2 and 3 with
    the values printed in Table 1.

    Tolerance: the difference of each mean from its expected value, in units
    of the standard error estimated from the sixteen runs, must be below the
    two-sided 0.1 % point of Student's t with 15 degrees of freedom (4.07);
    for the printed values half a unit of the last printed digit is added."""
    runs, top = 16, 10
    limit = float(student_t.ppf(1 - 0.0005, runs - 1))
    counts = np.empty((runs, top + 2))
    shares = np.empty((runs, 3))
    for r in range(runs):
        run = simulate("PM-259", alpha=alpha, max_steps=steps, seed=20 + r)
        assert run.stop_reason == "step-limit" and run.scalars["units"] == steps + 1
        sizes = run.node["class_size"]
        assert sizes.sum() == steps + 1 and sizes.size == run.scalars["classes"]
        by_size = np.bincount(sizes, minlength=top + 1)
        counts[r, :top] = by_size[1: top + 1]
        counts[r, top] = by_size[top + 1:].sum()
        counts[r, top + 1] = sizes.size
        shares[r] = [run.scalars[f"share_size_{i}"] for i in (1, 2, 3)]
        assert shares[r] == pytest.approx(by_size[1:4] / sizes.size)
        assert run.scalars["largest_class"] == sizes.max()
        assert run.series["classes"][-1] == sizes.size and run.t[-1] == steps + 1
    classes = 1 + alpha * steps
    exact = analytic.yule_simon_expected_counts(alpha, steps + 1, top)
    expected = np.concatenate([exact, [classes - exact.sum(), classes]])
    error = counts.std(axis=0, ddof=1) / np.sqrt(runs)
    assert np.all(error > 0)
    assert np.max(np.abs(counts.mean(axis=0) - expected) / error) < limit
    printed = next(row[2:] for row in TABLE_1 if row[0] == alpha)
    error = shares.std(axis=0, ddof=1) / np.sqrt(runs)
    assert np.all(np.abs(shares.mean(axis=0) - printed) < limit * error + ROUNDING)
    assert np.all(limit * error < 0.01)  # the comparison with the print is to about two decimals or better
