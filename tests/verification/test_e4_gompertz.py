"""Verification of Gompertz's law of mortality (PM-026) against Gompertz, 'On
the nature of the function expressive of the law of human mortality',
Phil. Trans. R. Soc. 115, 513 (1825).  Article and page numbers are that
paper's; its tables were read from page images of the scan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, simulate

# The table of Art. 12 (p. 529), column 2: the number living that Gompertz
# computed from his formula, for every year of age, with the first age of each
# list.  A half is printed as a fraction in the table.
NORTHAMPTON = (15, [5423, 5360, 5297, 5233, 5168, 5102, 5036, 4969, 4899, 4830,
                    4762, 4689, 4616, 4545, 4472, 4403, 4325, 4250, 4174, 4098,
                    4021, 3944, 3866, 3788, 3709, 3630, 3551, 3473, 3392, 3312,
                    3235, 3152, 3072, 2991, 2911, 2831, 2752, 2672, 2593, 2514,
                    2436, 2358, 2280, 2206, 2123, 2052])
DEPARCIEUX = (15, [848, 841, 833.5, 826, 819, 811, 804, 796, 789, 781,
                   774, 766, 757, 750, 742, 734, 726, 718, 710, 702,
                   694, 686, 678, 669, 661, 653, 645, 636, 628, 619,
                   611, 603, 594, 586, 577, 569, 560, 552, 543, 536, 526])
SWEDEN = (10, [6013, 5974, 5935, 5894, 5852.5, 5810, 5767, 5722, 5677, 5630,
               5583, 5534, 5484, 5434, 5382, 5329, 5275, 5220, 5164, 5107,
               5049, 4989.5, 4929, 4868, 4805, 4741, 4676, 4611, 4544, 4476,
               4407, 4337, 4266, 4194, 4121, 4047, 3973, 3897, 3821, 3744,
               3660, 3587, 3508, 3428, 3348])
CARLISLE = (10, [6460, 6427, 6393, 6358, 6322, 6286, 6248, 6210, 6171, 6131,
                 6090, 6048, 6005, 5962, 5917, 5870.5, 5825, 5777, 5729, 5679,
                 5628.5, 5578, 5524, 5470.5, 5416, 5360, 5303, 5245.5, 5187, 5127,
                 5065, 5004, 4941, 4877, 4812, 4746, 4678, 4610, 4541, 4471,
                 4400.5, 4329, 4256, 4182, 4108, 4033, 3957, 3880, 3803, 3724, 3646])

# lambda(d), lambda^2(g), lambda(q): foot of each column of the same table.  A
# characteristic with a bar is negative: 1-bar,11556 = -1 + 0.11556.
NORTHAMPTON_CONSTANTS = (3.9265, -1 + 0.11556, 0.011213)
DEPARCIEUX_CONSTANTS = (3.1557, -1 + 0.25095, 0.00704)
SWEDEN_CONSTANTS = (3.8703, -2 + 0.82861, 0.0131457)
#: Art. 10 (p. 525), first method: lambda(d) = 3,88631, lambda lambda g = 2-bar,75526, lambda(q) = ,0126
CARLISLE_FIRST = (3.88631, -2 + 0.75526, 0.0126)
#: Art. 10, second method, and the foot of the Carlisle column
CARLISLE_SECOND = (3.89063, -2 + 0.784336, 0.0120948)


def _by_year(first_age: int, count: int, constants: tuple[float, float, float]) -> np.ndarray:
    """The engine's number living at ``count`` successive whole ages.

    A run of 50 years is recorded every quarter of a year, so every fourth row
    is a whole age.
    """
    log_d, loglog_g, log_q = constants
    r = simulate("PM-026", log_d=log_d, loglog_g=loglog_g, log_q=log_q, start_age=float(first_age),
                 max_time=50.0)
    assert r.t[4] == 1.0 and count <= 51
    return np.asarray(r.series["living"][0:4 * count:4])


def test_gompertz_reproduces_the_table_of_art_12() -> None:
    """The engine against the 183 values of the number living that Gompertz
    printed for four tables of mortality (Art. 12, p. 529, column 2), from the
    constants he gives.

    Gompertz computed with logarithm tables and printed whole numbers (a few
    halves).  Measured differences between the engine and the printed values:
    Deparcieux, 41 ages: at most 1.4, 40 within 1; Sweden, 45 ages: within 1
    except at age 50; Carlisle, 51 ages: at most 1.1, 49 within 1;
    Northampton, 46 ages: at most 4.7 (at age 59, 0.22 % of the value), 34
    within 1.  The assertions state those facts with little slack.

    Sweden at age 50: the table prints 3660; the formula gives 3665.9.  The
    constants were fitted so that the formula passes through the Swedish table
    at 50, where Art. 9 gives lambda(L_50) = 3,564192, i.e. 3666, and the
    neighbouring printed values (3744 at 49, 3587 at 51) agree with the formula
    to 1.  3660 is taken to be a misprint of 3666 and that age is checked
    against 3666.

    Carlisle: the printed column follows the constants of the first method of
    Art. 10, not those printed at the foot of the column (the second method),
    from which it departs by up to 44; both facts are asserted.
    """
    first, printed = DEPARCIEUX
    diff = np.abs(_by_year(first, len(printed), DEPARCIEUX_CONSTANTS) - printed)
    assert diff.max() < 1.5 and (diff <= 1.0).sum() >= 40

    first, printed = SWEDEN
    diff = np.abs(_by_year(first, len(printed), SWEDEN_CONSTANTS) - printed)
    at_50 = 50 - first
    assert printed[at_50] == 3660 and diff[at_50] == pytest.approx(5.9, abs=0.1)
    assert np.delete(diff, at_50).max() <= 1.0
    assert 10 ** 3.564192 == pytest.approx(3666, abs=0.1)
    assert abs(_by_year(first, len(printed), SWEDEN_CONSTANTS)[at_50] - 3666) < 0.2

    first, printed = CARLISLE
    diff = np.abs(_by_year(first, len(printed), CARLISLE_FIRST) - printed)
    assert diff.max() < 1.5 and (diff <= 1.0).sum() >= 49
    other = np.abs(_by_year(first, len(printed), CARLISLE_SECOND) - printed)
    assert other.max() > 40

    first, printed = NORTHAMPTON
    diff = np.abs(_by_year(first, len(printed), NORTHAMPTON_CONSTANTS) - printed)
    assert diff.max() < 5.0 and (diff <= 1.0).sum() >= 34
    assert (diff / np.asarray(printed)).max() < 0.0025


def test_gompertz_matches_closed_form() -> None:
    """The integrated equation dL/dx = -a q^x L (Art. 5) against its solution
    L_x = d g^(q^x), written out here from d, g and q themselves rather than
    from the logarithms the engine works with, at all 201 recorded ages; and
    the recorded death rate against a q^x with a = (-ln g)(ln q).

    Three cases: the default (Northampton), the Swedish constants from age 10,
    and q below 1 with a given starting number, for which the curve is a
    growth towards a ceiling.  Both sides are accurate to about 1e-10.  The
    last lines check a property of the growth curve that is not in the source:
    it is steepest at 1/e of its ceiling."""
    cases = [({}, 15.0, NORTHAMPTON_CONSTANTS, None),
             ({"log_d": SWEDEN_CONSTANTS[0], "loglog_g": SWEDEN_CONSTANTS[1], "log_q": SWEDEN_CONSTANTS[2],
               "start_age": 10.0}, 10.0, SWEDEN_CONSTANTS, None),
             ({"log_d": 2.0, "loglog_g": 0.3, "log_q": -0.05, "start_age": 0.0}, 0.0, (2.0, 0.3, -0.05), 7.0)]
    for params, start, (log_d, loglog_g, log_q), given in cases:
        r = simulate("PM-026", initial=None if given is None else [given], max_time=60.0, **params)
        d, g, q = 10.0 ** log_d, 10.0 ** (-(10.0 ** loglog_g)), 10.0 ** log_q
        age = start + r.t
        exact = np.array([d * g ** (q ** x) for x in age])
        if given is not None:  # the same curve through the given starting number
            exact *= given / exact[0]
        assert r.series["living"] == pytest.approx(exact, rel=1e-9)
        a = -math.log(g) * math.log(q)
        assert r.series["mortality"] == pytest.approx(a * q ** age, rel=1e-12)
        assert r.series["deaths"] == pytest.approx(a * q ** age * exact, rel=1e-9)
        assert r.scalars["survival"] == pytest.approx(exact[-1] / exact[0], rel=1e-9)
        assert r.scalars["end_age"] == start + 60.0
    # q < 1: growth towards a ceiling (here d times the factor of the given start),
    # fastest where the number is 1/e of the ceiling: the asymmetry of the curve
    living = r.series["living"]
    ceiling = 100.0 * given / float(analytic.gompertz_living(0.0, 2.0, 0.3, -0.05))
    assert np.all(np.diff(living) > 0) and living[-1] < ceiling
    fastest = int(np.argmax(-r.series["deaths"]))
    assert 0 < fastest < 200 and living[fastest] / ceiling == pytest.approx(math.exp(-1.0), abs=0.02)


def test_gompertz_log_differences_are_geometric() -> None:
    """Art. 6: the differences of the common logarithm of the number living at
    ages a, a + r, a + 2r, ... are m, m p, m p^2, ... with p = q^r.  Art. 7
    prints, for the Northampton table with a = 15 and r = 10, m = ,0566 and
    p = 1,2944 (log p = ,11213).  Checked on the engine's run from age 15."""
    r = simulate("PM-026", max_time=50.0)  # rows every quarter of a year
    logs = np.log10(r.series["living"][0:201:40])  # ages 15, 25, ..., 65
    differences = logs[:-1] - logs[1:]
    assert differences[1:] / differences[:-1] == pytest.approx(10.0 ** 0.11213, rel=1e-8)
    assert differences[0] == pytest.approx(0.0566, abs=5e-5)
    assert differences[1] / differences[0] == pytest.approx(1.2944, abs=3e-4)
    assert analytic.gompertz_log_differences(15.0, 10.0, 5) == pytest.approx(differences, rel=1e-8)


def test_gompertz_constants_of_art_7() -> None:
    """The reading of the three logarithms against the plain numbers of Art. 7
    (p. 521): L_x = 8441 x 0,7404^(1,0261^x) for the Northampton table, with
    lambda(L_15) = 3,7342 'agreeably to the Northampton tables'.

    Art. 7 prints lambda(d) = 3,9264 where the table of Art. 12 prints 3,9265,
    and 'lambda(g) = -,130949 = 1-bar,8695'.  The second number is -0.1305,
    and lambda^2(g) = 1-bar,11556 gives -0.130485; the printed ,130949 agrees
    with neither, and would with two digits exchanged (,130494)."""
    _log_d, loglog_g, log_q = NORTHAMPTON_CONSTANTS
    assert 10.0 ** 3.9264 == pytest.approx(8441, abs=0.5)
    log_g = -(10.0 ** loglog_g)
    assert log_g == pytest.approx(-0.130494, abs=2e-5) and log_g == pytest.approx(-2 + 1.8695, abs=5e-5)
    assert abs(log_g + 0.130949) > 4e-4
    assert 10.0 ** log_g == pytest.approx(0.7404, abs=1e-4)
    assert 10.0 ** log_q == pytest.approx(1.0261, abs=1e-4)
    r = simulate("PM-026", max_time=1.0)
    assert math.log10(r.series["living"][0]) == pytest.approx(3.7342, abs=2e-4)
    # the death rate at the starting age, a q^15 with a = (-ln g)(ln q)
    rate = math.log(10.0) ** 2 * 0.130485 * log_q * 10.0 ** (15 * log_q)
    assert r.series["mortality"][0] == pytest.approx(rate, rel=1e-4)
    assert float(analytic.gompertz_mortality(15.0)) == pytest.approx(r.series["mortality"][0], rel=1e-12)
