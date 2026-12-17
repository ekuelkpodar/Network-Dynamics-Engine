"""Verification of PM-516 Multilevel selection (group-splitting rule of
engine E1, no network).

Source: Traulsen, Nowak, 'Evolution of cooperation by multilevel
selection', PNAS 103, 10952-10955 (2006).  Reproduction in proportion to
fitness, offspring in the parent's group, a group beyond n splits with
probability q (replacing another group) or loses a random member;
phi_C = (1/n)[1 - (b + cn - c) w / 2], Phi_C = (1/m)[1 + (b - c)(m - 1) w / 2],
b/c > 1 + n/(m - 2), Eq. 1 to 3.
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, ensemble, simulate


def test_one_group_is_the_moran_process_of_the_lower_level() -> None:
    """With one group (m = 1) nothing splits: the group is a Moran process of n
    individuals with frequency-dependent fitness, solved exactly."""
    n_runs = 20_000
    for n, b, c, w, start in ((5, 3.0, 1.0, 0.3, 1), (4, 6.0, 0.5, 0.6, 2), (6, 2.0, 1.0, 0.0, 1)):
        e = ensemble("PM-516", n=n_runs, seed=n, params={"n": n, "m": 1, "q": 0.5, "b": b, "c": c, "w": w,
                                                         "cooperators": start})
        p = analytic.multilevel_group_fixation(n, b, c, w, start)
        got = float(e.scalars["cooperators_fixed"].mean())
        assert abs(got - p) < 5 * math.sqrt(p * (1 - p) / n_runs), (n, got, p)
        assert np.all(e.scalars["cooperators_fixed"] + e.scalars["defectors_fixed"] == 1)
        assert np.all(e.scalars["splits"] == 0)
    assert abs(analytic.multilevel_group_fixation(6, 2.0, 1.0, 0.0) - 1 / 6) < 1e-12


def test_weak_selection_formulas_and_the_critical_ratio() -> None:
    """phi_C is the weak-selection limit of the exact group fixation; the
    product Phi_C phi_C exceeds 1/(nm) exactly when b/c > 1 + n/(m - 2); Eq. 1
    for large m; Eq. 3's example (h = 2 with m2 = 6 equals h = 3 with 3 and 4)."""
    for n, b, c in ((10, 3.0, 1.0), (5, 4.0, 2.0)):
        w = 1e-5
        exact = (analytic.multilevel_group_fixation(n, b, c, w) - 1 / n) / w
        approx = (analytic.multilevel_phi_c(n, b, c, w) - 1 / n) / w
        assert abs(exact - approx) < 1e-3
    n, m, w = 10, 10, 1e-6
    crit = analytic.multilevel_critical_ratio(n, m)
    assert crit == 2.25
    for ratio, favoured in ((crit * 1.01, True), (crit * 0.99, False)):
        rho = analytic.multilevel_phi_c(n, ratio, 1.0, w) * analytic.multilevel_big_phi_c(m, ratio, 1.0, w)
        assert (rho > 1 / (n * m)) is favoured
    assert analytic.multilevel_critical_ratio(10, 1000, exact_m=False) == 1.01
    assert analytic.multilevel_critical_ratio(10, 10, z=0.5, exact_m=False) == 2.5
    assert analytic.multilevel_critical_ratio(10, [6]) == analytic.multilevel_critical_ratio(10, [3, 4])


def test_rare_splitting_is_a_moran_process_of_groups() -> None:
    """With rare splitting, groups are full and pure when they split, so a
    cooperator group among m - 1 defector groups fixes as in a Moran process
    of groups with relative fitness (1 - w + w (b - c)) / (1 - w)."""
    n, m, b, c, w = 3, 4, 2.0, 0.5, 0.5
    n_runs = 3000
    e = ensemble("PM-516", n=n_runs, seed=2, params={"n": n, "m": m, "q": 0.01, "b": b, "c": c, "w": w,
                                                     "cooperators": n})
    r = (1 - w + w * (b - c)) / (1 - w)
    p = analytic.multilevel_moran_fixation(m, r)
    got = float(e.scalars["cooperators_fixed"].mean())
    assert abs(got - p) < 5 * math.sqrt(p * (1 - p) / n_runs) + 0.02, (got, p)
    # with weak selection Phi_C is the first-order form of the same probability
    assert abs(analytic.multilevel_moran_fixation(10, (1 - 1e-4 + 1e-4 * 2) / (1 - 1e-4))
               - analytic.multilevel_big_phi_c(10, 3.0, 1.0, 1e-4)) < 1e-7


def test_population_stays_within_its_bounds() -> None:
    """The number of groups is m, and the population stays between m and mn;
    splitting happens only with q > 0, and q = 1 splits every group that
    outgrows n (Fig. 1)."""
    r = simulate("PM-516", seed=3, max_steps=5000, n=6, m=5, q=1.0, b=3.0, c=1.0, w=0.1, cooperators=8)
    pop = r.series["population"]
    groups = r.series["cooperator groups"] + r.series["defector groups"] + r.series["mixed groups"]
    assert np.all(groups == 5) and pop.min() >= 5 and pop.max() <= 30
    assert r.scalars["splits"] > 0
    r0 = simulate("PM-516", seed=3, max_steps=3000, n=6, m=5, q=0.0, b=3.0, c=1.0, w=0.1, cooperators=8)
    assert r0.scalars["splits"] == 0 and np.all(r0.series["population"] == 30)
    # migration moves offspring between groups, so pure groups can be invaded
    e = ensemble("PM-516", n=200, seed=4, params={"n": 4, "m": 4, "q": 0.05, "lambda": 0.3, "b": 3.0,
                                                  "c": 1.0, "w": 0.3, "cooperators": 4})
    assert e.scalars["defectors_fixed"].mean() > 0
