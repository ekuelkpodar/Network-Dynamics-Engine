"""PM-334, demographic skill transmission.

Checked against J. Henrich, 'Demography and cultural evolution', American
Antiquity 69 (2004) 197: Eq. 2 (mean change per generation), Eq. 3 (the
threshold pool size) with the drop from 4,000 to 1,000 learners of Fig. 3,
Appendix C (logistic errors, Eq. A9) and Eq. 4 (vertical transmission).
"""

from __future__ import annotations

import math

from unde import simulate
from unde.analytic_skill import critical_learners, skill_change_rate, skill_change_rate_logistic
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-334")


def test_mean_skill_changes_by_eq_2() -> None:
    """-alpha + beta (eps + ln N) per generation, for gains and losses."""
    for alpha, beta, n, seed in ((3.0, 1.0, 2, 1), (3.0, 1.0, 100, 2), (8.0, 2.0, 800, 3),
                                 (8.0, 1.0, 4000, 4)):
        run = simulate(MODEL, None, {"alpha": alpha, "beta": beta, "learners": n,
                                     "generations": 2000}, seed=seed)
        rate = run.scalars["change_per_generation"]
        assert abs(rate - skill_change_rate(alpha, beta, n)) < 0.05 * beta + 0.01


def test_threshold_of_eq_3_and_the_tasmanian_drop() -> None:
    """N* = exp(alpha/beta - eps): with alpha = 8, beta = 1 (N* ~ 1,670) the default pool of
    4,000 gains skill and the 1,000 left after the drop lose it (Fig. 3)."""
    n_star = critical_learners(8.0, 1.0)
    assert 1000 < n_star < 4000
    assert abs(skill_change_rate(8.0, 1.0, n_star)) < 1e-12
    before = simulate(MODEL, None, {"generations": 500}, seed=5)
    after = simulate(MODEL, None, {"learners": 1000, "generations": 500}, seed=6)
    assert before.scalars["change_per_generation"] > 0.25
    assert after.scalars["change_per_generation"] < -0.3
    assert math.isclose(critical_learners(2.0, 2.0), math.exp(1 - 0.5772156649015329))


def test_logistic_errors_follow_appendix_c() -> None:
    """Logistic errors: -alpha + beta (psi(N) + eps), zero where alpha = psi(N) + eps (A9)."""
    for n, seed in ((2, 7), (10, 8), (100, 9)):
        run = simulate(MODEL, None, {"alpha": 3.0, "learners": n, "generations": 3000},
                       seed=seed, variant="logistic")
        assert abs(run.scalars["change_per_generation"]
                   - skill_change_rate_logistic(3.0, 1.0, n)) < 0.08
    assert abs(skill_change_rate_logistic(1.0, 1.0, 2)) < 1e-12  # psi(2) + eps = 1


def test_vertical_transmission_keeps_the_regimes() -> None:
    """Eq. 4: with learners copying a parent half the time, a pool well above N* still gains
    and one well below still loses, more slowly than when all copy the most skilled."""
    full = simulate(MODEL, None, {"generations": 400}, seed=10)
    half_up = simulate(MODEL, None, {"vertical_share": 0.5, "generations": 400}, seed=11)
    half_down = simulate(MODEL, None, {"vertical_share": 0.5, "learners": 100,
                                       "generations": 400}, seed=12)
    assert 0 < half_up.scalars["change_per_generation"] < full.scalars["change_per_generation"]
    assert half_down.scalars["change_per_generation"] < 0
    assert math.isclose(skill_change_rate(8.0, 1.0, 100, 0.5),
                        0.5 * skill_change_rate(8.0, 1.0, 100))
