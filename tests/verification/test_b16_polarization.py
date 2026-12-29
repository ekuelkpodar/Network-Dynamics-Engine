"""PM-475, issue-interest polarization model.

Checked against D. Baldassarri and P. Bearman, 'Dynamics of political
polarization' (American Sociological Review 72 (2007) 784-811): the three
worked scenarios of Eq. 5 and Table 2; pairs talk at the rate of Eq. 3;
over 500 iterations attitudes spread and flatten (variance up about
threefold, kurtosis down to about -1.3, Fig. 2); takeoff (HH index above
0.4, Eq. 6) is the exception (13 percent of runs, Fig. 1); in takeoff runs
the most discussed issue is the most polarized one (Fig. 5).
"""

from __future__ import annotations

from functools import cache

import numpy as np

from unde import simulate
from unde.engines.e12_polarization import _seed, distances, iteration, talk
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-475")
RUNS = 100


@cache
def _runs() -> tuple[dict[str, float], ...]:
    return tuple(simulate(MODEL, None, {}, seed=s, max_time=500).scalars for s in range(RUNS))


def test_worked_scenarios_of_eq_5_and_table_2() -> None:
    """Scenarios 1-3: a = (50, -23, 6, 11), b = (20, 30, -50, 4) reinforce to 50.6 and
    21.5; with a_1 = -50 they conflict to -50.6 and 21.5; with a = (-50, 23, -6, 11)
    they compromise to -49.4 and 18.5 (mu = 1, the scale the scenarios use)."""
    cases = [((50, -23, 6, 11), (50.6, 21.5)), ((-50, -23, 6, 11), (-50.6, 21.5)),
             ((-50, 23, -6, 11), (-49.4, 18.5))]
    for a, want in cases:
        x = np.array([a, (20, 30, -50, 4)], float)
        assert talk(x, 0, 1, 1.0) == 0
        assert np.allclose(x[:, 0], want)
        assert np.array_equal(x[:, 1:], np.array([a, (20, 30, -50, 4)], float)[:, 1:])


def test_selection_follows_eq_3() -> None:
    """Eq. 3: the number of discussions in the first iteration averages
    sum_ab eta (m_a^2 + m_b^2)(1 - lambda_ab) / 100, about 230 for the default start."""
    rng = np.random.default_rng(7)
    x0 = np.clip(rng.normal(0, 33.3, (100, 4)), -100, 100)
    d = distances(x0)
    lam0 = d[np.triu_indices(100, 1)].mean()
    m2 = np.abs(x0).mean(axis=1) ** 2
    iu = np.triu_indices(100, 1)
    want = np.sum(0.005 * (m2[iu[0]] + m2[iu[1]]) * (1 - lam0) / 100)
    got = []
    for s in range(300):
        _seed(s)
        x, lam = x0.copy(), np.full((100, 100), lam0)
        got.append(iteration(x, lam, 0.005, 0.1, np.zeros(4, np.int64),
                             np.zeros((100, 100), np.int64)))
    assert abs(np.mean(got) / want - 1) < 0.02
    assert 150 < want < 300


def test_attitudes_spread_and_flatten() -> None:
    """Figs. 2 and 5: from roughly normal issues (variance near 33.3^2, kurtosis near 0)
    the variance grows about threefold by t = 500 and the kurtosis falls below -1."""
    runs = _runs()
    var = np.median([s["mean_variance"] for s in runs])
    kurt = np.median([s["mean_kurtosis"] for s in runs])
    assert 2.5 * 1000 < var < 4.5 * 1100
    assert -1.8 < kurt < -1.0


def test_takeoff_is_the_exception() -> None:
    """Fig. 1 and Eq. 6: most runs end with attention spread over the four issues (HH
    index mostly near 0.3, its minimum being 0.25); a minority, 13 percent in the
    source, take off with HH > 0.4."""
    hh = np.array([s["hh_index"] for s in _runs()])
    assert hh.min() >= 0.25
    assert 0.28 < np.median(hh) < 0.36
    assert 0.05 < np.mean(hh > 0.4) < 0.35


def test_takeoff_issue_polarizes_most() -> None:
    """Fig. 5: in takeoff runs the most discussed issue has a larger variance and a lower
    kurtosis (a bimodal split) than the other issues."""
    take = [s for s in _runs() if s["takeoff"]]
    assert len(take) >= 5
    wider, flatter = [], []
    for s in take:
        top = s["top_issue"]
        rest = [i for i in range(1, 5) if i != top]
        wider.append(s[f"variance_{top}"] > np.mean([s[f"variance_{i}"] for i in rest]))
        flatter.append(s[f"kurtosis_{top}"] < np.mean([s[f"kurtosis_{i}"] for i in rest]))
    assert np.mean(wider) >= 0.8
    assert np.mean(flatter) >= 0.6
