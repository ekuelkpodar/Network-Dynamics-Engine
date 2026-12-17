"""Verification of PM-579 Self-organized dragon kings (dragon-king rule of
engine E1).

Source: Lin, Burghardt, Rohden, Noël, D'Souza, 'Self-organization of dragon
king failures', arXiv:1705.10831v3 (Phys. Rev. E 98, 022127 (2018)).  The
source runs N = 10^6; these tests use random 3-regular graphs of 20 000
nodes, waiting 5N time steps and measuring over the next 15N, as the source
does.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from unde import analytic, simulate
from unde.substrates import random_regular

N = 20_000
_G = random_regular(N, 3, seed=1)


@cache
def _run(eps: float, contagion: str = "complex", sweeps: int = 20) -> Any:
    variant = "inoculation" if contagion == "inoculation" else None
    return simulate("PM-579", _G, seed=1, max_steps=sweeps, variant=variant, epsilon=eps)


def _measured(r: Any) -> dict[str, np.ndarray]:
    keep = r.events["time_step"] >= 5 * N
    return {k: np.asarray(v)[keep] for k, v in r.events.items()}


def _slope(sizes: np.ndarray) -> float:
    """Exponent of P(s) for 1 <= s <= 300, from a log-binned histogram."""
    bins = np.unique(np.logspace(0, 2.5, 12).astype(int))
    h, _ = np.histogram(sizes, bins=bins)
    mid = np.sqrt(bins[:-1] * bins[1:])
    ok = h > 0
    return float(np.polyfit(np.log(mid[ok]), np.log(h[ok] / np.diff(bins)[ok]), 1)[0])


def test_inoculation_failures_stay_in_one_weak_cluster() -> None:
    """IN model: strong nodes never fail, so every failure is exactly the
    weak-node cluster that was hit (site percolation), with no dragon kings.
    In the steady state reinforcement balances degradation:
    epsilon x (failed weak nodes per time step) = 1 - <p>.  The small
    failures fall off as a power law near the source's alpha = -1.11
    (Fig. 1c, epsilon = 3.2e-4)."""
    for eps in (1e-3, 3.2e-4):
        r = _run(eps, "inoculation")
        e = _measured(r)
        assert np.array_equal(e["failure_size"], e["first_cluster"])
        assert not e["one_step"].any()
        assert r.scalars["dragon_kings"] == 0
        balance = eps * e["failure_size"].sum() / (15 * N)
        assert abs(balance / (1.0 - r.scalars["weak_share"]) - 1.0) < 0.03
    assert -1.25 < _slope(_measured(_run(3.2e-4, "inoculation"))["failure_size"]) < -1.0


def test_complex_contagion_makes_dragon_kings() -> None:
    """CC model (Fig. 1d): besides a power law of small failures (alpha near
    -1.24 in the source), failures of more than 99.9% of the nodes occur, far
    more often than failures of between 30% and 99.9%: an outlier bump."""
    r = _run(1e-3)
    s = _measured(r)["failure_size"]
    dk = int(np.count_nonzero(s > 0.999 * N))
    mid = int(np.count_nonzero((s > 0.3 * N) & (s <= 0.999 * N)))
    assert dk == r.scalars["dragon_kings"] and dk > 1000
    assert dk > 3 * mid
    assert -1.45 < _slope(s) < -1.1


def test_weak_share_settles() -> None:
    """Fig. 1a, b and Figs. S5, S6: the weak share p(t) settles after 5N time
    steps.  In the IN model it hardly depends on epsilon; the CC model
    settles at a lower weak share, as large cascades reinforce more nodes."""
    for eps in (1e-3, 3.2e-4):
        for contagion in ("inoculation", "complex"):
            w = np.asarray(_run(eps, contagion).series["weak share"])
            assert np.std(w[len(w) // 2:]) < 0.01
    p_in = [_run(eps, "inoculation").scalars["weak_share"] for eps in (1e-3, 3.2e-4)]
    p_cc = [_run(eps).scalars["weak_share"] for eps in (1e-3, 3.2e-4)]
    assert abs(p_in[0] - p_in[1]) < 0.01
    assert 0.5 < min(p_in) and max(p_in) < 0.65
    assert max(p_cc) < min(p_in) - 0.05


def test_one_step_cascade_matches_the_birthday_problem() -> None:
    """Eqs. S4 to S6: the chance that a failing weak-node cluster of size
    C_w,1 takes a bridging strong node with it grows like the birthday
    problem with L = C_w,1 + 2 people and N_eff days.  The measured chance
    matches when strong nodes with two weak neighbours are counted as
    bridges as well; the source's N_eff, which counts only those with three,
    gives a chance about 1.6 times too small (see REGISTRY_ISSUES)."""
    r = _run(1e-3)
    sc = r.scalars
    e = _measured(r)
    c, one = e["first_cluster"], e["one_step"]
    full = analytic.dragon_effective_days(N, sc["weak_share"], sc["strong_weak_neighbours"],
                                          sc["strong_three_weak"], sc["strong_two_weak"])
    source = analytic.dragon_effective_days(N, sc["weak_share"], sc["strong_weak_neighbours"],
                                            sc["strong_three_weak"])
    for lo in (10, 20, 40, 80, 160):
        m = (c >= lo) & (c < 2 * lo)
        assert m.sum() > 1000
        sim = one[m].mean()
        want = analytic.dragon_one_step_probability(c[m], full).mean()
        assert abs(sim - want) < 0.03 + 0.1 * want
        if sim > 0.05:
            assert analytic.dragon_one_step_probability(c[m], source).mean() < sim
    assert 0.3 < analytic.dragon_one_step_critical_size(source) / np.sqrt(N) < 3.0
