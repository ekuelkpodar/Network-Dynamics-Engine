"""The balanced network of two-state units (PM-219) against its source: C. van
Vreeswijk and H. Sompolinsky, 'Chaos in neuronal networks with balanced
excitatory and inhibitory activity', Science 274, 1724-1726 (1996).

Checked: a small network in which every unit is connected to every other and
all thresholds of a population are equal, where the numbers of active units
form a Markov chain that is solved here exactly; the linear relation of the
balanced state (Eq. 3) by hand; the activities of a large network against the
Gaussian theory that follows from the source's Eqs. 1-2; the balance itself:
large excitatory and inhibitory inputs that cancel to the order of the
threshold, activities that rise linearly with the external activity, and a
broad distribution of activity over the units.

Not asserted: the slopes of the source's Fig. 2B (about 1.7 and 1.4).  With
the parameters printed in its caption the source's own Eq. 3 gives slopes of
exactly 1, and so does the simulation; see REGISTRY_ISSUES 20.B.2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import analytic, simulate

# the caption of Fig. 2: J_E0, J_I0, J_EE, J_IE, J_EI, J_II
J = (1.0, 0.8, 1.0, 1.0, -2.0, -1.8)
THETA = (1.0, 0.8)


def _chain(n: int, m0: float, tau: float, steps: int) -> tuple[float, float, np.ndarray]:
    """n excitatory and n inhibitory units, K = n (every unit sends to every
    other), equal thresholds theta_k sqrt(K).  The state is (a, b), the numbers
    of active excitatory and inhibitory units.  Returns the expected shares of
    active units averaged over the states after updates 1..steps, and the
    distribution after the last update, from the all-quiescent start."""
    j_e0, j_i0, j_ee, j_ie, j_ei, j_ii = J
    root = math.sqrt(n)
    p_exc = n / (n + n / tau)
    size = (n + 1) * (n + 1)
    move = np.zeros((size, size))
    for a in range(n + 1):
        for b in range(n + 1):
            here = a * (n + 1) + b
            # an excitatory unit is picked; it is active with probability a / n
            for own, chance in ((1, a / n), (0, 1 - a / n)):
                if chance == 0:
                    continue
                on = n * j_e0 * m0 + j_ee * (a - own) + j_ei * b > THETA[0] * root
                move[here, (a - own + on) * (n + 1) + b] += p_exc * chance
            for own, chance in ((1, b / n), (0, 1 - b / n)):
                if chance == 0:
                    continue
                on = n * j_i0 * m0 + j_ie * a + j_ii * (b - own) > THETA[1] * root
                move[here, a * (n + 1) + (b - own + on)] += (1 - p_exc) * chance
    dist = np.zeros(size)
    dist[0] = 1.0
    a_of = np.repeat(np.arange(n + 1), n + 1) / n
    b_of = np.tile(np.arange(n + 1), n + 1) / n
    mean_a = mean_b = 0.0
    for _ in range(steps):
        dist = dist @ move
        mean_a += float(dist @ a_of) / steps
        mean_b += float(dist @ b_of) / steps
    return mean_a, mean_b, dist


def test_fully_connected_units_match_the_exact_markov_chain() -> None:
    # 8 units per population and m0 = 0.9: the chain keeps moving (it is not absorbed in one state)
    n, m0, tau, t_end = 8, 0.9, 0.9, 30.0
    steps = round(t_end * (n + n / tau))
    assert steps == 507
    want_a, want_b, last = _chain(n, m0, tau, steps)
    assert 0.1 < want_a < 0.9 and 0.1 < want_b < 0.9 and last.max() < 0.6
    params: dict[str, Any] = {"n_excitatory": n, "n_inhibitory": n, "k_inputs": n, "external_activity": m0,
                              "threshold_spread": 0.0, "inhibitory_time": tau}
    runs = 600
    shares = np.empty((runs, 2))
    final = np.zeros((n + 1) * (n + 1))
    for seed in range(runs):
        run = simulate("PM-219", max_time=t_end, seed=seed, **params)
        assert run.scalars["updates"] == steps and run.scalars["links"] == 2 * n * (2 * n - 1)
        share, state = run.events["active_share"], run.events["active"]
        shares[seed] = share[:n].mean(), share[n:].mean()
        final[state[:n].sum() * (n + 1) + state[n:].sum()] += 1
    error = shares.std(axis=0, ddof=1) / math.sqrt(runs)
    assert abs(shares[:, 0].mean() - want_a) < 4 * error[0]
    assert abs(shares[:, 1].mean() - want_b) < 4 * error[1]
    assert error.max() < 0.01
    # the distribution of the last state over the runs against the chain's: total variation distance.
    # Its expected value for 600 samples is below sum_s sqrt(p_s (1 - p_s) / 600) / 2
    noise = 0.5 * float(np.sqrt(last * (1 - last) / runs).sum())
    assert 0.5 * np.abs(final / runs - last).sum() < 2 * noise
    assert np.all(final[last == 0] == 0)  # no run ends in a state the chain cannot reach


def test_linear_relation_of_eq_3_by_hand() -> None:
    """The caption of Fig. 2: J = [[1, -2], [1, -1.8]], det = 0.2,
    J^-1 = [[-9, 10], [-5, 5]].  Eq. 3 with K = 1000, m0 = 0.08:
    m_E = 9 (0.08 - 1/31.6228) - 10 (0.064 - 0.8/31.6228) = 0.08 - 1/31.6228 = 0.0483772,
    m_I = 5 (0.08 - 1/31.6228) - 5 (0.064 - 0.8/31.6228) = 0.08 - 1/31.6228 = 0.0483772:
    both activities are m0 - 1/sqrt(K), slopes of 1 in m0."""
    for m0 in (0.05, 0.08, 0.2):
        m_e, m_i = analytic.balanced_linear_rates(m0, 1000.0, *J, *THETA)
        assert m_e == pytest.approx(m0 - 1 / math.sqrt(1000.0), abs=1e-12)
        assert m_i == pytest.approx(m0 - 1 / math.sqrt(1000.0), abs=1e-12)
    assert analytic.balanced_linear_rates(0.08, 1000.0, *J, *THETA)[0] == pytest.approx(0.0483772, abs=1e-7)
    # 'the activities are thresholded to zero when the above relations yield negative values'
    assert analytic.balanced_linear_rates(0.02, 1000.0, *J, *THETA) == (0.0, 0.0)
    # other strengths: J = [[2, -3], [1, -1]], J^-1 = [[-1, 3], [-1, 2]], K = 100, m0 = 0.3,
    # J_0 m0 - theta / 10 = (0.3 - 0.1, 0.15 - 0.05) = (0.2, 0.1): m_E = 0.2 - 0.3 -> 0 (negative), m_I = 0.2 - 0.2 = 0
    assert analytic.balanced_linear_rates(0.3, 100.0, 1.0, 0.5, 2.0, 1.0, -3.0, -1.0, 1.0, 0.5) == (0.0, pytest.approx(0.0, abs=1e-12))
    # J = [[1, -2], [2, -3]], det = 1, J^-1 = [[-3, 2], [-2, 1]], K = 400, m0 = 0.5, J_0 = (1, 1.2), theta = (2, 2):
    # (0.5 - 0.1, 0.6 - 0.1) = (0.4, 0.5): m_E = 3 * 0.4 - 2 * 0.5 = 0.2, m_I = 2 * 0.4 - 0.5 = 0.3
    assert analytic.balanced_linear_rates(0.5, 400.0, 1.0, 1.2, 1.0, 2.0, -2.0, -3.0, 2.0, 2.0) == pytest.approx((0.2, 0.3))
    with pytest.raises(ValueError, match="no inverse"):
        analytic.balanced_linear_rates(0.1, 100.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)


def _gaussian_by_iteration(m0: float, k: float, spread: float) -> tuple[float, float]:
    """The self-consistent activities for Gaussian inputs with the mean and
    variance of Eqs. 1-2, found here by relaxation (an independent route to
    what ``balanced_gaussian_rates`` solves with a root finder)."""
    from scipy.stats import norm

    j_e0, j_i0, j_ee, j_ie, j_ei, j_ii = J
    grid = np.linspace(0.0, spread, 2001)
    m_e = m_i = m0
    for _ in range(200000):
        new = []
        for j0, je, ji, theta in ((j_e0, j_ee, j_ei, THETA[0]), (j_i0, j_ie, j_ii, THETA[1])):
            mean = k * (j0 * m0 + je * m_e + ji * m_i)
            sd = math.sqrt(k * (je * je * m_e + ji * ji * m_i))
            new.append(float(norm.sf(((theta + grid) * math.sqrt(k) - mean) / sd).mean()))
        step_e, step_i = new[0] - m_e, new[1] - m_i
        m_e, m_i = m_e + 0.002 * step_e, m_i + 0.002 * step_i / 0.9
        if abs(step_e) + abs(step_i) < 1e-10:
            break
    return m_e, m_i


@pytest.mark.parametrize("m0", [0.08, 0.2])
def test_activities_follow_the_gaussian_theory_of_eqs_1_2(m0: float) -> None:
    """Note 8: for large K the input of a unit is Gaussian with the mean of Eq. 1
    and the variance of Eq. 2; a unit is active when its input exceeds its
    threshold.  The simulated network (K = 1000, 5000 units per population)
    lies 1 to 4 per cent below this theory, which is for an infinite network
    (with 3000 units 8 per cent, with 10 000 units 1 to 3 per cent: measured)."""
    theory = analytic.balanced_gaussian_rates(m0, 1000.0, *J, *THETA, 0.3)
    assert theory == pytest.approx(_gaussian_by_iteration(m0, 1000.0, 0.3), rel=2e-4)
    run = simulate("PM-219", max_time=120.0, seed=7, external_activity=m0)
    got = run.scalars["late_activity_excitatory"], run.scalars["late_activity_inhibitory"]
    assert got[0] == pytest.approx(theory[0], rel=0.05) and got[1] == pytest.approx(theory[1], rel=0.05)
    assert got[0] < got[1]  # the inhibitory population is the more active one for these strengths
    # the same averages from the time every unit spent active (the whole run, start included)
    share = run.events["active_share"]
    assert share[:5000].mean() == pytest.approx(got[0], rel=0.03)
    assert share[5000:].mean() == pytest.approx(got[1], rel=0.03)


def test_balance_large_inputs_cancel_and_rates_rise_linearly() -> None:
    k, root = 1000.0, math.sqrt(1000.0)
    levels = (0.08, 0.14, 0.20)
    runs = [simulate("PM-219", max_time=120.0, seed=3, external_activity=m0) for m0 in levels]
    m_e = np.array([r.scalars["late_activity_excitatory"] for r in runs])
    m_i = np.array([r.scalars["late_activity_inhibitory"] for r in runs])
    # Eq. 3: both activities rise with slope 1 in m0 for the printed strengths
    assert np.polyfit(levels, m_e, 1)[0] == pytest.approx(1.0, abs=0.08)
    assert np.polyfit(levels, m_i, 1)[0] == pytest.approx(1.0, abs=0.08)
    # linear: the middle point lies on the line through the outer two
    assert m_e[1] == pytest.approx(0.5 * (m_e[0] + m_e[2]), rel=0.04)
    assert m_i[1] == pytest.approx(0.5 * (m_i[0] + m_i[2]), rel=0.04)
    for m0, run, a, b in zip(levels, runs, m_e, m_i, strict=True):
        # the two parts of the mean input of an excitatory unit (Eq. 1), in units of its lowest threshold
        excitatory = k * (J[0] * m0 + J[2] * a) / (THETA[0] * root)
        inhibitory = k * J[4] * b / (THETA[0] * root)
        net = run.series["input_excitatory"][100:].mean()
        assert net == pytest.approx(excitatory + inhibitory, abs=0.1)
        assert excitatory > 4 and inhibitory < -3.5  # each several thresholds
        assert 0.0 < net < 1.0  # what is left is below the threshold on average: firing is driven by fluctuations
        assert 0.0 < run.series["input_inhibitory"][100:].mean() < 1.0
    # the activity differs widely between units and is skewed (the text on Fig. 3A)
    share = runs[0].events["active_share"][:5000]
    assert share.std() > 0.7 * share.mean() and np.median(share) < 0.85 * share.mean()
    assert (share > 2 * share.mean()).mean() > 0.05 and share.max() < 1.0
    # nothing outside: with no external input and a quiescent start nothing turns on
    silent = simulate("PM-219", max_time=20.0, seed=3, external_activity=0.0, n_excitatory=500,
                      n_inhibitory=500, k_inputs=100)
    assert silent.series["activity_excitatory"].max() == 0 and silent.series["activity_inhibitory"].max() == 0
    # without inhibition onto the excitatory units the balance is lost and they saturate (note 9)
    runaway = simulate("PM-219", max_time=20.0, seed=3, j_ei=0.0, n_excitatory=500, n_inhibitory=500, k_inputs=100,
                       external_activity=0.2)
    assert runaway.scalars["late_activity_excitatory"] > 0.99
