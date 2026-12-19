"""Verification of PM-327, the leaky competing accumulator (M. Usher and
J. L. McClelland, Psychological Review 108 (2001) 550-592)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_lca import (
    lca_accuracy,
    lca_asymptotic_dprime,
    lca_dprime,
    lca_mean,
    lca_net_leak,
    lca_spread,
    lca_steady_activation,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-327")

# Section 3 holds the unitwise leak at k = 0.2 and varies beta to set the net leak
SECTION3: dict[str, Any] = {"alternatives": 2, "rho_correct": 0.6, "rho_other": 0.4, "leak": 0.2,
                            "inhibition": 0.1, "noise": 0.1, "dt_tau": 0.1, "threshold": 0.0,
                            "background": 0.0, "onset": 0}
# the Hick's law simulations: rho_c = 1, k = .5, beta = .2, sigma = .38, dt/tau = .1
HICK: dict[str, Any] = {"alternatives": 2, "rho_correct": 1.0, "rho_other": 0.0, "leak": 0.5,
                        "inhibition": 0.2, "noise": 0.38, "dt_tau": 0.1, "threshold": 1.0,
                        "background": 0.0, "onset": 0}


def _difference(params: dict[str, Any], steps: int, trials: int, variant: str | None = None,
                seed0: int = 0) -> np.ndarray:
    """The signed difference x1 - x2 over time, one row per trial."""
    rows = []
    for s in range(trials):
        r = simulate(M, None, params, seed=seed0 + s, max_steps=steps, variant=variant)
        rows.append(np.asarray(r.series["correct unit"]) - np.asarray(r.series["best other unit"]))
    return np.asarray(rows)


def test_difference_follows_the_ornstein_uhlenbeck_process() -> None:
    """Eq. 8: the difference variable is Gaussian with the stated mean and spread."""
    trials = 400
    diff = _difference(SECTION3, 200, trials, variant="linear")
    nu = SECTION3["rho_correct"] - SECTION3["rho_other"]
    k = lca_net_leak(SECTION3["leak"], SECTION3["inhibition"])
    assert k == pytest.approx(0.1)
    for step in (10, 25, 50, 100, 199):
        t = step * SECTION3["dt_tau"]
        mean, spread = lca_mean(nu, k, t), lca_spread(SECTION3["noise"], k, t)
        # the sampling error of a mean over 400 trials is spread / 20
        assert diff[:, step].mean() == pytest.approx(mean, abs=4 * spread / math.sqrt(trials))
        assert diff[:, step].std() == pytest.approx(spread, rel=0.12)
    # Eq. 10: the asymptotic d' the curve is heading for
    asy = lca_asymptotic_dprime(nu, SECTION3["noise"], k)
    assert asy == pytest.approx(2 * nu / SECTION3["noise"] * math.sqrt(1 / k))
    assert lca_dprime(nu, SECTION3["noise"], k, 200.0) == pytest.approx(asy, rel=1e-3)


def test_balanced_leak_and_inhibition_give_a_diffusion() -> None:
    """With k = beta the net leak vanishes and the difference diffuses (Section 3).

    The mean then grows linearly and the spread as the square root of
    time, instead of levelling off.
    """
    params = {**SECTION3, "inhibition": SECTION3["leak"]}
    assert lca_net_leak(params["leak"], params["inhibition"]) == 0.0
    trials = 400
    diff = _difference(params, 200, trials, variant="linear")
    nu, sigma = 0.2, params["noise"]
    for step in (25, 100, 199):
        t = step * params["dt_tau"]
        assert diff[:, step].mean() == pytest.approx(nu * t, rel=0.1)
        assert diff[:, step].std() == pytest.approx(sigma * math.sqrt(2 * t), rel=0.12)
    # and accuracy keeps climbing with time, as Section 3 says it must for K = 0
    acc = [(diff[:, s] > 0).mean() for s in (10, 50, 199)]
    assert acc[0] < acc[1] < acc[2]


def test_accuracy_follows_the_time_accuracy_function() -> None:
    """The truncated nonlinear model of Eq. 4 keeps the OU time-accuracy shape.

    Section 3 ran the nonlinear simulations to show that the shape of the
    curves is still the one set by K = k - beta; here the accuracy of
    those simulations is compared with the Gaussian of Eq. 8.
    """
    params = {**SECTION3, "noise": 0.15}
    diff = _difference(params, 200, 600)
    k = lca_net_leak(params["leak"], params["inhibition"])
    for step in (10, 25, 50, 100):
        t = step * params["dt_tau"]
        got = float((diff[:, step] > 0).mean())
        assert got == pytest.approx(lca_accuracy(0.2, params["noise"], k, t), abs=0.03)
    # a larger net leak lowers the accuracy the model can reach (Eq. 10)
    leaky = _difference({**params, "inhibition": 0.0}, 200, 600)
    assert (leaky[:, 199] > 0).mean() < (diff[:, 199] > 0).mean()
    assert lca_asymptotic_dprime(0.2, params["noise"], 0.2) < lca_asymptotic_dprime(0.2, params["noise"], k)


def test_lateral_inhibition_of_figure_1() -> None:
    """Fig. 1: a small input difference is amplified into a large one.

    Both units sit at the background activation I_0 / (1 + beta) until the
    stimulus arrives at t = 1; afterwards the unit with the slightly
    stronger input climbs while the other one is pushed back down.
    """
    fig1 = {"alternatives": 2, "rho_correct": 0.7, "rho_other": 0.6, "leak": 1.0, "inhibition": 1.0,
            "noise": 0.0, "dt_tau": 0.1, "threshold": 0.0, "background": 0.2, "onset": 10}
    r = simulate(M, None, fig1, seed=1, max_steps=60)
    x1 = np.asarray(r.series["correct unit"])
    x2 = np.asarray(r.series["best other unit"])
    background = lca_steady_activation(0.2, 1.0, 1.0, 2)
    assert background == pytest.approx(0.1)
    assert x1[10] == pytest.approx(x2[10], abs=1e-12)  # nothing tells the units apart yet
    assert x1[10] == pytest.approx(background, abs=0.02)
    assert x1[25] > x2[25] and x1[-1] > x2[-1]
    assert x2[-1] < x2[12]  # the loser falls below where the stimulus found it
    # the difference in activation far exceeds the 0.1 difference in input
    assert x1[-1] - x2[-1] > 4 * (fig1["rho_correct"] - fig1["rho_other"])
    assert r.scalars["chose_correct"] is True


def test_hicks_law() -> None:
    """Thresholds held to a fixed accuracy give response times linear in log N.

    The Hick's law section tunes the response threshold for each set size
    so that accuracy stays at a chosen level, and reports (Fig. 23) that
    the resulting times are close to linear in the log of the set size,
    with confusability raising both the slope and the intercept.
    """
    def measure(alternatives: int, rho_other: float, threshold: float,
                trials: int, seed0: int = 0) -> tuple[float, float]:
        params = {**HICK, "alternatives": alternatives, "rho_other": rho_other,
                  "threshold": threshold}
        correct, steps = 0, []
        for s in range(trials):
            r = simulate(M, None, params, seed=seed0 + s, max_steps=3000)
            if r.scalars["chose_correct"]:
                correct += 1
                steps.append(r.scalars["decision_steps"])
        return correct / trials, float(np.mean(steps))

    def tune(alternatives: int, rho_other: float, target: float = 0.95) -> tuple[float, float]:
        low, high = 0.05, 4.0
        for _ in range(7):
            mid = (low + high) / 2
            accuracy, _ = measure(alternatives, rho_other, mid, 150)
            if accuracy < target:
                low = mid
            else:
                high = mid
        accuracy, time = measure(alternatives, rho_other, high, 400)
        return accuracy, time

    sizes = (2, 4, 8)
    curves = {}
    for rho_other in (0.0, 0.2):
        times = []
        for alternatives in sizes:
            accuracy, time = tune(alternatives, rho_other)
            assert accuracy == pytest.approx(0.95, abs=0.04)
            times.append(time)
        assert times[0] < times[1] < times[2]  # more alternatives, longer decisions
        logs = np.log(sizes)
        slope, intercept = np.polyfit(logs, times, 1)
        residual = times - (slope * logs + intercept)
        assert slope > 0
        # close to linear in log N: the fit leaves less than a tenth of the range over
        assert max(abs(residual)) < 0.1 * (times[-1] - times[0]) + 1.0
        curves[rho_other] = (slope, intercept, times)
    # confusable alternatives take longer and lift the whole curve
    assert curves[0.2][2][0] > curves[0.0][2][0]
    assert curves[0.2][1] > curves[0.0][1]


def test_truncation_keeps_the_same_winner() -> None:
    """Section 2: for two alternatives the truncation does not change the choice.

    Which unit is the more active one is the same with and without the
    truncation at zero, so the accuracy of a time-controlled task is the
    same either way; the truncation does hold the activations themselves
    above zero.
    """
    params = {**SECTION3, "noise": 0.12}
    straight = _difference(params, 150, 300, variant="linear")
    truncated = _difference(params, 150, 300)
    assert ((straight[:, 149] > 0) == (truncated[:, 149] > 0)).mean() > 0.95
    assert (truncated[:, 149] > 0).mean() == pytest.approx((straight[:, 149] > 0).mean(), abs=0.03)
    # the linear run lets a unit go negative; the truncated run does not
    many = {**params, "alternatives": 6, "rho_other": 0.05, "noise": 0.2}
    linear_run = simulate(M, None, many, seed=3, max_steps=150, variant="linear")
    truncated_run = simulate(M, None, many, seed=3, max_steps=150)
    assert float(linear_run.node["activation"].min()) < 0.0
    assert float(truncated_run.node["activation"].min()) >= 0.0
