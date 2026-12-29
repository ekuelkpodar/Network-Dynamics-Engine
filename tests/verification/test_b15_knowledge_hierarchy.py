"""PM-559, problem escalation in a knowledge-based hierarchy.

Checked against L. Garicano, J. Polit. Econ. 108 (2000) 874-904: the
closed-form optimum (11)-(14) and footnote 8's identity, the optimum of
output per capita (8) found numerically, the frequency 1 - F(z_w) =
[h(lambda/c - ln h)]^-1 and delay E d = [h(lambda/c - ln h - 1)]^-1 of
Section III.B against simulated escalation, the pyramid of Proposition 4
with layers fully occupied by helping (7), equation (15), and the signs of
Propositions 5-7.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from unde import simulate
from unde.engines.e9_knowledge_hierarchy import (
    layers_needed,
    optimum,
    output_per_capita,
    unsolved_after,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-559")
CASES = [(1.0, 0.1, 0.5), (2.0, 0.05, 0.2), (1.0, 0.2, 1.5), (0.5, 0.01, 0.05)]


def test_closed_form_optimum_equations_11_to_14() -> None:
    """(12) z_w = z_s + ln(h)/lambda, (13) s = exp(lambda z_s), (14) equals (8) at the optimum,
    and footnote 8: exp(lambda z_s) = lambda z_s + 1 + (lambda/c) y*."""
    for lam, c, h in CASES:
        o = optimum(lam, c, h)
        assert o["interior"]
        assert math.isclose(o["z_w"], o["z_s"] + math.log(h) / lam, rel_tol=1e-12)
        assert math.isclose(math.exp(lam * o["z_s"]), o["span"], rel_tol=1e-12)
        z = np.r_[o["z_w"], np.full(400, o["z_s"])]
        assert math.isclose(output_per_capita(lam, c, h, z), o["output"], rel_tol=1e-10)
        assert math.isclose(math.exp(lam * o["z_s"]),
                            lam * o["z_s"] + 1 + lam / c * o["output"], rel_tol=1e-10)


def test_optimum_maximizes_output_per_capita_equation_8() -> None:
    """Maximizing (8) numerically over the first seven knowledge lengths (the rest equal to
    the last) recovers z_w* and z_s* (the same z_s at every layer) and y*."""
    for lam, c, h in CASES[:3]:
        o = optimum(lam, c, h)

        def neg(x: np.ndarray, lam: float = lam, c: float = c, h: float = h) -> float:
            return -output_per_capita(lam, c, h, np.r_[x, np.full(60, x[-1])])

        r = minimize(neg, np.ones(7), method="Nelder-Mead",
                     options={"maxiter": 40_000, "xatol": 1e-10, "fatol": 1e-13})
        assert abs(-r.fun - o["output"]) < 1e-9
        assert abs(r.x[0] - o["z_w"]) < 2e-3
        assert np.allclose(r.x[1:5], o["z_s"], atol=2e-3)


def test_escalation_matches_frequency_and_delay() -> None:
    """Simulated problems: the share passed up is 1 - F(z_w) = 1/(h s) and the mean number of
    layers asked is E d = 1/(h (s - 1)); each layer solves a share 1 - 1/s of what reaches it."""
    for i, (lam, c, h) in enumerate(CASES[:3]):
        o = optimum(lam, c, h)
        r = simulate(MODEL, None, {"lam": lam, "cost": c, "helping": h, "layers": 40.0,
                                   "problems": 100_000.0}, seed=i)
        s = r.scalars
        n = s["problems"]
        se = math.sqrt(o["asked"] * (1 - o["asked"]) / n)
        assert abs(s["asked_problem_solvers"] - o["asked"]) < 4 * se
        assert abs(s["mean_layers_asked"] - o["delay"]) < 0.03 * o["delay"] + 0.002
        assert abs(s["theory_delay"] - o["delay"]) < 1e-15
        reach = o["asked"]
        for k in range(3):
            expect = reach * (1 - 1 / o["span"])
            assert abs(s["solved_by_layer"][k] - expect) < 5 * math.sqrt(expect / n) + 1e-4
            reach /= o["span"]


def test_pyramid_and_time_constraint_propositions_4() -> None:
    """Proposition 4 and (7): every layer is smaller than the one below by the span s, the
    production floor holds (s - 1)/s of the workers, and each problem solver spends all her
    time helping (load one, up to sampling noise)."""
    r = simulate(MODEL, None, {"problems": 200_000.0, "layers": 30.0}, seed=7)
    s = r.scalars
    o = optimum(1.0, 0.1, 0.5)
    assert np.allclose(s["spans_of_control"][1:], o["span"], rtol=1e-12)
    assert all(a > b for a, b in zip(s["layer_shares"], s["layer_shares"][1:], strict=False))
    assert abs(s["layer_shares"][0] - o["worker_share"]) < 1e-9
    assert all(abs(x - 1) < 0.03 for x in s["helping_load"][:2])
    assert s["unsolved"] == 0


def test_layers_needed_equation_15() -> None:
    """Equation (15) as printed, ceil(-ln(delta h)/ln s), solves 1/(h s^L) = delta, while
    1 - F(z_w + L z_s) = 1/(h s^(L+1)): the printed count is one layer more than needed
    (or exact), never fewer.  Simulation agrees with 1 - F(z_w + L z_s)."""
    for lam, c, h in CASES:
        o = optimum(lam, c, h)
        for delta in (0.1, 0.01, 1e-4):
            printed = layers_needed(lam, c, h, delta)
            assert unsolved_after(lam, o["z_w"], o["z_s"], printed) <= delta
            assert unsolved_after(lam, o["z_w"], o["z_s"], printed) <= delta / o["span"] + 1e-15
            fewest = next(L for L in range(200)
                          if unsolved_after(lam, o["z_w"], o["z_s"], L) <= delta)
            assert printed - 1 <= fewest <= printed
    r = simulate(MODEL, None, {"layers": 1.0, "problems": 200_000.0}, seed=3)
    want = unsolved_after(1.0, *(optimum(1.0, 0.1, 0.5)[k] for k in ("z_w", "z_s")), 1)
    assert abs(r.scalars["unsolved"] - want) < 5 * math.sqrt(want / 200_000)


def test_comparative_statics_propositions_5_to_7() -> None:
    """Proposition 5 (cheaper communication, lower h): z_s and s up, z_w and F(z_w) down.
    Proposition 6 (cheaper learning, lower c): z_s, z_w and s up, delay down.  Proposition 7
    (less predictable, lower lambda): solvers asked more often, s down, delay up."""
    base = optimum(1.0, 0.1, 0.5)
    lo_h, lo_c, lo_lam = optimum(1.0, 0.1, 0.4), optimum(1.0, 0.08, 0.5), optimum(0.8, 0.1, 0.5)
    assert lo_h["z_s"] > base["z_s"] and lo_h["span"] > base["span"]
    assert lo_h["z_w"] < base["z_w"] and lo_h["asked"] > base["asked"]
    assert lo_c["z_s"] > base["z_s"] and lo_c["z_w"] > base["z_w"]
    assert lo_c["span"] > base["span"] and lo_c["delay"] < base["delay"]
    assert lo_c["asked"] < base["asked"]
    assert lo_lam["asked"] > base["asked"] and lo_lam["span"] < base["span"]
    assert lo_lam["delay"] > base["delay"]
    # Proposition 5: the effect of h on delay has no fixed sign
    signs = {np.sign(optimum(1.0, c, 2.05)["delay"] - optimum(1.0, c, 2.0)["delay"])
             for c in (0.3, 0.45)}
    assert signs == {-1.0, 1.0}


def test_given_knowledge_variant() -> None:
    """With knowledge set by hand, the optimum's output is the most an organization gets
    (equation (8) with other intervals is lower), and escalation follows the given
    intervals: a share exp(-lambda z_w) is passed up."""
    o = optimum(1.0, 0.1, 0.5)
    for zw, zs in ((1.0, 2.4), (2.5, 2.4), (1.7, 1.5), (1.7, 3.5)):
        r = simulate(MODEL, None, {"worker_knowledge": zw, "solver_knowledge": zs,
                                   "problems": 50_000.0}, seed=11, variant="given_knowledge")
        s = r.scalars
        assert s["output_per_capita"] < o["output"]
        p = math.exp(-zw)
        assert abs(s["asked_problem_solvers"] - p) < 5 * math.sqrt(p * (1 - p) / 50_000)
