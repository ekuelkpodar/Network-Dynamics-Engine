"""PM-517, the sovereign-bank doom loop.

Checked against V. Acharya, I. Drechsler and P. Schnabl, 'A pyrrhic victory?
Bank bailouts and sovereign credit risk' (J. Finance 69 (2014) 2689-2739),
Sections I-II: the Laffer curve of Lemmas 2-3, Lemma 1, the bond price and
default probability of Eqs. (9)-(10), the comparative statics of
Propositions 1-3, and the jump to total default and the shape of welfare
in H described with Figures 3-4.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_doom_loop import (
    bond_price_uniform,
    default_probability_uniform,
    laffer_peak,
    tax_revenue,
)
from unde.engines.e11_doom_loop import Economy
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-517")
BASE = {p.name: float(p.default) for p in MODEL.params}  # type: ignore[arg-type]


def _solve(regime: str = "uncertain", **change: float) -> dict[str, float]:
    return Economy(BASE | change, regime).solve()


def _increasing(xs: list[float]) -> bool:
    return all(b > a for a, b in zip(xs, xs[1:], strict=False))


def test_laffer_curve_of_lemmas_2_and_3() -> None:
    """Revenue theta V(K1) rises from zero, peaks at theta_max = 1 - gamma, then falls; it is
    concave below the peak; the engine's revenue agrees with the closed form."""
    for gamma in (0.1, 0.2, 0.4):
        econ = Economy(BASE | {"gamma": gamma}, "uncertain")
        th = np.linspace(1e-3, 0.999, 4001)
        t = econ.revenue(th)
        assert abs(th[int(np.argmax(t))] - laffer_peak(gamma)) < 1e-3
        below = th < laffer_peak(gamma)
        assert np.all(np.diff(t[below]) > 0) and np.all(np.diff(t[~below]) < 0)
        assert np.all(np.diff(t[below], 2) < 0)
        assert np.allclose(t, [tax_revenue(x, gamma) for x in th])


def test_transfer_raises_solvency_and_services_lemma_1() -> None:
    """A larger transfer T0 (more new bonds at a fixed tax rate) raises the banks' solvency
    probability and their supply of financial services."""
    econ = Economy(BASE | {"l1": 0.8}, "uncertain")
    out = econ.outcome(np.full(50, 0.4), np.linspace(0.25, 0.6, 50))
    assert _increasing(out["T0"].tolist())
    assert _increasing(out["p_solv"].tolist()) and _increasing(out["s0"].tolist())


def test_bond_price_and_default_probability_eqs_9_10() -> None:
    """P0 = E[min(1, R/H)] and p_def = P(R < H) for R ~ U[0.6, 1.4]: the engine, the closed
    forms and a Monte Carlo estimate agree; P0 = 1 below the support, (a+b)/(2H) above it,
    and the CDS fee is 1 - P0."""
    rng = np.random.default_rng(1)
    r = rng.uniform(0.6, 1.4, size=400_000)
    econ = Economy(BASE, "uncertain")
    for h in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 2.0):
        p0, pdef, _ = econ.bond(h)
        assert abs(float(p0) - bond_price_uniform(h, 0.6, 1.4)) < 1e-12
        assert abs(float(pdef) - default_probability_uniform(h, 0.6, 1.4)) < 1e-12
        assert abs(float(p0) - np.minimum(1, r / h).mean()) < 2e-3
        assert abs(float(pdef) - (r < h).mean()) < 3e-3
    s = simulate(MODEL, None, {}, seed=1, variant="single").scalars
    assert abs(s["cds"] - (1 - s["P0"])) < 1e-15


def test_proposition_1_under_certainty() -> None:
    """Under (A1)-(A2) the optimal tax rate is below theta_max, revenue rises with the debt
    overhang L1 and with existing debt N_D, and the transfer T0 = T - N_D rises with L1 and
    falls with N_D (m = 1.3 >= 2 x 0.3)."""
    assert BASE["m"] >= 2 * BASE["share"]
    l1s = np.linspace(0.6, 1.0, 9)
    runs = [_solve("certain_solvent", l1=x) for x in l1s]
    assert all(r["theta"] < laffer_peak(BASE["gamma"]) for r in runs)
    assert all(abs(r["T0"] - (r["T"] - BASE["n_d"])) < 1e-12 and r["H"] == 1 for r in runs)
    assert _increasing([r["T"] for r in runs]) and _increasing([r["T0"] for r in runs])
    nds = np.linspace(0.02, 0.12, 6)
    runs = [_solve("certain_solvent", l1=0.9, n_d=x) for x in nds]
    assert _increasing([r["T"] for r in runs])
    assert _increasing([-r["T0"] for r in runs])
    # the optimum is unique: welfare is single-peaked in the tax rate
    econ = Economy(BASE | {"l1": 0.9}, "certain_solvent")
    w = econ.outcome(np.linspace(0.01, 0.79, 400), np.ones(400))["welfare"]
    w = w[np.isfinite(w)]
    k = int(np.argmax(w))
    assert np.all(np.diff(w[:k + 1]) > 0) and np.all(np.diff(w[k:]) < 0)


def test_proposition_2_net_benefit_of_default() -> None:
    """With certain output and default allowed (H = 1 or H -> infinity) the net benefit of
    defaulting rises with the debt overhang L1 and with existing debt N_D, and falls with the
    banks' share k_A of the old bonds and with the default loss D."""
    def nb(**c: float) -> float:
        return _solve("certain_default", **c)["net_benefit_of_default"]

    assert _increasing([nb(l1=x) for x in np.linspace(0.5, 0.95, 10)])
    assert _increasing([nb(l1=0.8, n_d=x) for x in np.linspace(0.02, 0.2, 10)])
    assert _increasing([-nb(l1=0.8, n_d=0.15, k_a=x) for x in np.linspace(0.0, 1.0, 6)])
    assert _increasing([-nb(l1=0.8, default_loss=x) for x in np.linspace(0.0, 0.2, 6)])


def test_proposition_3_overhang_raises_insolvency_ratio() -> None:
    """Where the optimum is interior (a < H < b, finite) a larger debt overhang raises both the
    insolvency ratio H, and with it the default probability, and the expected tax revenue T:
    financial credit risk spills over onto sovereign credit risk."""
    runs = [_solve(l1=x) for x in np.linspace(0.75, 0.92, 8)]
    assert all(0.6 < r["H"] < 1.4 and not r["full_dilution"] for r in runs)
    assert _increasing([r["H"] for r in runs]) and _increasing([r["T"] for r in runs])
    assert _increasing([r["p_def"] for r in runs]) and _increasing([-r["P0"] for r in runs])


def test_jump_to_total_default_and_rising_welfare_past_the_support() -> None:
    """Figure 4: along the default sweep of L1 the bond price falls, then jumps to zero where
    total default (H -> infinity) becomes optimal, and stays there. Figure 3: holding the tax
    rate, welfare rises again in H once H passes the top of the support of R_V."""
    s = simulate(MODEL, None, {}, seed=1).scalars
    full = s["sweep_full_dilution"]
    first = full.index(True)
    assert 0 < first and all(full[first:]) and not any(full[:first])
    p0 = s["sweep_P0"]
    assert all(b <= a + 1e-12 for a, b in zip(p0[:first], p0[1:first], strict=False))
    assert p0[first - 1] > 0.8 and all(x == 0 for x in p0[first:])
    econ = Economy(BASE | {"l1": 0.85}, "uncertain")
    hs = np.linspace(1.45, 4.0, 30)
    w = econ.outcome(np.full(30, 0.35), hs)["welfare"]
    assert _increasing(w.tolist())
