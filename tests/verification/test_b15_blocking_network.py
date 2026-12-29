"""PM-441, queueing network with blocking (patient flows E -> R -> S).

Checked against N. Koizumi, E. Kuno and T. E. Smith, Health Care Manag.
Sci. 8 (2005) 49-60: the M/M/c formulas (2)-(3) against Table 6, the
effective stays of equations (4)-(5) (914 and 94 days), the instability of
the referral rates (Section 6), the simulation of Section 8 (Table 8: FCFS
splits the queue at R by arrival shares with one common wait; station E is
the most congested and most autocorrelated), the no-blocking comparison of
Table 6 and the effect of more supported-housing beds (Figs. 4-6).  At
moderate load the exact simulation agrees with the single-node
decomposition, as Section 8 reports.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_blocking import blocking_network_steady_state, mmc_queue
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-441")
BASE = {"lam_ae": 0.674, "lam_ar": 0.337, "lam_xr": 0.806, "lam_xs": 0.0896, "r_er": 0.252,
        "r_rs": 0.057, "beds_e": 64, "beds_r": 1206, "beds_s": 416, "stay_e": 60.0,
        "stay_r": 893.0, "stay_s": 2500.0}


def _sims(seeds: range, variant: str | None = None, **params: float) -> list[dict]:
    out = []
    for seed in seeds:
        r = simulate(MODEL, None, {"report": 10_000.0, **params}, seed=seed, variant=variant)
        assert r.stop_reason == "absorbed"
        out.append(r.scalars)
    return out


def test_mmc_formula_reproduces_table_6_station_s() -> None:
    """Station S at the traffic intensity 0.988 of Table 6: queue 60, wait 366 days, full 72%
    of the time.  (The rounded rates of Table 5 give 0.992, where the queue is half again as
    long: the reported numbers rest on unrounded rates.)"""
    lam = 0.988 * 416 / 2500
    s = mmc_queue(lam, 1 / 2500, 416)
    assert abs(s["L"] - 60) < 1.5 and abs(s["W"] - 366) < 6 and abs(s["full"] - 0.722) < 0.01
    st = blocking_network_steady_state(**BASE)
    assert abs(st["S"]["rho"] - 0.988) < 5e-4 and abs(st["S"]["L"] - 60) < 2
    assert mmc_queue(0.165, 1 / 2500, 416)["L"] > 90


def test_decomposition_table_6_effective_stays() -> None:
    """Equations (4)-(5) with the waits of Table 6 give the effective stays of Section 6,
    0.943 * 893 + 0.057 * (893 + 366) = 914 and 0.748 * 60 + 0.252 * (60 + 136) = 94; the
    backward pass gives a queue at R of 179 order and one at E far above the < 1 of the
    no-blocking case, both at traffic intensities above 0.99."""
    assert round(0.943 * 893 + 0.057 * (893 + 366)) == 914
    assert round(0.748 * 60 + 0.252 * (60 + 136)) == 94
    st = blocking_network_steady_state(**BASE)
    assert abs(st["R"]["stay"] - 914) < 1.5 and st["R"]["rho"] > 0.99
    assert 140 < st["R"]["L"] < 200 and 0.78 < st["R"]["full"] < 0.83
    assert abs(st["E"]["stay"] - (60 + 0.252 * st["R"]["W"])) < 1e-9
    free = blocking_network_steady_state(**BASE, blocking=False)
    assert free["E"]["L"] < 1 and abs(free["E"]["rho"] - 0.630) < 0.003
    assert free["R"]["L"] < 15 and abs(free["R"]["rho"] - 0.972) < 0.001
    assert st["E"]["L"] > 10 and st["E"]["rho"] > 0.95
    # station E fed the paper's wait at R (136 days): Table 6's 137, 203 days, 0.993, 0.936
    e = mmc_queue(0.674, 1 / (60 + 0.252 * 136), 64)
    assert abs(e["L"] - 137) < 0.1 * 137 and abs(e["W"] - 203) < 0.1 * 203
    assert abs(e["rho"] - 0.993) < 1e-3 and abs(e["full"] - 0.936) < 0.01
    # equation (6): the queue at R splits by arrival shares (Table 6: 46, 110, 23 of 179)
    f = st["flows"]
    shares = np.array([f["A->R"], f["X->R"], f["E->R"]]) / st["R"]["L"]
    assert np.allclose(shares, np.array([46, 110, 23]) / 179, atol=0.01)


def test_referral_rates_are_unstable_section_6() -> None:
    """With referral rates (no reneging: 1.668 to R and 0.342 to S from the community) the
    traffic intensities exceed one (Section 6: 1.611 at R and 2.800 at S), so the queues
    grow without bound; the simulation's queue at S runs away.  (The total referral rate to
    S is 0.342 + 0.057 * 2.175 = 0.466, which gives 2.800; Section 5 prints 0.446.)"""
    st = blocking_network_steady_state(**{**BASE, "lam_xr": 1.668, "lam_xs": 0.342},
                                       blocking=False)
    assert abs(st["arrivals"]["R"] - 2.175) < 1e-3 and abs(st["arrivals"]["S"] - 0.466) < 1e-3
    assert abs(st["R"]["rho"] - 1.611) < 1e-3 and abs(st["S"]["rho"] - 2.800) < 2e-3
    assert math.isinf(st["S"]["L"])
    r = simulate(MODEL, None, {"lam_xr": 1.668, "lam_xs": 0.342, "horizon": 20_000.0,
                               "report": 1000.0, "warmup": 0.0}, seed=1)
    q = r.series["queue to enter S"]
    assert q[-1] > 1000 and q[-1] > q[len(q) // 2] > q[len(q) // 4]


def test_simulation_matches_table_8() -> None:
    """Table 8 at the paper's rates: FCFS gives the flows into R about the same wait and splits
    the queue by arrival share (46 : 110 : 23); S is full about 72% of the time (Table 6:
    0.722); E is the most congested station and its queue swings widely between runs.
    (Patients from E wait a few per cent less than the others: E stops sending patients
    while its beds are blocked, that is when R is most congested.)"""
    runs = _sims(range(4), horizon=2_000_000.0)
    for s in runs:
        w = s["wait_by_flow"]
        assert abs(w[1] - w[2]) < 0.03 * s["wait_R"] and w[3] < w[2]
        assert max(w[1:4]) - min(w[1:4]) < 0.12 * s["wait_R"]
        q = np.array(s["queue_by_flow"][1:4])
        assert np.allclose(q / q.sum(), np.array([46, 110, 23]) / 179, atol=0.02)
        assert abs(s["full_share"][2] - 0.722) < 0.04
    e = np.array([s["queue_E"] for s in runs])
    assert e.mean() > 50 and e.std() > 0.3 * e.mean()
    assert all(s["queue_E"] > s["queue_R"] / 10 for s in runs)


def test_blocking_versus_no_blocking() -> None:
    """Table 6's comparison: without blocking almost nobody waits for E and the queue at R is
    small; with blocking the shortage at S backs up into R and E."""
    free = _sims(range(3), variant="no_blocking", horizon=1_000_000.0)
    held = _sims(range(3), horizon=1_000_000.0)
    assert all(s["queue_E"] < 1 for s in free)
    assert np.mean([s["queue_R"] for s in free]) < 15
    assert np.mean([s["queue_E"] for s in held]) > 50
    assert np.mean([s["queue_R"] for s in held]) > 2 * np.mean([s["queue_R"] for s in free])


def test_more_supported_housing_clears_the_line_figures_4_to_6() -> None:
    """Figs. 4-6: a few dozen more supported-housing beds make the queues at all three
    stations collapse; at such moderate loads the simulation agrees with the single-node
    decomposition (Section 8)."""
    for beds_s in (440, 460):
        runs = _sims(range(3), horizon=1_000_000.0, beds_s=float(beds_s))
        st = blocking_network_steady_state(**{**BASE, "beds_s": beds_s})
        q_s = np.mean([s["queue_S"] for s in runs])
        w_r = np.mean([s["wait_R"] for s in runs])
        assert abs(q_s - st["S"]["L"]) < 0.25 * st["S"]["L"] + 0.2
        assert abs(w_r - st["R"]["W"]) < 0.2 * st["R"]["W"]
        assert np.mean([s["queue_E"] for s in runs]) < 1
    st416 = blocking_network_steady_state(**BASE)
    st460 = blocking_network_steady_state(**{**BASE, "beds_s": 460})
    for k in "ERS":
        assert st460[k]["L"] < 0.2 * st416[k]["L"]
