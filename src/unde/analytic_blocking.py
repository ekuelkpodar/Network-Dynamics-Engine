"""Steady-state analysis of N. Koizumi, E. Kuno and T. E. Smith, 'Modeling
patient flows using a queuing network with blocking', Health Care Manag. Sci.
8 (2005) 49-60, Section 4, for PM-441.

Each station is an M/M/c queue with unlimited waiting room (equations (2)
and (3)); blocking enters through the effective service time of an upstream
station, the treatment time plus the downstream wait for the share routed
downstream (equations (4) and (5)), and the network is solved from the last
station backwards (the single-node decomposition, Fig. 3).  The queue of
each flow is the station's queue split by arrival shares (equation (6)).
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["blocking_network_steady_state", "mmc_queue"]


def mmc_queue(lam: float, mu: float, c: int) -> dict[str, float]:
    """M/M/c with arrival rate ``lam``, service rate per server ``mu`` and ``c`` servers:
    mean queue L (2), mean wait W = L / lam (3), traffic intensity rho and the probability
    that all servers are busy (Erlang C).  L and W are infinite when rho >= 1."""
    w = lam / mu
    rho = w / c
    if rho >= 1:
        return {"L": math.inf, "W": math.inf, "rho": rho, "full": 1.0}
    # sum_{n<c} w^n/n! and w^c/c! in log space (c can be in the thousands)
    logs = [n * math.log(w) - math.lgamma(n + 1) for n in range(c)] if w > 0 else [0.0]
    top = max(logs) if logs else 0.0
    log_tail = c * math.log(w) - math.lgamma(c + 1) - math.log(1 - rho) if w > 0 else -math.inf
    top = max(top, log_tail)
    s = sum(math.exp(x - top) for x in logs) + math.exp(log_tail - top)
    p_full = math.exp(log_tail - top) / s
    L = p_full * rho / (1 - rho)
    return {"L": L, "W": L / lam if lam else 0.0, "rho": rho, "full": p_full}


def blocking_network_steady_state(lam_ae: float, lam_ar: float, lam_xr: float,
                                  lam_xs: float, r_er: float, r_rs: float, beds_e: int,
                                  beds_r: int, beds_s: int, stay_e: float, stay_r: float,
                                  stay_s: float, blocking: bool = True) -> dict[str, Any]:
    """Section 4 for the E -> R -> S network: total arrival rates from the traffic equations
    (1), then S, R (effective stay (5)) and E (effective stay (4)) in turn.  Returns per
    station L, W, rho, the probability of being full and the effective stay, and the queue
    of each flow (6).  Without blocking the stays are the treatment times."""
    lam_e = lam_ae
    lam_er = r_er * lam_e
    lam_r = lam_ar + lam_xr + lam_er
    lam_rs = r_rs * lam_r
    lam_s = lam_xs + lam_rs
    s = mmc_queue(lam_s, 1 / stay_s, int(beds_s))
    eff_r = stay_r + (r_rs * s["W"] if blocking else 0.0)
    r = mmc_queue(lam_r, 1 / eff_r, int(beds_r))
    eff_e = stay_e + (r_er * r["W"] if blocking else 0.0)
    e = mmc_queue(lam_e, 1 / eff_e, int(beds_e))
    s["stay"], r["stay"], e["stay"] = stay_s, eff_r, eff_e
    flows = {
        "A->E": e["L"],
        "A->R": r["L"] * lam_ar / lam_r, "X->R": r["L"] * lam_xr / lam_r,
        "E->R": r["L"] * lam_er / lam_r,
        "X->S": s["L"] * lam_xs / lam_s, "R->S": s["L"] * lam_rs / lam_s,
    }
    return {"E": e, "R": r, "S": s, "flows": flows,
            "arrivals": {"E": lam_e, "R": lam_r, "S": lam_s, "E->R": lam_er, "R->S": lam_rs}}
