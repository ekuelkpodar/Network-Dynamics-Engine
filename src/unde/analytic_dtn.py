"""Bounds of A. Agarwal, D. Starobinski and T. D. C. Little, 'Phase
transition of message propagation speed in delay-tolerant vehicular
networks', IEEE Trans. Intell. Transp. Syst. 13 (2012) 249-263 (read from
the authors' technical report of 14 August 2011, which carries the same
numbering), for PM-482.

Densities are per metre, distances in metres, speeds in m/s; the bounds take
v_radio = infinity (Eq. 5).  The series of Lemmas 4.1-4.2 and A.1-A.2 are
summed term by term from their definitions (Eqs. 10-13, 16-17, 19-24 and
26-27, 30-32, 35-41) rather than from the printed closed forms, which carry
sign typos (Eq. 8 prints R(1 - e^{lambda_e R}) for R(1 - e^{-lambda_e R}); Eq. 38
prints 1 - e^{-lambda_w (n+1) R/2} where Eqs. 29 and 31 use
(1 - e^{-lambda_w R/2})^n).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "dtn_disconnect_probability",
    "dtn_phase_distances",
    "dtn_regime",
    "dtn_speed_bound",
]

_TERMS = 200_000


def dtn_regime(lam_e: float, lam_w: float, radio_range: float) -> int:
    """Section 4.7: regime I when e^{-lambda_e R} + e^{-lambda_w R} >= 1 (no gain, v_avg = v),
    III when e^{-lambda_e R/2} + e^{-lambda_w R/2} < 1 (v_avg > v), otherwise II."""
    if math.exp(-lam_e * radio_range) + math.exp(-lam_w * radio_range) >= 1.0:
        return 1
    if math.exp(-lam_e * radio_range / 2) + math.exp(-lam_w * radio_range / 2) < 1.0:
        return 3
    return 2


def dtn_disconnect_probability(lam_e: float, lam_w: float, radio_range: float,
                               kind: str = "upper") -> float:
    """Eq. 18 (upper bound system, cells R) or Eq. 33 (lower bound system, cells R/2):
    the probability that two consecutive eastbound vehicles are disconnected."""
    cell = radio_range if kind == "upper" else radio_range / 2
    qe, pw = math.exp(-lam_e * cell), 1.0 - math.exp(-lam_w * cell)
    lead = (1.0 - qe) if kind == "upper" else qe * (1.0 - qe)
    return lead * (qe / (1.0 - qe) - qe * pw / (1.0 - qe * pw))


def dtn_phase_distances(lam_e: float, lam_w: float, radio_range: float,
                        kind: str = "upper") -> tuple[float, float]:
    """(E[D_1], E[D_2]) of Lemma 4.1-4.2 (``kind`` "upper") or A.1-A.2 ("lower"): the
    expected distances a message covers per cycle while carried and while hopping.  E[D_1]
    is infinite outside the convergence region."""
    R = radio_range
    cell = R if kind == "upper" else R / 2
    qe, qw = math.exp(-lam_e * cell), math.exp(-lam_w * cell)
    pw = 1.0 - qw
    if qe + qw >= 1.0:
        return math.inf, math.nan
    n = np.arange(1, _TERMS + 1, dtype=float)
    shift = 0 if kind == "upper" else 1
    pn = (1.0 - qe) * qe ** (n + shift)                   # Eq. 17 / Eq. 32
    dis_n = 1.0 - pw ** n                                 # Eq. 13 / Eq. 31
    p_dis = float(np.sum(dis_n * pn))                     # Eq. 18 / Eq. 33
    pn_over_pw = (1.0 - qe) * qe ** shift * (qe / pw) ** n   # Pr(N=n)/pw^n, kept finite
    if kind == "upper":                                   # Eq. 10 times Pr(N=n)
        d1n_pn = (R / 2) * (dis_n / qw * pn_over_pw - n * pn)
        place = (n + 1) * R
    else:                                                 # Eq. 26 times Pr(N=n)
        d1n_pn = (R / 4) * dis_n / qw * pn_over_pw
        place = (n + 1) * R / 2
    d1 = float(np.sum(d1n_pn * dis_n)) / p_dis           # Eq. 11 / Eq. 27 with Eq. 12 / 30
    d21 = float(np.sum(place * dis_n * pn)) / p_dis      # Eq. 16 / Eq. 35
    near = (1.0 - math.exp(-lam_e * R) * (1.0 + lam_e * R)) / lam_e
    p_con = 1.0 - p_dis
    d22_one = (near + float(np.sum(place * pw ** n * pn))) / p_con   # Eq. 20 / Eq. 29
    d22 = d22_one * p_con / (1.0 - p_con)                 # Eq. 24 / Eq. 41
    return d1, d21 + d22


def dtn_speed_bound(lam_e: float, lam_w: float, radio_range: float, speed: float,
                    kind: str = "upper") -> float:
    """Theorem 4.3 (``kind`` "upper") and Theorem 4.4 ("lower"): bounds on the average
    eastbound message speed with v_radio = infinity, v (1 + E[D_2]/E[D_1]) inside the
    convergence region and v outside it."""
    d1, d2 = dtn_phase_distances(lam_e, lam_w, radio_range, kind)
    if not math.isfinite(d1):
        return speed
    return speed * (1.0 + d2 / d1)
