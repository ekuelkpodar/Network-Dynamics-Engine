"""Closed-form results for collective-attention competition (PM-316), the
metabolic flux cascade (PM-278) and self-organized bistability (PM-291).  The functions are re-exported by
:mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "attention_equal_state", "attention_peak_height", "attention_single_topic",
    "flux_metabolite_classes", "flux_rigid_cluster_parameter", "linear_noise_moments",
    "sob_mean_field_bistable_range", "sob_mean_field_density",
]


# ------------------------------------------------- collective attention
def attention_single_topic(t: Any, production_rate: float, consumption_rate: float,
                           capacity: float = 1.0, t_peak: float = 0.0) -> tuple[Floats, Floats]:
    """Volume L(t) and memory Y(t) of a single topic whose audience never
    forgets (one topic, memory decay 0), on the solution that starts from
    nothing in the distant past:

        Y(t) = (2K / r_c) / (1 + exp(-r_p (t - t_peak))),
        L(t) = (2K r_p / r_c) exp(-r_p (t - t_peak)) / (1 + exp(-r_p (t - t_peak)))^2

    (Lorenz-Spreen et al. 2019, Methods, Eqs. 11 and 12).  L is largest at
    ``t_peak``.
    """
    x = np.exp(-production_rate * (np.asarray(t, np.float64) - t_peak))
    memory = 2.0 * capacity / consumption_rate / (1.0 + x)
    volume = 2.0 * capacity * production_rate / consumption_rate * x / (1.0 + x) ** 2
    return np.asarray(volume), np.asarray(memory)


def attention_peak_height(production_rate: float, consumption_rate: float, capacity: float = 1.0) -> float:
    """Largest volume of a single topic whose audience never forgets:
    K r_p / (2 r_c), the value of Eq. 12 of Lorenz-Spreen et al. (2019) at
    t = t_peak.  It depends on the two rates only through their ratio.

    The source's Eq. 13 prints 2 K r_p / r_c for this maximum, four times the
    value its own Eq. 12 gives; Eq. 12 satisfies the differential equation and
    is what is used here.
    """
    return capacity * production_rate / (2.0 * consumption_rate)


def attention_equal_state(topics: int, consumption_rate: float, memory_decay: float,
                          competition: float, capacity: float = 1.0) -> float:
    """Volume L* at which N identical topics would stay unchanged: with every
    L_i = L* and Y_i = L* / alpha, the growth factor of Eq. 1 of Lorenz-Spreen
    et al. (2019) vanishes when

        L* = 1 / (r_c / (alpha K) + c (N - 1)).

    Derived here from the equations; the source does not state it, and it says
    nothing about whether that state is stable.  Needs a memory decay above 0.
    """
    if memory_decay <= 0:
        raise ValueError("the equal state needs a memory decay above 0")
    return 1.0 / (consumption_rate / (memory_decay * capacity) + competition * (topics - 1))


# ----------------------------------------------------- flux cascade
def flux_metabolite_classes(graph: Any, metabolites: int) -> dict[str, int]:
    """Metabolites of a two-sided reaction network by their number of producing
    (k_in) and consuming (k_out) reaction nodes (Smart, Amaral, Ottino 2008,
    'Rigid clusters in metabolic networks'): ``UU`` k_in = k_out = 1; ``BN``
    both above 1; ``BS`` exactly one of them equal to 1 and the other above 1;
    ``reservoir`` k_in = 0 or k_out = 0 (the source's external and dead-end
    metabolites).  Nodes 0..metabolites-1 are the metabolites; each half of a
    reversible reaction counts as a reaction node.
    """
    k_in = np.diff(graph.in_indptr)[:metabolites]
    k_out = np.diff(graph.indptr)[:metabolites]
    reservoir = (k_in == 0) | (k_out == 0)
    uu = (k_in == 1) & (k_out == 1)
    bn = (k_in > 1) & (k_out > 1)
    return {"UU": int(uu.sum()), "BS": int((~reservoir & ~uu & ~bn).sum()), "BN": int(bn.sum()),
            "reservoir": int(reservoir.sum())}


def flux_rigid_cluster_parameter(uu_edge_share: float, kappa: float) -> float:
    """Critical parameter of rigid-cluster formation, gamma_c = omega_c (kappa_r - 1),
    where omega_c = L_UU / L is the share of the network's edges that end on
    uniquely produced, uniquely consumed metabolites and kappa_r = <k^2> / <k>
    for the reaction nodes (Smart, Amaral, Ottino 2008, Eqs. 1, 2, 5, 7 and 10).
    Below 1 the clusters of reactions joined by such metabolites stay small.
    Assumes a random, tree-like network with no repeated links.
    """
    return uu_edge_share * (kappa - 1.0)


# ------------------------------------------- self-organized bistability
def sob_mean_field_density(energy: float, a: float = -1.3, b: float = -2.0, c: float = 1.0,
                           omega: float = 1.0) -> float:
    """Activity of the active state without space and noise: the larger root of
    (a + omega E) - b rho - c rho^2 = 0, i.e. the stable non-zero steady state of
    d rho/dt = (a + omega E) rho - b rho^2 - c rho^3 (di Santo et al. 2016,
    'SOC vs SOB: mean-field picture').  0 where no active state exists.
    """
    if c <= 0:
        raise ValueError("c must be positive")
    disc = b * b + 4.0 * c * (a + omega * energy)
    if disc < 0:
        return 0.0
    return max((-b + float(np.sqrt(disc))) / (2.0 * c), 0.0)


def sob_mean_field_bistable_range(a: float = -1.3, b: float = -2.0, c: float = 1.0,
                                  omega: float = 1.0) -> tuple[float, float]:
    """Energies between which, without space and noise, both the quiet and the
    active state are stable: from (-a - b^2 / (4c)) / omega, where the active
    state disappears, to -a / omega, where the quiet state becomes unstable
    (the ends of the loop of Fig. 2B of di Santo et al. 2016).  For b >= 0 the
    two coincide: the transition is continuous.  With noise the range is
    narrower and lies elsewhere (their Fig. 3).
    """
    upper = -a / omega
    lower = upper - b * b / (4.0 * c * omega) if b < 0 else upper
    return lower, upper


def linear_noise_moments(r0: float, alpha: float, beta: float, sigma: float, t: float) -> tuple[float, float]:
    """Mean and variance at time t of d rho = (alpha + beta rho) dt + sigma sqrt(rho) dW
    started at r0 (from the equations for the first two moments; beta must not be 0):

        mean = r0 e^(beta t) + alpha (e^(beta t) - 1) / beta,
        variance = r0 sigma^2 (e^(2 beta t) - e^(beta t)) / beta
                   + alpha sigma^2 (e^(beta t) - 1)^2 / (2 beta^2).

    This is the process each site follows during one step of the integration
    scheme of Dornic, Chaté and Muñoz (2005).
    """
    g = float(np.exp(beta * t))
    mean = r0 * g + alpha * (g - 1.0) / beta
    variance = r0 * sigma ** 2 * (g * g - g) / beta + alpha * sigma ** 2 * (g - 1.0) ** 2 / (2.0 * beta ** 2)
    return mean, variance
