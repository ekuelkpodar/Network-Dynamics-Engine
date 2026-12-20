"""Results for random sequential adsorption (PM-375).

J. W. Evans, 'Random and cooperative sequential adsorption', Rev. Mod.
Phys. 65 (1993) 1281.  Time is in units of the attempt rate k = 1.  In
one dimension, M-mers land at rate 1 on every M-tuple of sites; a monomer
that excludes the R sites on either side is an (R + 1)-mer of the dual
lattice (Sec. III.B.3), so its coverage is that of (R + 1)-mers divided
by R + 1.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

__all__ = [
    "flory_dimer_coverage",
    "flory_sticking",
    "kmer_coverage",
    "kmer_jamming_expansion",
    "monomer_exclusion_coverage",
    "renyi_constant",
    "square_dimer_jamming",
    "square_nn_exclusion_jamming",
]


def flory_dimer_coverage(t: float) -> float:
    """Sec. III.A.1: 1D random dimer filling, theta = 1 - exp(2 e^-t - 2); at jamming
    1 - e^-2 = 0.86466472 (Flory 1939)."""
    return 1.0 - math.exp(2.0 * math.exp(-t) - 2.0)


def flory_sticking(theta: float) -> float:
    """The normalised sticking probability of 1D dimer filling,
    S(theta) = (1 - theta) [1 + ln(1 - theta) / 2]."""
    return (1.0 - theta) * (1.0 + math.log1p(-theta) / 2.0)


def kmer_coverage(t: float, m: int) -> float:
    """1D random M-mer filling: theta(t) = M int_0^t exp[-u - 2 sum_{j=1}^{M-1}
    (1 - e^{-j u}) / j] du, which for M = 2 is Flory's result and at t = infinity
    gives 0.82365 for M = 3 (MacKenzie) and Renyi's constant as M grows."""
    if m < 1:
        raise ValueError("an M-mer needs at least one site")
    js = np.arange(1, m)

    def rate(u: float) -> float:
        return float(np.exp(-u - 2.0 * np.sum((1.0 - np.exp(-js * u)) / js)))

    if math.isinf(t):
        return m * quad(rate, 0.0, np.inf, limit=200)[0]
    return m * quad(rate, 0.0, t, limit=200)[0]


def monomer_exclusion_coverage(t: float, exclusion: int) -> float:
    """1D monomers that block the ``exclusion`` sites on each side: the (R + 1)-mer
    coverage over R + 1; (1 - e^-2) / 2 = 0.432332 at jamming for R = 1."""
    return kmer_coverage(t, exclusion + 1) / (exclusion + 1)


def renyi_constant() -> float:
    """Renyi's car-parking jamming coverage, int_0^inf exp[-2 int_0^v (1 - e^-u)/u du]
    dv = 0.74759792."""
    def inner(v: float) -> float:
        return quad(lambda u: -math.expm1(-u) / u if u else 1.0, 0.0, v)[0]

    return quad(lambda v: math.exp(-2.0 * inner(v)), 0.0, np.inf, limit=200)[0]


def kmer_jamming_expansion(m: int) -> float:
    """theta_J(M) = theta_J(inf) + 0.216181 / M + 0.362559 / M^2 + ..., the large-M
    expansion quoted in Sec. V.A.2."""
    return renyi_constant() + 0.216181 / m + 0.362559 / m**2


def square_nn_exclusion_jamming() -> float:
    """Sec. III.B.3: RSA with nearest-neighbour exclusion on the square lattice jams at
    0.36413 (Meakin et al. 1987; series estimates 0.36405-0.364195)."""
    return 0.36413


def square_dimer_jamming() -> float:
    """Sec. III.A.2: random dimer filling of the square lattice jams at 0.9068 (Nord
    1991)."""
    return 0.9068
