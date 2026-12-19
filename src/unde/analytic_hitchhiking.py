"""The hitch-hiking effect of a favourable gene (J. Maynard Smith and
J. Haigh, Genet. Res. Camb. 23 (1974); results for PM-542).

A favourable allele B replaces b at one locus while a pair of neutral
alleles A, a segregate at a locus a recombination fraction c away.  With
p the frequency of B and Q, R the proportions of A among the chromosomes
carrying B and b, the haploid generation map is Eqs. 1-4,

    p'   = p (1 + s) / (1 + p s),
    Q'   = Q + c (1 - p) (R - Q) / (1 + p s),
    R'   = R + c (1 + s) p (Q - R) / (1 + p s),

whose closed forms are Eqs. 5, 6 and 8 below.  The diploid map with
fitnesses 1 + s, 1 + h s, 1 for BB, Bb, bb is Eqs. 15-17.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "hitchhiking_equivalent_length",
    "hitchhiking_p",
    "hitchhiking_q_approx",
    "hitchhiking_q_infinity",
    "hitchhiking_q_minus_r",
]


def hitchhiking_p(n: int, s: float, p0: float) -> float:
    """Eq. 6: p_n = p0 (1+s)^n / (1 - p0 + p0 (1+s)^n)."""
    w = p0 * math.exp(n * math.log1p(s))
    return w / (1.0 - p0 + w)


def hitchhiking_q_minus_r(n: int, c: float, r0: float) -> float:
    """Eq. 5: Q_n - R_n = -R0 (1 - c)^n (with Q0 = 0)."""
    return -r0 * (1.0 - c) ** n


def hitchhiking_q_infinity(c: float, s: float, p0: float, r0: float = 1.0, terms: int = 2_000_000) -> float:
    """Eq. 8: Q_inf = c R0 (1 - p0) sum_(n>=0) (1-c)^n / (1 - p0 + p0 (1+s)^(n+1)), the proportion of
    A among the chromosomes once B has replaced b."""
    n = np.arange(terms, dtype=np.float64)
    w = np.exp(np.minimum((n + 1) * math.log1p(s) + math.log(p0), 700.0))
    return float(c * r0 * (1.0 - p0) * np.sum((1.0 - c) ** n / (1.0 - p0 + w)))


def hitchhiking_q_approx(c: float, s: float, p0: float, r0: float = 1.0) -> float:
    """Eq. 14: Q_inf / R0 ~ (c / s) log(1 / p0), good while the ratio is below about 0.1."""
    return r0 * c / s * math.log(1.0 / p0)


def hitchhiking_equivalent_length(s: float, p0: float) -> float:
    """Eq. 29: E(L) = 200 s / (3 log(1/p0)), the expected length of chromosome in map units made
    homozygous by one substitution, for neutral frequencies spread evenly over [0, 1]."""
    return 200.0 * s / (3.0 * math.log(1.0 / p0))
