"""Results for the Yule process of meme variants (PM-348; Adamic, Lento,
Adar and Ng, WSDM 2016, read from arXiv 1402.6792v1)."""

from __future__ import annotations

import math

__all__ = ["nonviable_gini", "yule_gini", "yule_size_pmf", "yule_tail_exponent"]


def yule_tail_exponent(mutation: float) -> float:
    """Eq. 2: P(Y >= y) ~ y^-(1 + r) with r = mu/(1 - mu), so the exponent is 1/(1 - mu)."""
    return 1.0 / (1.0 - mutation)


def yule_size_pmf(y: int, mutation: float) -> float:
    """Share of variants with exactly y copies, for long times:
    rho Gamma(1 + rho) Gamma(y) / Gamma(y + 1 + rho), rho = 1 + r = 1/(1 - mu).  The source's
    Eq. 1 prints r for rho and P(Y >= y) for P(Y = y); this reading gives its own limit
    1/(y(y + 1)) as mu -> 0 and its Eq. 2."""
    rho = yule_tail_exponent(mutation)
    return math.exp(math.log(rho) + math.lgamma(1 + rho) + math.lgamma(y) - math.lgamma(y + 1 + rho))


def yule_gini(mutation: float) -> float:
    """G = 1/(2 alpha - 1) with alpha = 1/(1 - mu): G = (1 - mu)/(1 + mu), for small mu."""
    return (1.0 - mutation) / (1.0 + mutation)


def nonviable_gini(mutation: float) -> float:
    """G = 1 - mu when no mutated variant is ever copied again."""
    return 1.0 - mutation
