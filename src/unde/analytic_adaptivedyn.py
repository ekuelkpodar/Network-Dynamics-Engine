"""Closed-form and numerical results for the adaptive dynamics of PM-332
(S. A. H. Geritz, E. Kisdi, G. Meszena and J. A. J. Metz, "Evolutionarily
singular strategies and the adaptive growth and branching of the
evolutionary tree", IIASA Working Paper WP-96-114 / Evolutionary Ecology
12 (1998) 35-57).

The classification of a singular strategy by the second derivatives of the
invasion fitness (Eqs. 5, 8, 9 and 11), and the haploid Levene soft
selection example of Appendix B: the equilibrium of Eq. 19, the invasion
fitness of Eqs. 21 and B1, the singular strategy of Eq. B3, its second
derivatives (Eqs. B4-B5) and the condition of Eq. B7 for it to be an ESS.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

#: a list of numbers, or the array of them
Floats = Sequence[float] | NDArray[np.float64]

__all__ = [
    "levene_equilibrium",
    "levene_ess_condition",
    "levene_fitness",
    "levene_gradient",
    "levene_patches",
    "levene_second_derivatives",
    "levene_singular_strategy",
    "singular_classification",
]


def singular_classification(across: float, along: float) -> dict[str, bool]:
    """Classify a singular strategy from the two second derivatives of the
    invasion fitness at it: ``across`` is d2 s_x(y) / dx2 and ``along`` is
    d2 s_x(y) / dy2.

    The four properties are ESS-stability (Eq. 5), convergence stability
    (Eq. 8), the ability of the singular strategy to invade other
    populations when rare itself (Eq. 9), and the possibility of protected
    dimorphisms nearby (Eq. 11).  A strategy that is convergence stable but
    not ESS-stable is an evolutionary branching point.
    """
    ess = along < 0
    convergence = across > along
    return {"ess": ess, "convergence_stable": convergence, "can_invade": across > 0,
            "mutual_invasibility": across > -along, "branching_point": convergence and not ess}


def levene_patches(count: int, difference: float) -> NDArray[np.float64]:
    """The evenly spaced within-patch optima of the example: for three
    patches and difference d they are -d, 0 and +d."""
    if count < 1:
        raise ValueError("there must be at least one patch")
    if count == 1:
        return np.zeros(1)
    return np.linspace(-difference, difference, count)


def _survival(strategies: NDArray[np.float64], optima: NDArray[np.float64],
              width: float) -> NDArray[np.float64]:
    """Eq. 22 without the height alpha, which cancels out of Eqs. 19 and 21."""
    if width <= 0:
        raise ValueError("the width of the survival functions must be positive")
    gap = strategies[:, None] - optima[None, :]
    return np.exp(-(gap**2) / (2 * width**2))


def levene_equilibrium(strategies: Floats, optima: Floats, width: float,
                       sizes: Floats | None = None, rounds: int = 20000,
                       tol: float = 1e-14) -> NDArray[np.float64]:
    """Equilibrium numbers of Eq. 19, as shares of the whole population.

    Iterates Eq. 19 to its fixed point, which Appendix B's references say
    is unique and stable whenever it exists; a strategy that cannot persist
    beside the others goes to zero.
    """
    strat = np.asarray(strategies, dtype=np.float64)
    opt = np.asarray(optima, dtype=np.float64)
    share = np.ones(len(opt)) / len(opt) if sizes is None else np.asarray(sizes, dtype=np.float64)
    share = share / share.sum()
    surv = _survival(strat, opt, width)
    dens = np.full(len(strat), 1.0 / len(strat))
    for _ in range(rounds):
        taken = surv * dens[:, None]
        total = taken.sum(0)
        nxt = (share[None, :] * taken / np.where(total > 0, total, 1.0)).sum(1)
        if np.abs(nxt - dens).max() < tol:
            return np.asarray(nxt, dtype=np.float64)
        dens = nxt
    return np.asarray(dens, dtype=np.float64)


def levene_fitness(mutant: float, strategies: Floats, optima: Floats, width: float,
                   sizes: Floats | None = None,
                   densities: Floats | None = None) -> float:
    """Invasion fitness of Eq. 21: the log growth rate of a rare mutant in
    the resident population at its equilibrium.  For a single resident this
    is Eq. B1."""
    strat = np.asarray(strategies, dtype=np.float64)
    opt = np.asarray(optima, dtype=np.float64)
    share = np.ones(len(opt)) / len(opt) if sizes is None else np.asarray(sizes, dtype=np.float64)
    share = share / share.sum()
    dens = (levene_equilibrium(strategies, optima, width, sizes) if densities is None
            else np.asarray(densities, dtype=np.float64))
    taken = (_survival(strat, opt, width) * dens[:, None]).sum(0)
    if np.any(taken <= 0):
        raise ValueError("every patch must hold some residents for the mutant's fitness to be defined")
    mine = _survival(np.asarray([mutant], dtype=np.float64), opt, width)[0]
    return float(np.log((share * mine / taken).sum()))


def levene_gradient(strategies: Floats, index: int, optima: Floats, width: float,
                    sizes: Floats | None = None, step: float = 1e-5) -> float:
    """Local fitness gradient of Eq. 14 (Eq. 4 for one resident), taken as a
    central difference of Eq. 21 at the resident's own strategy."""
    strat = list(strategies)
    here = strat[index]
    dens = levene_equilibrium(strategies, optima, width, sizes)
    rest = list(dens)
    up = levene_fitness(here + step, strat, optima, width, sizes, rest)
    down = levene_fitness(here - step, strat, optima, width, sizes, rest)
    return (up - down) / (2 * step)


def levene_singular_strategy(optima: Floats, sizes: Floats | None = None) -> float:
    """The singular strategy of Eq. B3: the patch-size weighted average of
    the within-patch optima."""
    opt = np.asarray(optima, dtype=np.float64)
    share = np.ones(len(opt)) / len(opt) if sizes is None else np.asarray(sizes, dtype=np.float64)
    share = share / share.sum()
    return float((share * opt).sum())


def levene_second_derivatives(optima: Floats, width: float,
                             sizes: Floats | None = None) -> tuple[float, float]:
    """The second derivatives of Eqs. B4 and B5 at the singular strategy,
    across (d2/dx2) and along (d2/dy2) the resident's own strategy."""
    opt = np.asarray(optima, dtype=np.float64)
    share = np.ones(len(opt)) / len(opt) if sizes is None else np.asarray(sizes, dtype=np.float64)
    share = share / share.sum()
    if width <= 0:
        raise ValueError("the width of the survival functions must be positive")
    star = levene_singular_strategy(optima, sizes)
    spread = float((share * ((star - opt) / width**2) ** 2).sum())
    return spread + 1 / width**2, spread - 1 / width**2


def levene_ess_condition(optima: Floats, width: float,
                         sizes: Floats | None = None) -> float:
    """Left-hand side of Eq. B7: the singular strategy is an ESS while this
    is below 1, and a branching point above it.  With three equal, evenly
    spaced patches it is 2 (d / sigma) ** 2 / 3, so the boundary sits at
    d / sigma = sqrt(1.5)."""
    opt = np.asarray(optima, dtype=np.float64)
    share = np.ones(len(opt)) / len(opt) if sizes is None else np.asarray(sizes, dtype=np.float64)
    share = share / share.sum()
    if width <= 0:
        raise ValueError("the width of the survival functions must be positive")
    star = levene_singular_strategy(optima, sizes)
    return float((share * (star - opt) ** 2).sum()) / width**2


def levene_three_patch_ess_bound() -> float:
    """The bound sqrt(1.5) ~ 1.22 that Appendix B gives for d / sigma with
    three patches of equal size."""
    return math.sqrt(1.5)


__all__.append("levene_three_patch_ess_bound")
