"""Results for elementary cellular automata (PM-180).  The functions are
re-exported by :mod:`unde.analytic`.

Source: Wolfram, 'Statistical mechanics of cellular automata', Rev. Mod. Phys.
55, 601 (1983).  Each function says whether its result is a formula of the
source or an exact calculation made here from the definition.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["automaton_density_after_one_step", "automaton_is_additive", "automaton_is_legal",
           "automaton_rule90_density", "automaton_rule90_ones", "automaton_table"]


def _number(rule_number: int) -> int:
    r = int(rule_number)
    if r != rule_number or not 0 <= r <= 255:
        raise ValueError("the rule number is a whole number from 0 to 255")
    return r


def automaton_table(rule_number: int) -> NDArray[np.int8]:
    """The eight new values of a rule, indexed by 4l + 2c + r for the
    neighbourhood (left, centre, right).  Definition of the source (Fig. 1 and
    Sec. II): the rule number written as eight binary digits lists the new
    values for the neighbourhoods 111, 110, ..., 000."""
    r = _number(rule_number)
    return np.array([(r >> k) & 1 for k in range(8)], np.int8)


def automaton_is_legal(rule_number: int) -> bool:
    """Whether the source calls the rule 'legal' (Sec. II): the all-zero
    configuration stays unchanged (000 gives 0) and the rule is the same seen
    from the left and from the right (100 and 001 give the same value, and so
    do 110 and 011).  32 of the 256 rules are legal."""
    t = automaton_table(rule_number)
    return bool(t[0] == 0 and t[4] == t[1] and t[6] == t[3])


def automaton_is_additive(rule_number: int) -> bool:
    """Whether the rule obeys additive superposition, Eq. (2.2) of the source:
    the evolution of the sum modulo two of two configurations is the sum modulo
    two of their evolutions.  Computed here from the table (the new value is a
    sum modulo two of some of the three old values); among the legal rules
    these are 0, 90, 150 and 204, as the source states."""
    t = automaton_table(rule_number)
    if t[0] != 0:
        return False
    return all(t[k] == (t[k & 4] ^ t[k & 2] ^ t[k & 1]) for k in range(8))


def automaton_density_after_one_step(rule_number: int, p: float = 0.5) -> float:
    """Density of sites with value 1 after one time step from a disordered
    configuration in which each site is 1 with independent probability ``p``.
    For p = 1/2 this is Eq. (3.1) of the source: (number of binary digits 1 of
    the rule) / 8.  For other p it is the generalisation the source describes
    below Eq. (3.1): the sum, over the neighbourhoods that give 1, of
    p^(number of ones) (1 - p)^(number of zeros)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p is a probability")
    t = automaton_table(rule_number)
    total = 0.0
    for k in range(8):
        if t[k]:
            ones = (k >> 2) + ((k >> 1) & 1) + (k & 1)
            total += p**ones * (1.0 - p) ** (3 - ones)
    return total


def automaton_rule90_ones(tau: int) -> int:
    """Number of sites with value 1 after ``tau`` steps of rule 90 from a
    single site with value 1 on an unbounded line: 2^(number of binary digits
    1 of tau).  Eq. (3.2) of the source."""
    if tau < 0 or int(tau) != tau:
        raise ValueError("tau is a whole number of steps, not negative")
    return 1 << bin(int(tau)).count("1")


def automaton_rule90_density(tau: int, p0: float) -> float:
    """Density after ``tau`` steps of rule 90 from a disordered configuration
    of density ``p0`` on an unbounded line: (1 - (1 - 2 p0)^N) / 2 with
    N = 2^(number of binary digits 1 of tau).  Eq. (3.3) of the source."""
    if not 0.0 <= p0 <= 1.0:
        raise ValueError("p0 is a probability")
    return float(0.5 * (1.0 - (1.0 - 2.0 * p0) ** automaton_rule90_ones(tau)))
