"""Results for beneficial mutation-selection balance (PM-461; Desai and
Fisher, Genetics 176 (2007) 1759, read from arXiv q-bio/0612016v1)."""

from __future__ import annotations

import math

__all__ = ["successional_speed", "wave_lead", "wave_lead_iterated", "wave_speed"]


def wave_speed(population: float, mutation: float, selection: float) -> float:
    """Eq. 43: v = s^2 (2 ln(N s) - ln(s/U_b)) / ln^2(s/U_b), for large N U_b."""
    big, small = math.log(population * selection), math.log(selection / mutation)
    return selection ** 2 * (2 * big - small) / small ** 2


def wave_lead(population: float, mutation: float, selection: float) -> float:
    """Eq. 42: q = 2 ln(N s) / ln(s/U_b)."""
    return 2 * math.log(population * selection) / math.log(selection / mutation)


def wave_lead_iterated(population: float, mutation: float, selection: float,
                       rounds: int = 30) -> float:
    """Eq. 41 solved by iteration from Eq. 42:
    q = 2 ln(N q s) / ln[s (q - 1) sin(pi/q) / (U_b pi e^(pi/q))]."""
    q = wave_lead(population, mutation, selection)
    for _ in range(rounds):
        inner = selection * (q - 1) * math.sin(math.pi / q) / (
            mutation * math.pi * math.exp(math.pi / q))
        q = 2 * math.log(population * q * selection) / math.log(inner)
    return q


def successional_speed(population: float, mutation: float, selection: float) -> float:
    """Eq. 2: v = N U_b s^2 when mutations arise one at a time (N U_b << 1/ln(N s))."""
    return population * mutation * selection ** 2
