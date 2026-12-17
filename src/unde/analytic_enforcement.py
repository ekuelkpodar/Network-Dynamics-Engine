"""Results for the Emperor's Dilemma (PM-417, Centola, Willer, Macy, 'The
Emperor's Dilemma: A Computational Model of Self-Enforcing Norms', American
Journal of Sociology 110, 1009-1040 (2005)).

* :func:`enforcement_decision`: one agent's (C_i, E_i) from Eq. 1 to 3,
  written out plainly;
* :func:`enforcement_threshold_share`: the share of disbelievers (convictions
  uniform on (0, S_max]) who comply, or also falsely enforce, when the net
  share of neighbours enforcing the norm is x (the cumulative uniform
  thresholds of the model section).
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["enforcement_decision", "enforcement_threshold_share"]


def enforcement_decision(belief: int, conviction: float, k: float, neighbour_comply: Sequence[int],
                         neighbour_enforce: Sequence[int]) -> tuple[int, int]:
    """(C_i, E_i) of an agent with belief B_i = ``belief`` (+1 or -1) and
    conviction S_i, from its neighbours' choices C_j and enforcements E_j."""
    n = len(neighbour_comply)
    if n == 0:
        return belief, 0
    pressure = -belief * sum(neighbour_enforce) / n
    comply = -belief if pressure > conviction else belief  # Eq. 1
    if comply != belief:
        enforce = -belief if pressure > conviction + k else 0  # Eq. 2, first line
    else:
        need = (1 - belief * sum(neighbour_comply) / n) / 2  # Eq. 3
        enforce = belief if conviction * need > k else 0  # Eq. 2, second line
    return comply, enforce


def enforcement_threshold_share(x: float, s_max: float = 0.38, k: float = 0.0) -> float:
    """Share of disbelievers with S uniform on (0, s_max] for which x > S + k:
    with k = 0 those who comply, with k = K those who also falsely enforce."""
    return min(1.0, max(0.0, (x - k) / s_max))
