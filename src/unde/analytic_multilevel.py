"""Results for multilevel selection (PM-516, Traulsen, Nowak, 'Evolution of
cooperation by multilevel selection', PNAS 103, 10952-10955 (2006)).

* :func:`multilevel_group_fixation`: exact fixation probability of i
  cooperators in a single group of n (birth in proportion to fitness, then a
  random one of the n + 1 removed), the lower level of the model;
* :func:`multilevel_phi_c` and :func:`multilevel_big_phi_c`: the source's
  weak-selection fixation probabilities of a cooperator in a group,
  (1/n)[1 - (b + cn - c) w / 2], and of a cooperator group among m,
  (1/m)[1 + (b - c)(m - 1) w / 2];
* :func:`multilevel_moran_fixation`: fixation of one of m groups with
  constant relative fitness r (the upper level when splitting is rare);
* :func:`multilevel_critical_ratio`: the critical b/c, 1 + n/(m - 2), its
  large-m form 1 + n/m (Eq. 1), with migration 1 + z + n/m, z = lambda/q
  (Eq. 2), and for h levels (Eq. 3).
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["multilevel_big_phi_c", "multilevel_critical_ratio", "multilevel_group_fixation",
           "multilevel_moran_fixation", "multilevel_phi_c"]


def _fit(i: int, k: int, coop: bool, b: float, c: float, w: float) -> float:
    if coop:
        pay = -c if k == 1 else b * (i - 1) / (k - 1) - c
    else:
        pay = 0.0 if k == 1 else b * i / (k - 1)
    return 1.0 - w + w * pay


def multilevel_group_fixation(n: int, b: float, c: float, w: float, i: int = 1) -> float:
    """Probability that i cooperators take over one group of n defectors and
    cooperators (no splitting, no migration)."""
    ratios = []
    for j in range(1, n):
        fc, fd = j * _fit(j, n, True, b, c, w), (n - j) * _fit(j, n, False, b, c, w)
        up = fc / (fc + fd) * (n - j) / (n + 1)
        down = fd / (fc + fd) * j / (n + 1)
        ratios.append(down / up)
    prods = [1.0]
    for r in ratios:
        prods.append(prods[-1] * r)
    return sum(prods[:i]) / sum(prods)


def multilevel_phi_c(n: int, b: float, c: float, w: float) -> float:
    """phi_C = (1/n)[1 - (b + c n - c) w / 2] (weak selection)."""
    return (1.0 - (b + c * n - c) * w / 2.0) / n


def multilevel_big_phi_c(m: int, b: float, c: float, w: float) -> float:
    """Phi_C = (1/m)[1 + (b - c)(m - 1) w / 2] (weak selection, rare splitting)."""
    return (1.0 + (b - c) * (m - 1) * w / 2.0) / m


def multilevel_moran_fixation(m: int, r: float) -> float:
    """Fixation of one type among m with constant relative fitness r."""
    if r == 1.0:
        return 1.0 / m
    return (1.0 - 1.0 / r) / (1.0 - r ** (-m))


def multilevel_critical_ratio(n: int, m: int | Sequence[int], z: float = 0.0, exact_m: bool = True) -> float:
    """Critical b/c above which cooperation is favoured: 1 + n/(m - 2) (exact
    in m, from rho_C > 1/(nm)) or 1 + z + n/m (large m, Eq. 1 and 2); for a
    sequence (m_2, ..., m_h) of higher levels, 1 + n / (-h + sum m_i) (Eq. 3)."""
    if not isinstance(m, int):
        h = len(m) + 1
        return 1.0 + n / (-h + sum(m))
    if exact_m:
        return 1.0 + n / (m - 2)
    return 1.0 + z + n / m
