"""Closed forms for absolute-threshold contagion (PM-021) and Axelrod's culture
model (PM-050).  The functions are re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

__all__ = ["moore_lattice_critical_threshold", "ring_bridge_redundancy", "shared_feature_probability"]


def ring_bridge_redundancy(a: int, z: int) -> float:
    """Share of the ties of a bridge between neighbouring neighbourhoods of a
    ring lattice that can be removed without stopping a contagion that needs
    ``a`` active neighbours: R = 1 - 4 a (a + 1) / (z (z + 2)), with z the
    (even) degree (Centola and Macy 2007, Eq. 6; the widest bridge has
    z (z + 2) / 8 ties, Eq. 2, and the contagion needs a (a + 1) / 2, Eq. 4).
    R < 0, that is a > z / 2, means the contagion cannot pass along the ring
    at all; R = 0 means it passes but no tie can be spared.  Exact for the
    unperturbed ring lattice."""
    if a < 1 or z < 2 or z % 2:
        raise ValueError("needs a >= 1 and an even degree z >= 2")
    return 1.0 - 4.0 * a * (a + 1) / (z * (z + 2))


def moore_lattice_critical_threshold(radius: int) -> int:
    """Largest number ``a`` of active neighbours for which a contagion started
    from one node and its neighbours spreads over a two-dimensional lattice
    with Moore neighbourhoods of the given radius (degree 4 r (r + 1)):
    a_c = 2 r^2 + 1 (Centola and Macy 2007, footnote 15).  For the unperturbed
    lattice without edges."""
    if radius < 1:
        raise ValueError("the radius is at least 1")
    return 2 * radius * radius + 1


def shared_feature_probability(features: int, traits: int) -> float:
    """Probability that two sites of Axelrod's model with independent, uniformly
    drawn cultures have the same trait on at least one feature, and so can
    interact: 1 - (1 - 1/q)^F.  Exact for the random start; each single feature
    is shared with probability 1/q."""
    if features < 1 or traits < 1:
        raise ValueError("needs at least one feature and one trait")
    return float(1.0 - (1.0 - 1.0 / traits) ** features)
