"""Bounds for the distributed minimum spanning tree algorithm (PM-561).

R. G. Gallager, P. A. Humblet and P. M. Spira, 'A distributed algorithm
for minimum-weight spanning trees', ACM Trans. Program. Lang. Syst. 5
(1983) 66-77.
"""

from __future__ import annotations

import math

__all__ = ["ghs_level_bound", "ghs_message_bound", "ghs_time_bound", "message_bits"]


def ghs_message_bound(nodes: int, edges: int) -> float:
    """Total messages are at most 5 N log2 N + 2 E (Section 6)."""
    return 5.0 * nodes * math.log2(nodes) + 2.0 * edges


def ghs_time_bound(nodes: int) -> float:
    """With every node awakened at the start and messages taking at most one time unit,
    the algorithm ends by time 5 N log2 N (Section 6)."""
    return 5.0 * nodes * math.log2(nodes)


def ghs_level_bound(nodes: int) -> int:
    """A fragment of level L has at least 2^L nodes, so no level exceeds log2 N."""
    return math.floor(math.log2(nodes))


def message_bits(nodes: int) -> float:
    """Besides one edge weight, a message carries at most log2 8N bits (abstract): a
    level up to log2 N and three bits of message type and state."""
    return math.log2(8 * nodes)
