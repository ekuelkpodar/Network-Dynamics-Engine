"""Results for herding by information clusters (PM-339, Eguíluz, Zimmermann,
'Transmission of information and herd behavior: an application to financial
markets', Phys. Rev. Lett. 85, 5659 (2000)).

* :func:`herding_parameter`: h = 1/a - 1, the number of links made between
  two orders on average;
* :func:`herding_two_agent_order_share`: with N = 2 agents, the share of
  orders placed by both agents together, 1 - a (the pair is linked at an
  order exactly when the last iteration before it made a link, and the
  chain of iterations is a two-state Markov chain);
* :func:`herding_return_exponent`: alpha = beta - 1, the exponent of the
  order (return) size distribution from that of the cluster sizes, since
  an order picks a cluster in proportion to its size.
"""

from __future__ import annotations

__all__ = ["herding_parameter", "herding_return_exponent", "herding_two_agent_order_share"]


def herding_parameter(a: float) -> float:
    """h = 1/a - 1."""
    return 1.0 / a - 1.0


def herding_two_agent_order_share(a: float) -> float:
    """Share of orders of size 2 when N = 2: the stationary chance that the two
    agents are linked, (1 - a) / ((1 - a) + a)."""
    return 1.0 - a


def herding_return_exponent(beta: float) -> float:
    """alpha = beta - 1 (beta = 5/2 at the percolation point gives alpha = 3/2)."""
    return beta - 1.0
